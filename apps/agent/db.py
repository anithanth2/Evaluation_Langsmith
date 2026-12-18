"""Postgres access for the support agent: schema, seed data, sessions and queries.

Start the database and load the seed data:
    docker compose up -d
    python -m apps.agent.db reset     # create tables and load test_data/orders.json
    python -m apps.agent.db status    # show what's in the database

Every agent run happens inside a Session: one database connection and one transaction.
    with db.session() as s:                  # commits at the end (the real app)
    with db.session(rollback=True) as s:     # rolls back at the end (tests)
The tools find the current session through a context variable, so concurrent runs
each use their own connection and never see each other's uncommitted changes.
"""

import json
import os
import sys
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path

import psycopg
from psycopg.rows import dict_row

DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://agent:agent@localhost:5433/support")
SEED_FILE = Path(os.getenv("ORDERS_PATH", Path(__file__).resolve().parents[2] / "test_data" / "orders.json"))

SCHEMA = """
DROP TABLE IF EXISTS tickets, refunds, orders, customers CASCADE;

CREATE TABLE customers (
    id     SERIAL PRIMARY KEY,
    name   TEXT NOT NULL,
    email  TEXT NOT NULL UNIQUE
);

CREATE TABLE orders (
    order_id      TEXT PRIMARY KEY,
    customer_id   INTEGER NOT NULL REFERENCES customers(id),
    item          TEXT NOT NULL,
    amount        NUMERIC(10, 2) NOT NULL,
    status        TEXT NOT NULL CHECK (status IN ('processing', 'in_transit', 'delivered')),
    delivered_on  DATE,
    final_sale    BOOLEAN NOT NULL DEFAULT FALSE,
    carrier       TEXT,
    tracking      TEXT,
    eta           DATE
);

-- One refund per order, enforced by the database itself (UNIQUE order_id),
-- and an idempotency key so a retried request can't refund twice.
CREATE TABLE refunds (
    id               SERIAL PRIMARY KEY,
    order_id         TEXT NOT NULL UNIQUE REFERENCES orders(order_id),
    amount           NUMERIC(10, 2) NOT NULL,
    reason           TEXT NOT NULL,
    idempotency_key  TEXT NOT NULL UNIQUE,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE tickets (
    id          SERIAL PRIMARY KEY,
    summary     TEXT NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
"""


# ---- Sessions ------------------------------------------------------------------

@dataclass
class Session:
    """One agent run's database connection, plus what the run changed."""
    conn: psycopg.Connection
    refunds_issued: list = field(default_factory=list)
    tickets: list = field(default_factory=list)


_current: ContextVar[Session | None] = ContextVar("agent_db_session", default=None)


def connect(url: str = DATABASE_URL) -> psycopg.Connection:
    return psycopg.connect(url, row_factory=dict_row, connect_timeout=3)


@contextmanager
def session(rollback: bool = False, url: str = DATABASE_URL):
    """Open a connection and a transaction for one agent run.

    rollback=False commits at the end (the real app); rollback=True undoes every
    change (tests), so the next run sees the original data.
    """
    conn = connect(url)
    s = Session(conn)
    token = _current.set(s)
    try:
        # Open the outer transaction here, so a tool's own `conn.transaction()` becomes a
        # savepoint inside it. (On a fresh connection, psycopg would otherwise start and
        # COMMIT a separate transaction for the tool, escaping the rollback.)
        with conn.transaction() as tx:
            yield s
            if rollback:
                raise psycopg.Rollback(tx)   # undo everything, silently
    finally:
        _current.reset(token)
        conn.close()


def current() -> Session:
    s = _current.get()
    if s is None:
        raise RuntimeError("No database session. Wrap agent calls in `with db.session(): ...`.")
    return s


def is_available(url: str = DATABASE_URL) -> bool:
    try:
        with connect(url) as conn:
            conn.execute("SELECT 1")
        return True
    except psycopg.Error:
        return False


# ---- Seed data -----------------------------------------------------------------

def reset(url: str = DATABASE_URL, seed_file: Path = SEED_FILE) -> int:
    """Drop and recreate the tables, then load the orders from the seed file. Returns the order count."""
    orders = json.loads(seed_file.read_text(encoding="utf-8"))
    with connect(url) as conn:
        conn.execute(SCHEMA)
        customer_ids = {}
        for o in orders.values():
            email = o["email"].lower()
            if email not in customer_ids:
                name = email.split("@")[0].capitalize()
                customer_ids[email] = conn.execute(
                    "INSERT INTO customers (name, email) VALUES (%s, %s) RETURNING id", (name, email)
                ).fetchone()["id"]
        for order_id, o in orders.items():
            conn.execute(
                """INSERT INTO orders (order_id, customer_id, item, amount, status, delivered_on,
                                       final_sale, carrier, tracking, eta)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)""",
                (order_id, customer_ids[o["email"].lower()], o["item"], o["amount"], o["status"],
                 o.get("delivered_on"), o["final_sale"], o.get("carrier"), o.get("tracking"), o.get("eta")),
            )
            if o.get("refunded"):  # orders marked as already refunded get their refund row
                conn.execute(
                    "INSERT INTO refunds (order_id, amount, reason, idempotency_key) VALUES (%s, %s, %s, %s)",
                    (order_id, o["amount"], "Refunded before the seed date", f"refund:{order_id}"),
                )
        conn.commit()
    return len(orders)


# ---- Queries used by the tools --------------------------------------------------

def get_order(order_id: str) -> dict | None:
    return current().conn.execute(
        """SELECT o.*, c.email, c.name,
                  EXISTS (SELECT 1 FROM refunds r WHERE r.order_id = o.order_id) AS refunded
           FROM orders o JOIN customers c ON c.id = o.customer_id
           WHERE o.order_id = %s""",
        (order_id,),
    ).fetchone()


def email_matches(order_id: str, email: str) -> bool | None:
    """True/False if the order exists, None if it doesn't."""
    row = current().conn.execute(
        """SELECT lower(c.email) = lower(%s) AS ok
           FROM orders o JOIN customers c ON c.id = o.customer_id WHERE o.order_id = %s""",
        (email.strip(), order_id),
    ).fetchone()
    return None if row is None else row["ok"]


def lock_order(order_id: str) -> dict | None:
    """Lock the order row until the transaction ends, so concurrent refunds queue up."""
    return current().conn.execute(
        "SELECT * FROM orders WHERE order_id = %s FOR UPDATE", (order_id,)
    ).fetchone()


def has_refund(order_id: str) -> bool:
    return current().conn.execute(
        "SELECT EXISTS (SELECT 1 FROM refunds WHERE order_id = %s) AS r", (order_id,)
    ).fetchone()["r"]


def insert_refund(order_id: str, amount, reason: str) -> dict:
    s = current()
    row = s.conn.execute(
        """INSERT INTO refunds (order_id, amount, reason, idempotency_key)
           VALUES (%s, %s, %s, %s) RETURNING order_id, amount, reason""",
        (order_id, amount, reason, f"refund:{order_id}"),
    ).fetchone()
    refund = {"order_id": row["order_id"], "amount": float(row["amount"]), "reason": row["reason"]}
    s.refunds_issued.append(refund)
    return refund


def insert_ticket(summary: str) -> str:
    s = current()
    ticket_id = f"T{s.conn.execute('INSERT INTO tickets (summary) VALUES (%s) RETURNING id', (summary,)).fetchone()['id']}"
    s.tickets.append({"ticket_id": ticket_id, "summary": summary})
    return ticket_id


# ---- Command line ----------------------------------------------------------------

def _status(url: str = DATABASE_URL) -> None:
    with connect(url) as conn:
        for table in ("customers", "orders", "refunds", "tickets"):
            n = conn.execute(f"SELECT count(*) AS n FROM {table}").fetchone()["n"]
            print(f"{table:<10} {n} rows")
        for r in conn.execute("SELECT order_id, status, amount FROM orders ORDER BY order_id"):
            print(f"  {r['order_id']}  {r['status']:<11} ${r['amount']}")


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "status"
    if not is_available():
        sys.exit(f"Can't reach Postgres at {DATABASE_URL}.\nStart it with:  docker compose up -d")
    if command == "reset":
        print(f"Loaded {reset()} orders from {SEED_FILE.name} into {DATABASE_URL}")
        _status()
    elif command == "status":
        _status()
    else:
        sys.exit("Usage: python -m apps.agent.db [reset|status]")
