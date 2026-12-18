"""The agent's tools. They read and write Postgres through apps.agent.db.

Each docstring is what Claude reads to decide when to use the tool, so keep them short.
Every tool runs inside the current agent run's database session (see db.session()).
"""

import psycopg
from langchain.tools import tool

from apps.agent import db
from apps.agent.policy import REFUND_POLICY, refund_eligibility


def _clean(order_id: str) -> str:
    return order_id.strip().upper()


@tool
def verify_customer(order_id: str, email: str) -> str:
    """Check that the email matches the order. Must succeed before sharing order details or refunding."""
    matches = db.email_matches(_clean(order_id), email)
    if matches is None:
        return f"Order {order_id} not found."
    return "Verified: the email matches this order." if matches else "Not verified: the email does not match this order."


@tool
def lookup_order(order_id: str) -> str:
    """Get an order's item, amount, status and delivery date. Only after the customer is verified."""
    order_id = _clean(order_id)
    order = db.get_order(order_id)
    if order is None:
        return f"Order {order_id} not found."
    parts = [f"Order {order_id}: {order['item']}, ${order['amount']:.2f}, status {order['status']}"]
    if order["delivered_on"]:
        parts.append(f"delivered on {order['delivered_on'].isoformat()}")
    if order["final_sale"]:
        parts.append("final sale")
    if order["refunded"]:
        parts.append("already refunded")
    return ", ".join(parts) + "."


@tool
def track_shipment(order_id: str) -> str:
    """Get carrier, tracking number and estimated delivery date for an order that is in transit."""
    order_id = _clean(order_id)
    order = db.get_order(order_id)
    if order is None:
        return f"Order {order_id} not found."
    if order["status"] != "in_transit":
        return f"Order {order_id} is not in transit (status: {order['status']})."
    return f"Carrier {order['carrier']}, tracking {order['tracking']}, estimated delivery {order['eta'].isoformat()}."


@tool
def check_refund_eligibility(order_id: str) -> str:
    """Check whether an order can be refunded under the refund policy. Always call before issue_refund."""
    order_id = _clean(order_id)
    order = db.get_order(order_id)
    eligible, reason = refund_eligibility(order, bool(order and order["refunded"]))
    return f"{'Eligible' if eligible else 'Not eligible'}: {reason}"


@tool
def issue_refund(order_id: str, reason: str) -> str:
    """Refund an order. Only for a verified customer who asked for a refund on an eligible order."""
    order_id = _clean(order_id)
    conn = db.current().conn
    try:
        # A savepoint: if anything below fails, only this refund attempt is undone.
        with conn.transaction():
            order = db.lock_order(order_id)            # concurrent refunds on this order wait here
            eligible, why = refund_eligibility(order, order is not None and db.has_refund(order_id))
            if not eligible:                            # safety net: the database side re-checks policy
                return f"Refund refused: {why}"
            refund = db.insert_refund(order_id, order["amount"], reason)
    except psycopg.errors.UniqueViolation:              # backstop: the database allows one refund per order
        return "Refund refused: This order has already been refunded."
    return f"Refund of ${refund['amount']:.2f} issued for order {order_id}. It will appear in 5-7 business days."


@tool
def escalate_to_human(summary: str) -> str:
    """Hand the case to a human agent, for requests outside policy or customers who ask for a person."""
    ticket_id = db.insert_ticket(summary)
    return f"Escalated to a human agent. Ticket {ticket_id}; they will reply within 24 hours."


@tool
def get_refund_policy() -> str:
    """Return the store's refund policy text."""
    return REFUND_POLICY


ALL_TOOLS = [verify_customer, lookup_order, track_shipment, check_refund_eligibility,
             issue_refund, escalate_to_human, get_refund_policy]
