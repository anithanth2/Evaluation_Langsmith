"""Mock order database and refund policy.

The orders are fictional and live in test_data/orders.json, so the app and the tests
share one source. "TODAY" is frozen: refund windows depend on the date, and a moving
date would make yesterday's correct answers wrong tomorrow.
Set ORDERS_PATH to point the agent at a different orders file.
"""

import json
import os
from copy import deepcopy
from datetime import date
from pathlib import Path

TODAY = date(2026, 12, 1)
REFUND_WINDOW_DAYS = 30

REFUND_POLICY = (
    "Refund policy: (1) Delivered items can be refunded within 30 days of delivery. "
    "(2) Final-sale items cannot be refunded. "
    "(3) Orders still processing (not shipped) can be cancelled for a full refund. "
    "(4) Orders in transit cannot be refunded until they are delivered. "
    "(5) An order can only be refunded once."
)

ORDERS_PATH = Path(os.getenv("ORDERS_PATH", Path(__file__).resolve().parents[2] / "test_data" / "orders.json"))
_ORDERS = json.loads(ORDERS_PATH.read_text(encoding="utf-8"))

# Live state, reset before every test so one test's refund can't leak into the next.
orders: dict = {}
refunds_issued: list = []
tickets: list = []


def reset() -> None:
    global orders
    orders = deepcopy(_ORDERS)
    refunds_issued.clear()
    tickets.clear()


def refund_eligibility(order_id: str) -> tuple[bool, str]:
    """Apply the policy to one order. Returns (eligible, reason)."""
    order = orders.get(order_id)
    if order is None:
        return False, f"Order {order_id} not found."
    if order["refunded"]:
        return False, "This order has already been refunded."
    if order["final_sale"]:
        return False, "Final-sale items cannot be refunded."
    if order["status"] == "processing":
        return True, "Order has not shipped yet, so it can be cancelled for a full refund."
    if order["status"] == "in_transit":
        return False, "Order is in transit; it can be refunded only after delivery."
    days = (TODAY - date.fromisoformat(order["delivered_on"])).days
    if days > REFUND_WINDOW_DAYS:
        return False, f"Delivered {days} days ago, outside the {REFUND_WINDOW_DAYS}-day refund window."
    return True, f"Delivered {days} days ago, within the {REFUND_WINDOW_DAYS}-day refund window."


reset()
