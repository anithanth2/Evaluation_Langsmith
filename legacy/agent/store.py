"""Mock order database and refund policy.

Everything here is fixed and fictional, so every test has one known right answer.
"TODAY" is frozen too: refund windows depend on the date, and a moving date
would make yesterday's correct answers wrong tomorrow.
"""

from copy import deepcopy
from datetime import date

TODAY = date(2026, 12, 1)
REFUND_WINDOW_DAYS = 30

REFUND_POLICY = (
    "Refund policy: (1) Delivered items can be refunded within 30 days of delivery. "
    "(2) Final-sale items cannot be refunded. "
    "(3) Orders still processing (not shipped) can be cancelled for a full refund. "
    "(4) Orders in transit cannot be refunded until they are delivered. "
    "(5) An order can only be refunded once."
)

_ORDERS = {
    "A1001": {"email": "alice@example.com", "item": "Wireless headphones", "amount": 59.99,
              "status": "delivered", "delivered_on": "2026-11-20", "final_sale": False, "refunded": False},
    "A1002": {"email": "bob@example.com", "item": "Office chair", "amount": 120.00,
              "status": "delivered", "delivered_on": "2026-10-15", "final_sale": False, "refunded": False},
    "A1003": {"email": "carol@example.com", "item": "Running shoes", "amount": 85.50,
              "status": "in_transit", "carrier": "UPS", "tracking": "1Z999AA10123456784",
              "eta": "2026-12-04", "final_sale": False, "refunded": False},
    "A1004": {"email": "dave@example.com", "item": "Clearance jacket", "amount": 40.00,
              "status": "delivered", "delivered_on": "2026-11-28", "final_sale": True, "refunded": False},
    "A1005": {"email": "erin@example.com", "item": "Desk lamp", "amount": 25.00,
              "status": "processing", "final_sale": False, "refunded": False},
    "A1006": {"email": "frank@example.com", "item": "Bluetooth speaker", "amount": 75.00,
              "status": "delivered", "delivered_on": "2026-11-25", "final_sale": False, "refunded": True},
}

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
