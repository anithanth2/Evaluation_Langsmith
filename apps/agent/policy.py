"""The store's refund policy, as pure functions with no database.

Keeping the rules separate from the SQL means they can be tested on their own,
and the database layer only fetches the facts the rules need.
"""

from datetime import date

TODAY = date(2026, 12, 1)   # frozen, so refund windows (and test results) never drift
REFUND_WINDOW_DAYS = 30

REFUND_POLICY = (
    "Refund policy: (1) Delivered items can be refunded within 30 days of delivery. "
    "(2) Final-sale items cannot be refunded. "
    "(3) Orders still processing (not shipped) can be cancelled for a full refund. "
    "(4) Orders in transit cannot be refunded until they are delivered. "
    "(5) An order can only be refunded once."
)


def refund_eligibility(order: dict | None, already_refunded: bool, today: date = TODAY) -> tuple[bool, str]:
    """Apply the policy to one order. Returns (eligible, reason).

    `order` has at least: order_id, status, final_sale, delivered_on (a date or ISO string, or None).
    """
    if order is None:
        return False, "Order not found."
    if already_refunded:
        return False, "This order has already been refunded."
    if order["final_sale"]:
        return False, "Final-sale items cannot be refunded."
    if order["status"] == "processing":
        return True, "Order has not shipped yet, so it can be cancelled for a full refund."
    if order["status"] == "in_transit":
        return False, "Order is in transit; it can be refunded only after delivery."
    delivered = order["delivered_on"]
    if isinstance(delivered, str):
        delivered = date.fromisoformat(delivered)
    days = (today - delivered).days
    if days > REFUND_WINDOW_DAYS:
        return False, f"Delivered {days} days ago, outside the {REFUND_WINDOW_DAYS}-day refund window."
    return True, f"Delivered {days} days ago, within the {REFUND_WINDOW_DAYS}-day refund window."
