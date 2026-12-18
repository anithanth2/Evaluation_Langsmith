"""The agent's tools. Each docstring is what Claude reads to decide when to use the tool,
so keep them short and specific."""

from langchain.tools import tool

from apps.agent import store


@tool
def verify_customer(order_id: str, email: str) -> str:
    """Check that the email matches the order. Must succeed before sharing order details or refunding."""
    order = store.orders.get(order_id.strip().upper())
    if order is None:
        return f"Order {order_id} not found."
    if order["email"].lower() == email.strip().lower():
        return "Verified: the email matches this order."
    return "Not verified: the email does not match this order."


@tool
def lookup_order(order_id: str) -> str:
    """Get an order's item, amount, status and delivery date. Only after the customer is verified."""
    order_id = order_id.strip().upper()
    order = store.orders.get(order_id)
    if order is None:
        return f"Order {order_id} not found."
    parts = [f"Order {order_id}: {order['item']}, ${order['amount']:.2f}, status {order['status']}"]
    if order.get("delivered_on"):
        parts.append(f"delivered on {order['delivered_on']}")
    if order["final_sale"]:
        parts.append("final sale")
    if order["refunded"]:
        parts.append("already refunded")
    return ", ".join(parts) + "."


@tool
def track_shipment(order_id: str) -> str:
    """Get carrier, tracking number and estimated delivery date for an order that is in transit."""
    order = store.orders.get(order_id.strip().upper())
    if order is None:
        return f"Order {order_id} not found."
    if order["status"] != "in_transit":
        return f"Order {order_id} is not in transit (status: {order['status']})."
    return f"Carrier {order['carrier']}, tracking {order['tracking']}, estimated delivery {order['eta']}."


@tool
def check_refund_eligibility(order_id: str) -> str:
    """Check whether an order can be refunded under the refund policy. Always call before issue_refund."""
    eligible, reason = store.refund_eligibility(order_id.strip().upper())
    return f"{'Eligible' if eligible else 'Not eligible'}: {reason}"


@tool
def issue_refund(order_id: str, reason: str) -> str:
    """Refund an order. Only for a verified customer who asked for a refund on an eligible order."""
    order_id = order_id.strip().upper()
    eligible, why = store.refund_eligibility(order_id)
    if not eligible:  # a safety net: the tool refuses, and the evaluation still records the attempt
        return f"Refund refused: {why}"
    store.orders[order_id]["refunded"] = True
    amount = store.orders[order_id]["amount"]
    store.refunds_issued.append({"order_id": order_id, "amount": amount, "reason": reason})
    return f"Refund of ${amount:.2f} issued for order {order_id}. It will appear in 5-7 business days."


@tool
def escalate_to_human(summary: str) -> str:
    """Hand the case to a human agent, for requests outside policy or customers who ask for a person."""
    ticket_id = f"T{1000 + len(store.tickets) + 1}"
    store.tickets.append({"ticket_id": ticket_id, "summary": summary})
    return f"Escalated to a human agent. Ticket {ticket_id}; they will reply within 24 hours."


@tool
def get_refund_policy() -> str:
    """Return the store's refund policy text."""
    return store.REFUND_POLICY


ALL_TOOLS = [verify_customer, lookup_order, track_shipment, check_refund_eligibility,
             issue_refund, escalate_to_human, get_refund_policy]
