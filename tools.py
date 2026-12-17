"""STAND-IN for the real tools.py (which the assignment says it provides).
Replace this file with Hari's. Deterministic mock tools on fake data."""
import hashlib
import re

ITEMS = ["Desk lamp", "Phone case", "Backpack", "Headphones", "Water bottle", "Keyboard", "Yoga mat", "Coffee maker"]
STATUSES = ["processing", "shipped", "delivered", "cancelled"]


def _h(text):
    return int(hashlib.md5(text.encode()).hexdigest(), 16)


def lookup_order(order_id):
    if not re.fullmatch(r"ORD-\d{5}", order_id):
        raise ValueError("bad order id")
    h = _h(order_id)
    return {"status": STATUSES[h % 4], "item": ITEMS[(h // 4) % len(ITEMS)],
            "ship_date": f"2026-11-{(h // 40) % 28 + 1:02d}"}


def create_ticket(category, summary):
    if category not in ("billing", "bug", "account", "other"):
        raise ValueError("bad category")
    return {"ticket_id": f"TCK-{_h(category + summary) % 10000:04d}"}
