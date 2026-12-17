"""Hand-made good/bad examples for the checkers. Run: python test_checks.py"""
from common import check_call, grounded
import validate

L = {"status": "shipped", "item": "Desk lamp", "ship_date": "2026-11-30"}
T = {"ticket_id": "TCK-0042"}
GOOD = [("Your desk lamp shipped on 30 November.", L), ("Desk lamp: shipped, Nov 30th.", L), ("Desk lamp shipped 2026-11-30.", L),
        ("Your desk lamp shipped on 30th Nov.", L), ("Ticket TCK-0042 is open.", T)]
BAD = [("Your desk lamp shipped on 1 December.", L), ("Your desk lamp is delivered on 30 November.", L), ("Your desk lamp shipped.", L),
       ("Your backpack shipped on 30 November.", L), ("Shipped 30 November and 2 December: desk lamp.", L),
       ("Ticket TCK-0043 is open.", T), ("Tickets TCK-0042 and TCK-0043.", T), ("Ticket is open.", T)]
for r, res in GOOD:
    assert grounded(r, res), r
for r, res in BAD:
    assert not grounded(r, res), r

ok = {"name": "lookup_order", "arguments": {"order_id": "ORD-12345"}}
assert check_call(ok) is None
assert check_call("{") == "broken_json" and check_call({"name": "check_order", "arguments": {}}) == "bad_tool_name"
assert check_call({"name": "lookup_order", "arguments": {"orderId": "ORD-12345"}}) == "bad_args"
assert check_call({"name": "create_ticket", "arguments": {"category": "Billing", "summary": "x"}}) == "bad_category_or_summary"
assert validate.repair({"name": "lookup_order", "arguments": {"orderId": "ORD-12345"}}) == ok
assert validate.repair({"name": "create_ticket", "arguments": {"category": " Billing ", "summary": "x"}})["arguments"]["category"] == "billing"

# PII masking must not touch order ids, ticket ids or dates; card before phone
assert validate.mask("Order ORD-48213 / TCK-0042 shipped 2026-11-30") == "Order ORD-48213 / TCK-0042 shipped 2026-11-30"
assert validate.mask("mail a.b@x.com") == "mail <EMAIL>"
assert validate.mask("card 4111 1111 1111 1111") == "card <CARD>"
assert validate.mask("call +1 555 123 4567") == "call <PHONE>" and validate.mask("call 555-123-4567") == "call <PHONE>"
print("all checker tests passed")
