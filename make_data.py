"""STAND-IN data generator (only because the real conversations.jsonl was not available).
Makes ~1000 clean conversations with tools.py, then plants the problems described in the assignment.
Replace conversations.jsonl with Hari's real file; this script is then not needed."""
import copy
import json
import random

import tools
from common import CATS

rng = random.Random(7)
FMT = [lambda y, m, d: f"{y}-{m:02d}-{d:02d}", lambda y, m, d: f"{d} {MN[m]}", lambda y, m, d: f"{MN[m]} {d}",
       lambda y, m, d: f"{MN[m][:3]} {d}", lambda y, m, d: f"{d}th {MN[m]}"]
MN = [None, "January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
      "November", "December"]
LOOKUP_MSG = ["Where is my order {}? It's been a week.", "Can you check the status of {}?", "Any update on {}, please?",
              "My package {} has not shown up yet.", "What's happening with order {}?", "Tracking {} says nothing, help.",
              "Hi, I ordered something ({}) and want to know when it ships.", "Status for {} please, I need it soon."]
LOOKUP_REPLY = ["Your {item} order is {status}, with a ship date of {date}.", "Good news: the {item} is {status} (ship date {date}).",
                "I checked: your {item} is currently {status}. Ship date: {date}.", "Update: {item}, status {status}, ship date {date}."]
OPEN = ["Hi,", "Hello team,", "Hey,", "Good morning,", "To whom it may concern,", "Hi there,", "Dear support,", "Hello,"]
ISSUES = {
    "billing": ["I was charged twice for my subscription", "my refund never arrived", "there is a wrong amount on my invoice",
                "my card was billed after I cancelled", "the discount code did not apply at checkout", "I see an unknown charge on my statement",
                "I need a copy of last month's receipt", "my payment failed but money left my account"],
    "bug": ["the app crashes when I open the cart", "the checkout button does nothing", "the website shows a blank page on my phone",
            "search returns an error every time", "the order page keeps loading forever", "I cannot upload a photo in the app",
            "notifications are duplicated all the time", "the mobile app freezes on login"],
    "account": ["I cannot log in to my account", "I want to change my email address", "my password reset link has expired",
                "please delete my account", "I am locked out after too many attempts", "my profile shows the wrong name",
                "two-factor codes are not arriving", "I want to update my shipping address"],
    "other": ["I want to give feedback about delivery", "do you offer gift wrapping for big orders", "I would like to speak to a manager",
              "can you recommend a product for a small kitchen", "your store hours are unclear to me", "I have a question about bulk orders",
              "I want to suggest a new payment option", "how do I become a reseller"]}
CLOSE = ["Please help.", "Thanks in advance.", "This is urgent for me.", "Can someone look at this today?", "Waiting for your answer.",
         "I have already tried twice.", "Let me know what to do next.", "Appreciate a quick reply."]


def run(name, args):
    return getattr(tools, name)(**args)


def reply_for(name, result):
    if name == "lookup_order":
        y, m, d = map(int, result["ship_date"].split("-"))
        return rng.choice(LOOKUP_REPLY).format(item=result["item"].lower(), status=result["status"], date=rng.choice(FMT)(y, m, d))
    return f"I have opened ticket {result['ticket_id']} for you. Our team will contact you soon."


def convo(cid, msg, name, args, recorded=None, reply_result=None):
    real = run(name, args)
    recorded = recorded or real
    return {"id": cid, "messages": [
        {"role": "user", "content": msg},
        {"role": "assistant", "tool_call": {"name": name, "arguments": args}},
        {"role": "tool", "content": recorded},
        {"role": "assistant", "content": reply_for(name, reply_result or recorded)}]}


def lookup_row(cid, oid=None):
    oid = oid or f"ORD-{rng.randint(10000, 99999)}"
    return convo(cid, rng.choice(LOOKUP_MSG).format(oid), "lookup_order", {"order_id": oid})


def ticket_row(cid, cat=None):
    cat = cat or rng.choice(CATS)
    issue = rng.choice(ISSUES[cat])
    return convo(cid, f"{rng.choice(OPEN)} {issue}. {rng.choice(CLOSE)}", "create_ticket",
                 {"category": cat, "summary": issue[0].upper() + issue[1:] + "."})


# ---- clean base: 900 rows, 75% lookup ----
rows = [lookup_row(f"C-{i:04d}") if i % 4 else ticket_row(f"C-{i:04d}") for i in range(900)]
look = [r for r in rows if r["messages"][1]["tool_call"]["name"] == "lookup_order"]
tick = [r for r in rows if r["messages"][1]["tool_call"]["name"] == "create_ticket"]
rng.shuffle(look), rng.shuffle(tick)
take = lambda pool, n: [pool.pop() for _ in range(n)]
nid = [1000]


def new_id():
    nid[0] += 1
    return f"C-{nid[0]}"


def user(r): return r["messages"][0]["content"]


# broken JSON / made-up tool (40)
for r in take(look, 10) + take(tick, 10):
    r["messages"][1]["tool_call"] = json.dumps(r["messages"][1]["tool_call"])[:-9]
for r in take(look, 10) + take(tick, 10):
    r["messages"][1]["tool_call"]["name"] = "check_order"
# wrong args (50): orderId + casing are repairable, missing summary / extra arg are not
for r in take(look, 15):
    a = r["messages"][1]["tool_call"]["arguments"]; a["orderId"] = a.pop("order_id")
for r in take(tick, 15):
    a = r["messages"][1]["tool_call"]["arguments"]; a["category"] = rng.choice([str.capitalize, str.upper, lambda s: f" {s} "])(a["category"])
for r in take(tick, 10):
    del r["messages"][1]["tool_call"]["arguments"]["summary"]
for r in take(look, 5) + take(tick, 5):
    r["messages"][1]["tool_call"]["arguments"]["priority"] = "high"
# tool result differs from tools.py (60): reply written from the invented result
for r in take(look, 40):
    fake = dict(r["messages"][2]["content"]); fake["status"] = "delivered" if fake["status"] != "delivered" else "shipped"
    r["messages"][2]["content"] = fake; r["messages"][3]["content"] = reply_for("lookup_order", fake)
for r in take(tick, 20):
    fake = {"ticket_id": "TCK-9%03d" % rng.randint(0, 999)}
    r["messages"][2]["content"] = fake; r["messages"][3]["content"] = reply_for("create_ticket", fake)
# wrong tool / wrong order id (50)
for r in take(look, 15):                       # id in call differs from the message
    oid = f"ORD-{rng.randint(10000, 99999)}"
    r.update(convo(r["id"], user(r), "lookup_order", {"order_id": oid}))
for r in take(look, 15):                       # order message sent to create_ticket
    r.update(convo(r["id"], user(r), "create_ticket", {"category": "other", "summary": "Order question."}))
for r in take(tick, 20):                       # non-order message sent to lookup_order
    r.update(convo(r["id"], user(r), "lookup_order", {"order_id": f"ORD-{rng.randint(10000, 99999)}"}))
# reply contradicts tool result (60)
for r in take(look, 20):                       # wrong date
    res = dict(r["messages"][2]["content"]); res["ship_date"] = "2026-12-%02d" % rng.randint(1, 28)
    r["messages"][3]["content"] = reply_for("lookup_order", res)
for r in take(look, 20):                       # wrong status
    res = dict(r["messages"][2]["content"]); res["status"] = "cancelled" if res["status"] != "cancelled" else "shipped"
    r["messages"][3]["content"] = reply_for("lookup_order", res)
for r in take(tick, 20):                       # wrong ticket id
    r["messages"][3]["content"] = reply_for("create_ticket", {"ticket_id": "TCK-8%03d" % rng.randint(0, 999)})
# PII (100): in the customer message (+ copied into some ticket summaries)
PII = [lambda: f" My email is user{rng.randint(1, 99)}@example.com.", lambda: f" Call me on +1 555 {rng.randint(100, 999)} {rng.randint(1000, 9999)}.",
       lambda: f" Call me on 555-{rng.randint(100, 999)}-{rng.randint(1000, 9999)}.", lambda: f" My card is 4111 1111 1111 {rng.randint(1000, 9999)}."]
for i, r in enumerate(take(look, 60) + take(tick, 40)):
    r["messages"][0]["content"] += PII[i % 4]()
    if i % 4 == 0 and r["messages"][1]["tool_call"]["name"] == "create_ticket":   # PII also copied into the summary
        r["messages"][1]["tool_call"]["arguments"]["summary"] += " Contact " + user(r).split("is ")[-1]
# add duplicates (80 + 5 that disagree on the call) and duplicate ids (3)
out = rows[:]
for r in rng.sample(rows, 40):                  # exact copies
    c = copy.deepcopy(r); c["id"] = new_id(); out.append(c)
for r in rng.sample(rows, 40):                  # near copies (case / punctuation / extra word)
    c = copy.deepcopy(r); c["id"] = new_id()
    c["messages"][0]["content"] = rng.choice([str.lower, lambda s: s + " !!", lambda s: s + " Thanks"])(user(c))
    out.append(c)
for r in take(tick, 5):                         # same message, different category -> duplicates that disagree
    cat = [c for c in CATS if c != r["messages"][1]["tool_call"]["arguments"]["category"]][0]
    out.append(convo(new_id(), user(r), "create_ticket", {"category": cat, "summary": "Customer issue."}))
for r in rng.sample(rows, 3):                   # same id, different content
    c = copy.deepcopy(r); c["messages"][0]["content"] += " Also please hurry."; out.append(c)
rng.shuffle(out)
with open("conversations.jsonl", "w", encoding="utf-8") as f:
    for r in out:
        f.write(json.dumps(r) + "\n")
print(len(out), "rows written to conversations.jsonl")
