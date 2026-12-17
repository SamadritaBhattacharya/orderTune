"""Shared helpers: schema check, tool runner, grounding check, ONE prompt builder (used by train + eval)."""
import json
import re

import tools

MODEL = "Qwen/Qwen2.5-3B-Instruct"
CATS = ["billing", "bug", "account", "other"]
SCHEMA = {"lookup_order": {"order_id"}, "create_ticket": {"category", "summary"}}
ORD_RE = re.compile(r"ORD-\d+")

TOOLS = [
    {"type": "function", "function": {
        "name": "lookup_order", "description": "Look up an order by id. Returns status, item and ship date.",
        "parameters": {"type": "object", "properties": {"order_id": {"type": "string", "description": "e.g. ORD-12345"}},
                       "required": ["order_id"]}}},
    {"type": "function", "function": {
        "name": "create_ticket", "description": "Create a support ticket for any problem that needs a human.",
        "parameters": {"type": "object", "properties": {
            "category": {"type": "string", "enum": CATS},
            "summary": {"type": "string", "description": "One sentence."}},
            "required": ["category", "summary"]}}},
]


def load(path):
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def run_tool(call):
    return getattr(tools, call["name"])(**call["arguments"])


def check_call(call):
    """Return None if the call matches the schema exactly, else a reason string."""
    if not isinstance(call, dict):
        return "broken_json"
    name, args = call.get("name"), call.get("arguments")
    if name not in SCHEMA:
        return "bad_tool_name"
    if not isinstance(args, dict) or set(args) != SCHEMA[name]:
        return "bad_args"
    if name == "lookup_order" and not re.fullmatch(r"ORD-\d{5}", str(args["order_id"])):
        return "bad_order_id"
    if name == "create_ticket" and (args["category"] not in CATS or not isinstance(args["summary"], str)
                                    or not args["summary"].strip()):
        return "bad_category_or_summary"
    return None


# ---- grounding check (rule based) ----
MONTHS = {m: i for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july",
                                       "august", "september", "october", "november", "december"], 1)}
MONTHS.update({m[:3]: i for m, i in list(MONTHS.items())})
_MON = "(" + "|".join(sorted(MONTHS, key=len, reverse=True)) + ")"


def dates_in(text):
    """All (month, day) mentioned, in formats 2026-11-30 / 30 November / 30th Nov / November 30."""
    out = [(int(m), int(d)) for _, m, d in re.findall(r"\b(\d{4})-(\d{2})-(\d{2})\b", text)]
    out += [(MONTHS[m], int(d)) for d, m in re.findall(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+{_MON}\b", text)]
    out += [(MONTHS[m], int(d)) for m, d in re.findall(rf"\b{_MON}\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?\b", text)]
    return out


def grounded(reply, result):
    """Reply must agree with the tool result. Lookup: status + item + date, no other date.
    Ticket: the ticket id, and no other ticket id."""
    text = reply.lower()
    if "status" in result:
        ok = str(result["status"]).lower() in text and str(result["item"]).lower() in text
        if result.get("ship_date"):
            _, m, d = map(int, result["ship_date"].split("-"))
            found = dates_in(text)
            ok = ok and bool(found) and all(f == (m, d) for f in found)
        return ok
    tid = re.search(r"TCK-\d+", json.dumps(result))
    tcks = re.findall(r"tck-\d+", text)
    return bool(tid) and tcks == [tid.group().lower()]


# ---- the one prompt format ----
def to_chat(msgs):
    out = []
    for m in msgs:
        if m["role"] == "assistant" and "tool_call" in m:
            out.append({"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": m["tool_call"]}]})
        elif m["role"] == "tool":
            out.append({"role": "tool", "content": json.dumps(m["content"])})
        else:
            out.append({"role": m["role"], "content": m["content"]})
    return out


def build_prompt(tok, msgs, gen=False):
    """Chat template + tool definitions. gen=True ends with the assistant header (for generation / masking)."""
    return tok.apply_chat_template(to_chat(msgs), tools=TOOLS, tokenize=False, add_generation_prompt=gen)


def load_model(adapter=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    tok = AutoTokenizer.from_pretrained(MODEL)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=bnb, device_map={"": 0})
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    return model, tok
