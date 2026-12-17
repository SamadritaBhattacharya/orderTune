"""Part 3: run the agent on a split, call tools.py for real, score 4 metrics (overall + per tool).
  python eval.py --data data/val.jsonl  --name baseline                      (zero-shot, untouched model)
  python eval.py --data data/test.jsonl --name clean --adapter adapters/clean
  python eval.py --table                                                      (compare saved results)"""
import argparse
import glob
import json
import os
import re

from common import ORD_RE, build_prompt, check_call, grounded, load, load_model, run_tool

METRICS = ["valid", "tool_ok", "arg_ok", "grounded"]


def generate(model, tok, prompt, n=160):
    x = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    out = model.generate(**x, max_new_tokens=n, do_sample=False, pad_token_id=tok.pad_token_id)      # greedy
    text = tok.decode(out[0][x.input_ids.shape[1]:], skip_special_tokens=False)
    return text.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()


def parse_call(text):
    m = re.search(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", text, re.S)
    try:
        return json.loads(m.group(1) if m else text)
    except ValueError:
        return None


def score(model, tok, row):
    msgs = row["messages"]
    ids = ORD_RE.findall(msgs[0]["content"])
    want = "lookup_order" if ids else "create_ticket"            # right tool from the message rule, not the label
    text = generate(model, tok, build_prompt(tok, msgs[:1], gen=True))
    call = parse_call(text)
    why = check_call(call)
    res = {"id": row["id"], "want": want, "call_text": text, "reason": why or "", "reply": ""}
    res["valid"] = why is None
    res["tool_ok"] = isinstance(call, dict) and call.get("name") == want
    res["arg_ok"] = res["valid"] and res["tool_ok"] and (
        call["arguments"]["order_id"] in ids if want == "lookup_order"
        else call["arguments"]["category"] == msgs[1]["tool_call"]["arguments"]["category"])
    res["grounded"] = False
    if res["valid"]:
        try:
            result = run_tool(call)                                # the model's OWN call, live tool result
            turns = [msgs[0], {"role": "assistant", "tool_call": call}, {"role": "tool", "content": result}]
            res["reply"] = generate(model, tok, build_prompt(tok, turns, gen=True))
            res["grounded"] = grounded(res["reply"], result)
        except Exception as e:
            res["reason"] = f"tool_error: {e}"
    return res


def summarize(rows):
    out = {"n": len(rows)}
    for k in METRICS:
        out[k] = sum(r[k] for r in rows) / max(1, len(rows))
    return out


def table():
    print("| model | n | valid call | tool acc | arg acc | grounded | lookup (valid/tool/arg/grounded) | ticket (valid/tool/arg/grounded) |")
    print("|---|---|---|---|---|---|---|---|")
    for f in sorted(glob.glob("results/*.json")):
        d = json.load(open(f))
        o, per = d["overall"], d["per_tool"]
        fmt = lambda s: "/".join(f"{s[k]:.0%}" for k in METRICS) + f" (n={s['n']})" if s else "-"
        print(f"| {d['name']} ({os.path.basename(d['data'])}) | {o['n']} | {o['valid']:.1%} | {o['tool_ok']:.1%} | {o['arg_ok']:.1%} | "
              f"{o['grounded']:.1%} | {fmt(per.get('lookup_order'))} | {fmt(per.get('create_ticket'))} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data")
    ap.add_argument("--name")
    ap.add_argument("--adapter")
    ap.add_argument("--table", action="store_true")
    ap.add_argument("--limit", type=int, help="smoke test on the first N rows")
    a = ap.parse_args()
    if a.table:
        return table()
    model, tok = load_model(a.adapter)
    model.eval()
    rows = [score(model, tok, r) for r in load(a.data)[: a.limit]]
    summary = {"name": a.name, "data": a.data, "adapter": a.adapter, "overall": summarize(rows),
               "per_tool": {t: summarize([r for r in rows if r["want"] == t]) for t in ("lookup_order", "create_ticket")}}
    os.makedirs("results", exist_ok=True)
    json.dump(summary, open(f"results/{a.name}.json", "w"), indent=1)
    with open(f"results/{a.name}_rows.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    print(json.dumps(summary, indent=1))
    fails = [r for r in rows if not all(r[k] for k in METRICS)][:20]
    print(f"\nFIRST {len(fails)} FAILURES (read these for the failure review):")
    for r in fails:
        print(r["id"], "want", r["want"], "|", [k for k in METRICS if not r[k]], "|", r["reason"], "|", r["call_text"][:120].replace("\n", " "))


if __name__ == "__main__":
    main()
