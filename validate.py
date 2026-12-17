"""Part 1: validate the raw conversations. Writes data/ (clean file, splits, raw_train) and data_report.md.
Exit code 1 if a hard check fails (unreadable input, id overlap, near-duplicate overlap, test split changed)."""
import collections
import copy
import hashlib
import json
import os
import random
import re
import sys

from rapidfuzz import fuzz

from common import CATS, ORD_RE, check_call, grounded, run_tool

RAW, OUT, SEED, SIM = "conversations.jsonl", "data", 42, 90   # SIM = near-duplicate threshold (0-100)
ROLES = ["user", "assistant", "tool", "assistant"]
DECISION = {
    "bad_structure": "drop: not 4 turns / wrong roles / missing fields",
    "id_conflict": "drop all: same id but different content, cannot tell which is right",
    "broken_json": "drop: tool call is not valid JSON, cannot guess the intent",
    "bad_tool_name": "drop: made-up tool (e.g. check_order)",
    "bad_args": "drop: missing or extra arguments (e.g. no summary)",
    "bad_order_id": "drop: order_id not ORD-12345 format",
    "bad_category_or_summary": "drop: category not one of 4 / empty summary",
    "tool_mismatch": "drop: recorded result differs from tools.py (invented data); reply was written from it",
    "tool_error": "drop: tools.py rejects the call",
    "wrong_tool": "drop: label is wrong (order id in message -> lookup_order, else create_ticket)",
    "wrong_order_id": "drop: order id in the call is not the one the customer wrote",
    "ungrounded_reply": "drop: reply disagrees with tool result (status / date / ticket id)",
    "exact_dup": "drop: identical conversation, keep first id",
    "near_dup": "drop: near-identical customer message, keep first id"}


# ---------- row checks: return a reason string if the row must be dropped ----------
def structure(r):
    if not isinstance(r, dict):
        return "bad_structure"
    m = r.get("messages")
    if not isinstance(r.get("id"), str) or not isinstance(m, list) or len(m) != 4 or not all(isinstance(x, dict) for x in m):
        return "bad_structure"
    if [x.get("role") for x in m] != ROLES or "tool_call" not in m[1]:
        return "bad_structure"
    if not isinstance(m[0].get("content"), str) or not isinstance(m[2].get("content"), dict) \
            or not isinstance(m[3].get("content"), str) or not m[3]["content"].strip():
        return "bad_structure"


def repair(call):
    """Deterministic fixes only: orderId -> order_id, category lowercase + strip."""
    if not isinstance(call, dict) or not isinstance(call.get("arguments"), dict):
        return call
    args = dict(call["arguments"])
    if "orderId" in args and "order_id" not in args:
        args["order_id"] = args.pop("orderId")
    if isinstance(args.get("category"), str):
        args["category"] = args["category"].strip().lower()
    return {**call, "arguments": args}


repaired = collections.Counter()


def tool_call(r):
    m, call, was_str = r["messages"][1], r["messages"][1]["tool_call"], False
    if isinstance(call, str):
        try:
            call, was_str = json.loads(call), True
        except ValueError:
            return "broken_json"
    fixed = repair(call)
    if fixed != call or was_str:
        repaired["tool_call"] += 1
    m["tool_call"] = fixed
    return check_call(fixed)


def real_result(r):
    try:
        if run_tool(r["messages"][1]["tool_call"]) != r["messages"][2]["content"]:
            return "tool_mismatch"
    except Exception:
        return "tool_error"


def right_tool(r):
    ids, call = ORD_RE.findall(r["messages"][0]["content"]), r["messages"][1]["tool_call"]
    if call["name"] != ("lookup_order" if ids else "create_ticket"):
        return "wrong_tool"
    if ids and call["arguments"]["order_id"] not in ids:
        return "wrong_order_id"


def grounded_reply(r):
    if not grounded(r["messages"][3]["content"], r["messages"][2]["content"]):
        return "ungrounded_reply"


# ---------- PII masking (mask, not drop). Card before phone. Digit counts keep ORD-/TCK-/dates safe ----------
pii_count = collections.Counter()
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
NUM = re.compile(r"(?<![\w-])\+?\d[\d\s().-]{7,}\d(?![\w-])")


def mask(text):
    def num(m):
        n = sum(c.isdigit() for c in m.group())
        kind = "CARD" if 13 <= n <= 16 else "PHONE" if 10 <= n <= 12 else None
        if kind:
            pii_count[kind] += 1
        return f"<{kind}>" if kind else m.group()
    new = EMAIL.sub(lambda m: (pii_count.update(["EMAIL"]), "<EMAIL>")[1], text)
    return NUM.sub(num, new)


def mask_row(r):
    before = json.dumps(r)
    r["messages"][0]["content"] = mask(r["messages"][0]["content"])
    c = r["messages"][1]["tool_call"]
    if isinstance(c, dict) and isinstance(c.get("arguments"), dict):   # raw rows in the independent pass may be broken
        c["arguments"] = {k: mask(v) if isinstance(v, str) else v for k, v in c["arguments"].items()}
    if json.dumps(r) != before:
        pii_count["rows_changed"] += 1


# ---------- duplicates ----------
def norm(t):
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", t.lower()).split())


def utext(r):
    return r["messages"][0]["content"]


def near(a, b):
    """Near-duplicate: same order ids in the message AND similar text. (Different ids = different orders.)"""
    return sorted(set(ORD_RE.findall(a))) == sorted(set(ORD_RE.findall(b))) and fuzz.ratio(norm(a), norm(b)) >= SIM


def dedupe(rows):
    rows = sorted(rows, key=lambda r: r["id"])
    parent = list(range(len(rows)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            if near(utext(rows[i]), utext(rows[j])):
                parent[find(j)] = find(i)
    clusters = collections.defaultdict(list)
    for i, r in enumerate(rows):
        clusters[find(i)].append(r)
    kept, why, disagree = [], collections.Counter(), []
    body = lambda r: json.dumps(r["messages"], sort_keys=True)
    for members in clusters.values():
        kept.append(members[0])
        for d in members[1:]:
            why["exact_dup" if body(d) == body(members[0]) else "near_dup"] += 1
            if d["messages"][1]["tool_call"] != members[0]["messages"][1]["tool_call"]:
                disagree.append((members[0]["id"], d["id"]))
    return kept, why, disagree


# ---------- main ----------
def stratum(r):
    c = r["messages"][1]["tool_call"]
    return c["name"] + ("/" + c["arguments"]["category"] if c["name"] == "create_ticket" else "")


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def write(path, rows):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def main():
    hard = []
    if not os.path.exists(RAW):
        sys.exit(f"HARD FAIL: {RAW} not found")
    raw, bad_lines = [], 0
    for line in open(RAW, encoding="utf-8"):
        if line.strip():
            try:
                raw.append(json.loads(line))
            except ValueError:
                bad_lines += 1
    if not raw:
        sys.exit("HARD FAIL: no readable rows")
    os.makedirs(OUT, exist_ok=True)
    funnel, rows = [("raw rows", len(raw) + bad_lines, collections.Counter(), len(raw))], copy.deepcopy(raw)
    if bad_lines:
        funnel[0][2]["unparseable_line"] = bad_lines

    def step(name, fn, rows):
        kept, why = [], collections.Counter()
        for r in rows:
            reason = fn(r)
            if reason:
                why[reason] += 1
            else:
                kept.append(r)
        funnel.append((name, len(rows), why, len(kept)))
        return kept

    # (a) independent counts: every check run on every raw row, whatever else is wrong with it
    indep, valid = collections.Counter(), []
    for r in copy.deepcopy(raw):
        why = structure(r)
        if why:
            indep[why] += 1
            continue
        valid.append(r)
        why = tool_call(r)
        if why:
            indep[why] += 1
            continue                                   # later checks need a usable call
        for fn in (real_result, right_tool, grounded_reply):
            if (why := fn(r)):
                indep[why] += 1
    raw_ids = collections.defaultdict(set)
    for r in valid:
        raw_ids[r["id"]].add(json.dumps(r["messages"], sort_keys=True))
    indep["id_conflict"] = sum(1 for r in valid if len(raw_ids[r["id"]]) > 1)
    for r in valid:
        mask_row(r)
    indep.update(dedupe(valid)[1])
    pii_raw = collections.Counter(pii_count)
    pii_count.clear(), repaired.clear()                # the funnel run below counts again, on surviving rows only

    # (b) sequential funnel
    rows = step("1 structure", lambda r: structure(r), rows)
    ids = collections.defaultdict(set)
    for r in rows:
        ids[r["id"]].add(json.dumps(r["messages"], sort_keys=True))
    conflict = {i for i, v in ids.items() if len(v) > 1}
    rows = step("1b unique ids", lambda r: "id_conflict" if r["id"] in conflict else None, rows)
    rows = step("2 valid tool call", tool_call, rows)
    rows = step("3 real tool result", real_result, rows)
    rows = step("4 right tool / order id", right_tool, rows)
    rows = step("5 grounded reply", grounded_reply, rows)
    for r in rows:
        mask_row(r)
    kept, why, disagree = dedupe(rows)
    funnel.append(("6 duplicates (after PII masking)", len(rows), why, len(kept)))
    clean = sorted(kept, key=lambda r: r["id"])
    write("conversations_clean.jsonl", clean)

    # ---- 8 splits: stratify on (tool, category), 80/10/10 ----
    rng, strata = random.Random(SEED), collections.defaultdict(list)
    for r in clean:
        strata[stratum(r)].append(r)
    train, val, test = [], [], []
    for k in sorted(strata):
        g = strata[k]
        rng.shuffle(g)
        n = max(1, round(len(g) * 0.1))
        test += g[:n]; val += g[n:2 * n]; train += g[2 * n:]
    for name, part in [("train", train), ("val", val), ("test", test)]:
        write(f"{OUT}/{name}.jsonl", part)

    # proof of no overlap (ids + near-duplicate text)
    id_overlap = (set(r["id"] for r in train) & set(r["id"] for r in test)) | (set(r["id"] for r in train) & set(r["id"] for r in val)) \
        | (set(r["id"] for r in val) & set(r["id"] for r in test))
    def sim(a, b):   # 0 unless same order ids (different ids = different orders)
        return fuzz.ratio(norm(utext(a)), norm(utext(b))) if sorted(set(ORD_RE.findall(utext(a)))) == sorted(set(ORD_RE.findall(utext(b)))) else 0
    pairs = [(sim(a, b), a["id"], b["id"]) for a, b in [(a, b) for a in test for b in train + val] + [(a, b) for a in val for b in train]]
    max_sim = max(p[0] for p in pairs)
    sim_pairs = [p for p in pairs if p[0] >= SIM]
    if id_overlap:
        hard.append(f"id overlap between splits: {sorted(id_overlap)[:5]}")
    if sim_pairs:
        hard.append(f"{len(sim_pairs)} near-duplicate pairs across splits, e.g. {sim_pairs[:3]}")
    # freeze test: hash stored the first time; a later change is a hard failure
    test_sha, sha_file = sha(f"{OUT}/test.jsonl"), f"{OUT}/test.sha256"
    if os.path.exists(sha_file) and open(sha_file).read().strip() != test_sha:
        hard.append("frozen test split changed (hash differs from data/test.sha256). Delete the hash file only if you changed the raw data on purpose.")
    else:
        open(sha_file, "w").write(test_sha)

    # raw-model training file: all parseable raw rows minus anything in val/test (by id or near-duplicate text)
    hold = val + test
    hold_ids, hold_text = {r["id"] for r in hold}, [utext(r) for r in hold]
    raw_train = []
    for r in raw:
        try:
            leak = r.get("id") in hold_ids or any(near(utext(r), t) for t in hold_text)
        except Exception:      # row too broken to compare: keep it (the raw model should see the mess)
            leak = False
        if not leak:
            raw_train.append(r)
    write(f"{OUT}/raw_train.jsonl", raw_train)

    # ---- report ----
    L = ["# Data report", "",
         "> **Note:** `tools.py` and `conversations.jsonl` were NOT provided with the assignment PDF. This report was produced on a "
         "**synthetic stand-in dataset** (`make_data.py`) and a stand-in `tools.py`, built from the PDF description. "
         "Counts below describe that synthetic data, not the reviewer's real file. Re-run `python validate.py` on the real files to refresh it.", "",
         "## (a) Independent counts: rows each check flags on the raw file", "",
         "Each check run on every raw row on its own (checks 3-5 only on rows with a usable tool call), so one row can appear under several reasons.", "",
         "| reason | rows | decision |", "|---|---|---|"]
    L += [f"| {k} | {v} | {DECISION.get(k, 'drop')} |" for k, v in sorted(indep.items()) if v]
    L += ["", f"PII in the raw file: emails {pii_raw['EMAIL']}, phones {pii_raw['PHONE']}, cards {pii_raw['CARD']} -> masked, not dropped.", "",
          "## (b) Sequential funnel (rows remaining after each check, in order)", "",
          "A row is counted at the first check it fails (a row with two problems appears once).", "",
         "| check | before | dropped | after | reasons -> decision |", "|---|---|---|---|---|"]
    for name, before, why, after in funnel:
        reasons = "<br>".join(f"{k}: {v} -> {DECISION.get(k, 'drop')}" for k, v in why.items()) or "-"
        L.append(f"| {name} | {before} | {before - after} | {after} | {reasons} |")
    L += ["", f"Repaired (kept): {repaired['tool_call']} tool calls (`orderId` -> `order_id`, category lowercased/stripped).", "",
          "## 6. Duplicates", f"- Removed {sum(why.values())} duplicates (kept the first id per cluster).",
          f"- Duplicates that **disagree on the tool call**: {len(disagree)} (evidence of label noise): {disagree[:5]}", "",
          "## 7. PII masked (customer message + ticket summary)",
          f"- emails: {pii_count['EMAIL']}, phones: {pii_count['PHONE']}, cards: {pii_count['CARD']}; rows changed: {pii_count['rows_changed']}",
          "- ORD-/TCK- ids and dates are not masked (checked by digit-count rules).", "",
          "## 8. Splits (stratified on tool and category, seed 42)", "", "| stratum | train | val | test |", "|---|---|---|---|"]
    cnt = {n: collections.Counter(stratum(r) for r in p) for n, p in [("train", train), ("val", val), ("test", test)]}
    for k in sorted(strata):
        L.append(f"| {k} | {cnt['train'][k]} | {cnt['val'][k]} | {cnt['test'][k]} |")
    L.append(f"| **total** | {len(train)} | {len(val)} | {len(test)} |")
    lookup_share = sum(stratum(r) == "lookup_order" for r in clean) / len(clean)
    L += ["", f"- Imbalance: {lookup_share:.0%} of clean rows are lookup_order. Not rebalanced by deleting data; splits are stratified and eval reports per-tool metrics.",
          f"- Id overlap between splits: {len(id_overlap)}. Near-duplicate pairs across splits (same order ids, text similarity >= {SIM}): {len(sim_pairs)}. "
          f"**Max similarity between any test/val row and any train row: {max_sim:.0f} (threshold {SIM}).**",
          f"- Frozen test sha256: `{test_sha}`",
          f"- `data/raw_train.jsonl`: {len(raw_train)} raw rows (unvalidated) with val/test ids and their near-duplicates removed, for the raw-vs-clean comparison.", "",
          "## Limits", "- Grounding check is rule based (status word, item, date in any format, ticket id). It can miss subtle paraphrase errors; "
          "an LLM judge would be the next step.",
          "- Near-duplicates use character similarity >= 90 plus identical order ids; the threshold is a judgement call.",
          "- Wrong tool / wrong order id rows are dropped, not fixed, because the recorded result and reply were built for the wrong call."]
    if hard:
        L += ["", "## HARD FAILURES"] + [f"- {h}" for h in hard]
    open("data_report.md", "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
    print("\n".join(L[:30]))
    if hard:
        print("HARD FAIL:", *hard, sep="\n  ")
        sys.exit(1)


if __name__ == "__main__":
    main()
