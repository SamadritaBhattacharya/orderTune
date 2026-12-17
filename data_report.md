# Data report

> **Note:** `tools.py` and `conversations.jsonl` were NOT provided with the assignment PDF. This report was produced on a **synthetic stand-in dataset** (`make_data.py`) and a stand-in `tools.py`, built from the PDF description. Counts below describe that synthetic data, not the reviewer's real file. Re-run `python validate.py` on the real files to refresh it.

## (a) Independent counts: rows each check flags on the raw file

Each check run on every raw row on its own (checks 3-5 only on rows with a usable tool call), so one row can appear under several reasons.

| reason | rows | decision |
|---|---|---|
| bad_args | 26 | drop: missing or extra arguments (e.g. no summary) |
| bad_tool_name | 24 | drop: made-up tool (e.g. check_order) |
| broken_json | 21 | drop: tool call is not valid JSON, cannot guess the intent |
| exact_dup | 41 | drop: identical conversation, keep first id |
| id_conflict | 6 | drop all: same id but different content, cannot tell which is right |
| near_dup | 64 | drop: near-identical customer message, keep first id |
| tool_mismatch | 74 | drop: recorded result differs from tools.py (invented data); reply was written from it |
| ungrounded_reply | 63 | drop: reply disagrees with tool result (status / date / ticket id) |
| wrong_order_id | 16 | drop: order id in the call is not the one the customer wrote |
| wrong_tool | 48 | drop: label is wrong (order id in message -> lookup_order, else create_ticket) |

PII in the raw file: emails 38, phones 53, cards 27 -> masked, not dropped.

## (b) Sequential funnel (rows remaining after each check, in order)

A row is counted at the first check it fails (a row with two problems appears once).

| check | before | dropped | after | reasons -> decision |
|---|---|---|---|---|
| raw rows | 988 | 0 | 988 | - |
| 1 structure | 988 | 0 | 988 | - |
| 1b unique ids | 988 | 6 | 982 | id_conflict: 6 -> drop all: same id but different content, cannot tell which is right |
| 2 valid tool call | 982 | 71 | 911 | bad_args: 26 -> drop: missing or extra arguments (e.g. no summary)<br>bad_tool_name: 24 -> drop: made-up tool (e.g. check_order)<br>broken_json: 21 -> drop: tool call is not valid JSON, cannot guess the intent |
| 3 real tool result | 911 | 74 | 837 | tool_mismatch: 74 -> drop: recorded result differs from tools.py (invented data); reply was written from it |
| 4 right tool / order id | 837 | 64 | 773 | wrong_tool: 48 -> drop: label is wrong (order id in message -> lookup_order, else create_ticket)<br>wrong_order_id: 16 -> drop: order id in the call is not the one the customer wrote |
| 5 grounded reply | 773 | 62 | 711 | ungrounded_reply: 62 -> drop: reply disagrees with tool result (status / date / ticket id) |
| 6 duplicates (after PII masking) | 711 | 62 | 649 | near_dup: 31 -> drop: near-identical customer message, keep first id<br>exact_dup: 31 -> drop: identical conversation, keep first id |

Repaired (kept): 31 tool calls (`orderId` -> `order_id`, category lowercased/stripped).

## 6. Duplicates
- Removed 62 duplicates (kept the first id per cluster).
- Duplicates that **disagree on the tool call**: 5 (evidence of label noise): [('C-0116', 'C-1083'), ('C-0328', 'C-1082'), ('C-0356', 'C-1081'), ('C-0672', 'C-1084'), ('C-0824', 'C-1085')]

## 7. PII masked (customer message + ticket summary)
- emails: 18, phones: 51, cards: 27; rows changed: 96
- ORD-/TCK- ids and dates are not masked (checked by digit-count rules).

## 8. Splits (stratified on tool and category, seed 42)

| stratum | train | val | test |
|---|---|---|---|
| create_ticket/account | 28 | 3 | 3 |
| create_ticket/billing | 21 | 3 | 3 |
| create_ticket/bug | 21 | 2 | 2 |
| create_ticket/other | 21 | 2 | 2 |
| lookup_order | 430 | 54 | 54 |
| **total** | 521 | 64 | 64 |

- Imbalance: 83% of clean rows are lookup_order. Not rebalanced by deleting data; splits are stratified and eval reports per-tool metrics.
- Id overlap between splits: 0. Near-duplicate pairs across splits (same order ids, text similarity >= 90): 0. **Max similarity between any test/val row and any train row: 89 (threshold 90).**
- Frozen test sha256: `f11f2e1e1e5a3d042d152e39fcd0c14a19f21ae4fe5ea62387dcf13d0eb8ec0e`
- `data/raw_train.jsonl`: 848 raw rows (unvalidated) with val/test ids and their near-duplicates removed, for the raw-vs-clean comparison.

## Limits
- Grounding check is rule based (status word, item, date in any format, ticket id). It can miss subtle paraphrase errors; an LLM judge would be the next step.
- Near-duplicates use character similarity >= 90 plus identical order ids; the threshold is a judgement call.
- Wrong tool / wrong order id rows are dropped, not fixed, because the recorded result and reply were built for the wrong call.
