# One-page write-up (fill the numbers after the Colab runs)

**Setup.** Qwen2.5-3B-Instruct, 4-bit LoRA (r16, alpha32, lr 2e-4, 3 epochs, seed 42, best checkpoint by val loss).
**Caveat:** `tools.py` and `conversations.jsonl` were not provided, so everything here was built on a synthetic stand-in; re-run on the real files.

## Results (frozen test split; n = ___, so one row = ___%; small differences are noise)
| model | valid call | tool acc | arg acc | grounded | lookup_order | create_ticket |
|---|---|---|---|---|---|---|
| zero-shot baseline | | | | | | |
| trained on raw | | | | | | |
| trained on clean | | | | | | |
(`python eval.py --table` prints this.)

## Data problems found (988 raw rows -> 649 clean; counts are from the synthetic stand-in, see data_report.md)
| problem | rows | decision |
|---|---|---|
| same id, different content | 6 | dropped (cannot tell which is right) |
| broken JSON / made-up tool (`check_order`) | 21 + 24 | dropped |
| wrong or extra arguments | 26 dropped, 31 repaired (`orderId`, `Billing` casing) | only deterministic fixes repaired |
| tool result differs from tools.py (invented data) | 74 | dropped |
| wrong tool / order id differs from the message | 48 + 16 | dropped |
| reply contradicts tool result (date / status / ticket id) | 62 | dropped by the rule-based grounding check |
| exact + near duplicates | 62 (5 pairs disagree on the call = label noise) | one kept per cluster |
| PII in messages / summaries | 38 emails, 53 phones, 27 cards | masked, not dropped |
| imbalance | 83% lookup_order | not rebalanced; stratified splits + per-tool metrics |

Limit: the grounding check is regex based and can miss paraphrase errors; an LLM judge would be the next step.

## Pipeline issues found on the first Colab run, and fixes
| # | symptom | cause | fix |
|---|---|---|---|
| 1 | `validate.py` hard-failed: "frozen test split changed", though the data was identical | `.jsonl` was written in text mode: Windows gives CRLF, Linux gives LF, and `test.sha256` was a hash of CRLF bytes | write with `newline="\n"` and regenerate the hash (commit 0f6dec4). The frozen-test check caught it; the test rows did not change |
| 2 | `train.py` crashed: `TrainingArguments got an unexpected keyword argument 'warmup_ratio'` | Colab installed transformers 5.x, which removed `warmup_ratio` (a float `warmup_steps` now means the ratio) | pick the argument from the installed signature; same 3% warmup, so the training settings are unchanged |

Both were environment differences (OS line endings, library version), not data or modelling errors. The dependency versions used for each run are saved in `run_info.json`.

## Failure review (20 cases)
Bucket each: format / wrong tool / wrong argument / wrong category / hallucinated reply / label ambiguity -> does better data fix it?

## Next
More hard create_ticket examples; LLM judge for grounding; ambiguous and multi-id messages; retry-then-fallback to `create_ticket/other`; larger model.
