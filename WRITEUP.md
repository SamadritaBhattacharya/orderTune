# One-page write-up

**Summary.** Fine-tuning takes the zero-shot baseline from 76.6% to 100% grounded replies and from 93.8% to 100% valid tool calls on the frozen test split. The data-cleaning step (988 -> 649 rows) found real planted problems, but this test cannot show that it improves the model: raw 100% vs clean 98.4% is one row. All numbers are on a synthetic stand-in dataset.

**Setup.** Qwen2.5-3B-Instruct, 4-bit LoRA (r16, alpha32, lr 2e-4, 3 epochs, seed 42, best checkpoint by val loss). Only `lora_dropout=0.05` (the library default is 0). Reason: the training sets are small (521 clean / 827 raw rows, 3 epochs), so a little regularisation guards against overfitting. Validation loss plateaued and did not rise in either run, so there was no sign of overfitting.
**Caveat:** `tools.py` and `conversations.jsonl` were not provided, so everything here was built on a synthetic stand-in; re-run on the real files.

## Results (frozen test split; n = 64, so one row = 1.6%; small differences are noise)
| model | valid call | tool acc | arg acc | grounded | lookup_order (n=54) | create_ticket (n=10) |
|---|---|---|---|---|---|---|
| zero-shot baseline | 93.8% | 93.8% | 92.2% | 76.6% | 100/100/100/80 | 60/60/50/60 |
| trained on raw | 100% | 100% | 100% | 100% | 100/100/100/100 | 100/100/100/100 |
| trained on clean | 100% | 100% | 98.4% | 100% | 100/100/100/100 | 100/100/90/100 |
(per-tool cells are valid/tool/arg/grounded. Training: raw 827 rows, best val loss 0.0584 at step 120; clean 521 rows, 0.0552 at step 99.)

**Reading it.** Fine-tuning clearly helps: it fixes every baseline format failure and the missing replies. **This test does not show that cleaning helps.** Raw scored 100% and clean 98.4%; that gap is one row (C-0624), well inside the noise at n = 64. Likely reasons, to check on the real data: (1) the stand-in data is templated, so the planted noise (about a third of the raw rows) is easy for the model to ignore; (2) the test split is clean by construction, so it cannot punish a model for having learned from bad rows; (3) the metrics are rule-based and coarse. A harder, real test set and several seeds are needed before claiming either order.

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

**PII caveat.** Emails, phones and card-like numbers are masked in the clean data and all three splits (0 left when rescanned). The raw-trained model's file is deliberately left unmasked so it "sees the mess": it still contains 38 emails and 23 cards, so that model was trained on PII. Fine for a controlled comparison; in production the raw file should be masked too. I did not test whether it leaks them.

Limit: the grounding check is regex based and can miss paraphrase errors; an LLM judge would be the next step.

## Pipeline issues found on the first Colab run, and fixes
| # | symptom | cause | fix |
|---|---|---|---|
| 1 | `validate.py` hard-failed: "frozen test split changed", though the data was identical | `.jsonl` was written in text mode: Windows gives CRLF, Linux gives LF, and `test.sha256` was a hash of CRLF bytes | write with `newline="\n"` and regenerate the hash (commit 0f6dec4). The frozen-test check caught it; the test rows did not change |
| 2 | `train.py` crashed: `TrainingArguments got an unexpected keyword argument 'warmup_ratio'` | Colab installed transformers 5.x, which removed `warmup_ratio` (a float `warmup_steps` now means the ratio) | pick the argument from the installed signature; same 3% warmup, so the training settings are unchanged |

Both were environment differences (OS line endings, library version), not data or modelling errors. The dependency versions used for each run are saved in `run_info.json`.

## Failure review (all 17 failing rows; there are fewer than 20 because the fine-tuned models almost never fail)
| model | rows | bucket | detail | does better data fix it? |
|---|---|---|---|---|
| baseline | 4 (C-0352, C-0500, C-0580, C-0624) | format | create_ticket cases answered in prose asking for an order id, no tool call | yes: fixed by both fine-tuned models |
| baseline | 11 lookup_order | format (no reply) | emits the tool call and stops, so no grounded reply | yes: fixed by both |
| baseline | 1 (C-0608) | wrong category | chose `other` for "search returns an error"; gold is `bug` | yes: fixed by both |
| clean | 1 (C-0624) | wrong category / label ambiguity | "website shows a blank page on my phone": chose `other`, gold is `bug` | partly: more bug-vs-other examples; the boundary is subjective |
| raw | 0 | | | |

Pattern: no wrong-tool, wrong-order-id or hallucinated-reply failures after fine-tuning. The only residual error is the `bug` vs `other` boundary on short create_ticket messages, the same confusion the baseline had.

## Next (in order of value)
1. **Run on the real `tools.py` / `conversations.jsonl`.** Everything here is on stand-in data; this is the first thing to redo.
2. **Make the raw-vs-clean comparison able to separate the two.** A larger and harder test set, 3+ seeds per arm, and a noise-injection sweep (0%, 10%, 30% bad rows) to see where raw starts to lose.
3. **Fix the one residual error type:** more `bug` vs `other` create_ticket examples, plus an explicit category guide in the prompt.
4. **Stronger grounding check:** an LLM judge for paraphrased replies (the current check is regex based).
5. **Harder cases:** ambiguous and multi-order-id messages, retry-then-fallback to `create_ticket/other`, and a larger model.
