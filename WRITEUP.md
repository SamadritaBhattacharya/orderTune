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

## Data problems found (from data_report.md)
Broken JSON / made-up tool, wrong args (repaired vs dropped), invented tool results, wrong tool / wrong order id,
replies contradicting the tool, duplicates (incl. ones that disagree on the call), PII, 75%+ lookup_order imbalance. Counts: see report.

## Failure review (20 cases)
Bucket each: format / wrong tool / wrong argument / wrong category / hallucinated reply / label ambiguity -> does better data fix it?

## Next
More hard create_ticket examples; LLM judge for grounding; ambiguous and multi-id messages; retry-then-fallback to `create_ticket/other`; larger model.
