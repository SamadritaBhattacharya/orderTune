# orderTune: fine-tune a support agent (one tool call, then a reply)

Model: **Qwen2.5-3B-Instruct** (4-bit + LoRA). Data -> validate -> baseline -> train raw / clean -> eval on frozen test.

> **Stand-in files.** The assignment PDF did not include `tools.py` or `conversations.jsonl`. `tools.py` (mock tools) and
> `conversations.jsonl` (made by `make_data.py`, with the problems from the PDF planted) are **my own stand-ins**.
> Drop the real files in place of them and re-run everything. `common.py` calls tools only via `run_tool` and reads
> result keys `status / item / ship_date` and a `TCK-####` id, so if the real `tools.py` differs, edit `common.py` only.

## Run (Colab T4 for steps 3-5; steps 1-2 run on a laptop)
```bash
pip install transformers peft trl bitsandbytes accelerate rapidfuzz
python make_data.py        # ONLY if you have no real conversations.jsonl
python validate.py         # -> conversations_clean.jsonl, data/{train,val,test,raw_train}.jsonl, data_report.md (exit 1 on hard fail)

python eval.py --data data/val.jsonl --name baseline                      # zero-shot baseline on validation
python train.py --train data/raw_train.jsonl --out adapters/raw           # same settings + seed for both runs
python train.py --train data/train.jsonl     --out adapters/clean

# test split: run each ONCE, never tune on it
python eval.py --data data/test.jsonl --name baseline_test
python eval.py --data data/test.jsonl --name raw   --adapter adapters/raw
python eval.py --data data/test.jsonl --name clean --adapter adapters/clean
python eval.py --table                                                    # results table; per-row outputs in results/*_rows.jsonl
```

## Environment notes
- Line endings: data files are written with LF on every OS, so the frozen test hash (`data/test.sha256`) is the same on Windows and Linux.
- Libraries are not pinned. `train.py` works on transformers 4.x and 5.x (the 3% warmup argument is chosen at runtime). Versions used are recorded in each adapter's `run_info.json`.

## Files
- `validate.py`: 8 checks, repair only deterministic things, drop the rest with a reason code, report funnel + decisions.
- `train.py`: `build_prompt` (in `common.py`) is shared with `eval.py`; loss masked to tool call + reply; LoRA r=16 alpha=32 lr=2e-4,
  3 epochs, **one setting changed from the brief: `lora_dropout=0.05` (the library default is 0)**; best checkpoint by validation loss;
  saves `run_info.json` (seed, versions, train-file sha256, config) and `log_history.json` next to the adapter.
- `eval.py`: valid call / tool / argument / grounded-reply rates, overall and per tool, greedy decoding, live tool results.
- `test_checks.py`: hand-made good/bad examples for the grounding, schema and PII checkers (`python test_checks.py`).
- Test split is frozen: its sha256 is in `data/test.sha256`; `validate.py` fails if it changes.
- The raw model trains on `data/raw_train.jsonl` (unvalidated rows, minus val/test ids and their near-duplicates) so the comparison is fair.

## Verified so far
Everything above was run end to end on a Colab T4 (Qwen2.5-3B, transformers 5.x, seed 42) on the stand-in data.
- `validate.py` passes (exit 0); `test_checks.py` passes; the chat template and loss mask were checked with the real Qwen tokenizer.
- Baseline on validation (n = 64, JSON not kept): valid / tool 92.2%, arg 92.2%, grounded 75.0%.
- Test-split results for baseline / raw / clean: `results/*.json` (summary) and `results/*_rows.jsonl` (per row); table in `WRITEUP.md`.
- Trained adapters: `adapters/raw` and `adapters/clean` (about 30 MB each), each with `run_info.json` (seed, versions, train-file sha256, config) and `log_history.json`. Training checkpoints are not kept.
- The numbers come from stand-in data, so re-run on the real files before relying on them.
