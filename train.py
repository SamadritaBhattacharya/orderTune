"""Part 2: LoRA fine-tune Qwen2.5-3B-Instruct (4-bit). Loss only on the agent's tool call and reply.
Usage: python train.py --train data/train.jsonl --val data/val.jsonl --out adapters/clean"""
import inspect, argparse
import hashlib
import json
import platform
import subprocess
import sys

import torch
import transformers
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import Trainer, TrainingArguments, set_seed

from common import MODEL, build_prompt, load, load_model

MAX_LEN, SEED = 512, 42


def encode(tok, msgs):
    """Tokenise the 4-turn chat in pieces; label = -100 for prompt/user/tool pieces, real ids for the 2 assistant turns."""
    ids, labels, done = [], [], ""
    for i, j in [(1, 2), (3, 4)]:                       # (turns before the assistant turn, turns including it)
        prompt, full = build_prompt(tok, msgs[:i], gen=True), build_prompt(tok, msgs[:j])
        assert prompt.startswith(done) and full.startswith(prompt), "chat template is not prefix-stable"
        ctx = tok(prompt[len(done):], add_special_tokens=False).input_ids
        ans = tok(full[len(prompt):], add_special_tokens=False).input_ids
        ids += ctx + ans
        labels += [-100] * len(ctx) + ans
        done = full
    return {"input_ids": ids[:MAX_LEN], "labels": labels[:MAX_LEN]}


def make_dataset(tok, path):
    data, skipped = [], 0
    for r in load(path):
        try:
            data.append(encode(tok, r["messages"]))
        except Exception:                               # raw file has rows that cannot be formatted (broken JSON etc.)
            skipped += 1
    print(f"{path}: {len(data)} examples, {skipped} skipped (unformattable), "
          f"{sum(len(d['input_ids']) >= MAX_LEN for d in data)} truncated at {MAX_LEN}")
    return data, skipped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", default="data/val.jsonl")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    set_seed(SEED)
    model, tok = load_model()
    train, skipped = make_dataset(tok, a.train)
    val, _ = make_dataset(tok, a.val)

    # prove the mask: decode only the unmasked tokens of one example
    ex = train[0]
    print("TRAINED-ON TEXT:\n", tok.decode([t for t, l in zip(ex["input_ids"], ex["labels"]) if l != -100]), "\n")

    model = prepare_model_for_kbit_training(model)
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                      task_type="CAUSAL_LM")
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    def collate(batch):
        n = max(len(x["input_ids"]) for x in batch)
        pad = tok.pad_token_id
        return {"input_ids": torch.tensor([x["input_ids"] + [pad] * (n - len(x["input_ids"])) for x in batch]),
                "attention_mask": torch.tensor([[1] * len(x["input_ids"]) + [0] * (n - len(x["input_ids"])) for x in batch]),
                "labels": torch.tensor([x["labels"] + [-100] * (n - len(x["labels"])) for x in batch])}

    # same 3% warmup on old and new transformers (v5 removed warmup_ratio; a float warmup_steps is the ratio)
    WARMUP = {"warmup_ratio": 0.03} if "warmup_ratio" in inspect.signature(TrainingArguments.__init__).parameters else {"warmup_steps": 0.03}
    args = TrainingArguments(
        output_dir=a.out + "/checkpoints", num_train_epochs=3, learning_rate=2e-4, lr_scheduler_type="cosine", **WARMUP,
        per_device_train_batch_size=4, gradient_accumulation_steps=4, per_device_eval_batch_size=4, fp16=True,
        logging_steps=5, eval_strategy="steps", eval_steps=10, save_strategy="steps", save_steps=10, save_total_limit=2,
        load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
        seed=SEED, report_to="none", remove_unused_columns=False)
    trainer = Trainer(model=model, args=args, train_dataset=train, eval_dataset=val, data_collator=collate)
    trainer.train()
    trainer.save_model(a.out)                           # best checkpoint (by validation loss), not the last
    json.dump(trainer.state.log_history, open(a.out + "/log_history.json", "w"), indent=1)
    info = {"base_model": MODEL, "seed": SEED, "train_file": a.train, "train_sha256": hashlib.sha256(open(a.train, "rb").read()).hexdigest(),
            "val_file": a.val, "examples_train": len(train), "examples_skipped": skipped, "best_checkpoint": trainer.state.best_model_checkpoint,
            "best_eval_loss": trainer.state.best_metric, "lora": lora.to_dict(), "training_args": args.to_dict(),
            "versions": {"python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__,
                         "peft": __import__("peft").__version__},
            "pip_freeze": [l for l in subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout.splitlines()
                           if l.split("==")[0].lower() in ("torch", "transformers", "peft", "trl", "bitsandbytes", "accelerate", "rapidfuzz")]}
    json.dump(info, open(a.out + "/run_info.json", "w"), indent=1, default=str)
    print("best checkpoint:", info["best_checkpoint"], "eval_loss:", info["best_eval_loss"])


if __name__ == "__main__":
    main()
