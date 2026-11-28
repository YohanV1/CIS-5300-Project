"""Strong baseline: a fine-tuned RoBERTa classifier on (claim, title + abstract).

The model reads the claim as segment 1 and the title plus abstract as segment 2,
and predicts Supports / Refutes / NEI from the <s> (CLS) token.

Two modes:

  train    fine-tune a model, keep the checkpoint with the best dev macro F1,
           then write dev predictions (and test predictions with --test).
  predict  label any pairs file with a saved checkpoint or a Hugging Face model name.
           Running predict with roberta-large-mnli and no training gives the zero-shot row.

Examples:
  # quick debug run on 32 pairs (needs a GPU; it ran out of memory on an 8 GB laptop)
  python code/strong_baseline.py train --model roberta-base --limit 32 --epochs 1 --tag debug

  # final strong baseline, one seed (run with --seed 1, 2, 3)
  python code/strong_baseline.py train --model roberta-large-mnli --lr 1e-5 --seed 1 --test

  # zero-shot MNLI model, no fine-tuning
  python code/strong_baseline.py predict --checkpoint roberta-large-mnli \
      --input data/pairs_test.jsonl --output output/zeroshot_roberta-large-mnli_test.jsonl

  # label a new file (e.g. the stress test) with a saved checkpoint
  python code/strong_baseline.py predict --checkpoint checkpoints/roberta-large-mnli_seed1 \
      --input data/stress_test.jsonl --output output/stress_roberta-large-mnli_seed1.jsonl

Evidence options (--evidence):
  full            title + full abstract (default, this is the strong baseline)
  gold_rationale  title + only the gold rationale sentences. NEI pairs have no rationale,
                  so they get 2 sentences picked at random (fixed per pair). This is for
                  later analysis, not for the M2 baseline.
"""

import argparse
import json
import math
import os
import random
import sys
import time
import zlib

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import (AutoConfig, AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

sys.path.insert(0, os.path.dirname(__file__))
from score import LABELS, compute_scores  # noqa: E402

# Our labels -> the label names an MNLI model already has.
MNLI_NAMES = {"Supports": "entailment", "Refutes": "contradiction", "NEI": "neutral"}


# ---------------------------------------------------------------- data

def read_jsonl(path, limit=None):
    with open(path) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return rows[:limit] if limit else rows


def evidence_text(row, mode):
    sents = row["abstract_sentences"]
    if mode == "full":
        chosen = sents
    elif mode == "gold_rationale":
        idx = row["rationale_sentences"]
        if not idx:  # NEI: pick 2 random sentences, fixed by the pair id
            rng = random.Random(zlib.crc32(row["id"].encode()))
            idx = sorted(rng.sample(range(len(sents)), min(2, len(sents))))
        chosen = [sents[i] for i in idx]
    else:
        raise ValueError(mode)
    return row["title"] + " " + " ".join(chosen)


def encode(rows, tokenizer, max_len, evidence):
    """Tokenize claim / evidence pairs. Only the evidence is ever truncated."""
    claims = [r["claim"] for r in rows]
    texts = [evidence_text(r, evidence) for r in rows]
    enc = tokenizer(claims, texts, truncation="only_second", max_length=max_len)
    full = tokenizer(claims, texts, truncation=False)
    n_trunc = sum(len(ids) > max_len for ids in full["input_ids"])
    items = [{"input_ids": enc["input_ids"][i], "attention_mask": enc["attention_mask"][i]}
             for i in range(len(rows))]
    return items, n_trunc


def make_loader(items, labels, tokenizer, batch_size, shuffle, seed=0):
    data = [dict(x, labels=y) for x, y in zip(items, labels)] if labels is not None else items

    def collate(batch):
        return tokenizer.pad(batch, return_tensors="pt")

    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(data, batch_size=batch_size, shuffle=shuffle, collate_fn=collate, generator=g)


# ---------------------------------------------------------------- model

def label_index(model):
    """Map each of our labels to the model's output index, read from model.config.label2id."""
    by_name = {k.lower(): v for k, v in model.config.label2id.items()}
    if all(MNLI_NAMES[lab] in by_name for lab in LABELS):
        return {lab: by_name[MNLI_NAMES[lab]] for lab in LABELS}
    if all(lab.lower() in by_name for lab in LABELS):
        return {lab: by_name[lab.lower()] for lab in LABELS}
    raise ValueError(f"Cannot map labels onto model.config.label2id = {model.config.label2id}")


def load_model(name_or_path):
    # Keep the existing head if it already has 3 labels we know (an MNLI model or one of our
    # saved checkpoints). Otherwise (e.g. roberta-base) add a fresh head.
    cfg = AutoConfig.from_pretrained(name_or_path)
    known = set(MNLI_NAMES.values()) | {lab.lower() for lab in LABELS}
    if cfg.num_labels == 3 and all(k.lower() in known for k in cfg.label2id):
        model = AutoModelForSequenceClassification.from_pretrained(name_or_path)
    else:
        # Fresh 3-way head with our own label names (e.g. roberta-base).
        model = AutoModelForSequenceClassification.from_pretrained(
            name_or_path, num_labels=3,
            id2label=dict(enumerate(LABELS)), label2id={lab: i for i, lab in enumerate(LABELS)})
    tokenizer = AutoTokenizer.from_pretrained(name_or_path)
    return model, tokenizer


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def predict_probs(model, loader, device, fp16):
    """Return an array of shape (n, 3) with probabilities in our LABELS order."""
    model.eval()
    idx = label_index(model)
    order = [idx[lab] for lab in LABELS]
    out = []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items() if k != "labels"}
        with torch.autocast("cuda", dtype=torch.float16, enabled=fp16):
            logits = model(**batch).logits.float()
        out.append(torch.softmax(logits, dim=-1)[:, order].cpu().numpy())
    return np.concatenate(out)


def write_predictions(path, rows, probs):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        for r, p in zip(rows, probs):
            f.write(json.dumps({
                "id": r["id"],
                "label": LABELS[int(p.argmax())],
                "probs": {lab: round(float(x), 6) for lab, x in zip(LABELS, p)},
            }) + "\n")


def evaluate(rows, probs):
    return compute_scores([r["label"] for r in rows], [LABELS[int(p.argmax())] for p in probs])


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------- modes

def run_train(args):
    set_seed(args.seed)
    device = pick_device(args.device)
    fp16 = args.fp16 and device.type == "cuda"
    model, tokenizer = load_model(args.model)
    if args.grad_checkpointing:
        model.gradient_checkpointing_enable()
    model.to(device)
    idx = label_index(model)
    print(f"device={device} fp16={fp16} label mapping (ours -> model index): {idx}")

    train = read_jsonl(args.train, args.limit)
    dev = read_jsonl(args.dev, args.limit)
    train_items, t_tr = encode(train, tokenizer, args.max_len, args.evidence)
    dev_items, t_dv = encode(dev, tokenizer, args.max_len, args.evidence)
    print(f"truncated to {args.max_len} tokens: train {t_tr}/{len(train)}, dev {t_dv}/{len(dev)}")

    train_loader = make_loader(train_items, [idx[r["label"]] for r in train], tokenizer,
                               args.batch_size, shuffle=True, seed=args.seed)
    dev_loader = make_loader(dev_items, None, tokenizer, args.eval_batch_size, shuffle=False)

    steps_per_epoch = math.ceil(len(train_loader) / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(args.warmup * total_steps), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=fp16)

    run_name = f"{args.model.split('/')[-1]}_seed{args.seed}" + (f"_{args.tag}" if args.tag else "")
    ckpt_dir = os.path.join(args.checkpoint_dir, run_name)
    best_f1, best_epoch, history = -1.0, None, []

    for epoch in range(1, args.epochs + 1):
        model.train()
        start, total_loss = time.time(), 0.0
        optimizer.zero_grad()
        for step, batch in enumerate(train_loader, 1):
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast("cuda", dtype=torch.float16, enabled=fp16):
                loss = model(**batch).loss / args.grad_accum
            scaler.scale(loss).backward()
            total_loss += loss.item() * args.grad_accum
            if step % args.grad_accum == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()

        dev_scores = evaluate(dev, predict_probs(model, dev_loader, device, fp16))
        history.append({"epoch": epoch, "train_loss": total_loss / len(train_loader),
                        "dev_macro_f1": dev_scores["macro_f1"], "dev_accuracy": dev_scores["accuracy"]})
        print(f"epoch {epoch}: loss {history[-1]['train_loss']:.4f}  dev macro F1 "
              f"{100 * dev_scores['macro_f1']:.1f}  acc {100 * dev_scores['accuracy']:.1f}  "
              f"({time.time() - start:.0f}s)")
        if dev_scores["macro_f1"] > best_f1:
            best_f1, best_epoch = dev_scores["macro_f1"], epoch
            model.save_pretrained(ckpt_dir)
            tokenizer.save_pretrained(ckpt_dir)

    print(f"best dev macro F1 {100 * best_f1:.1f} at epoch {best_epoch}; checkpoint in {ckpt_dir}")

    # Reload the best checkpoint and write predictions.
    model = AutoModelForSequenceClassification.from_pretrained(ckpt_dir).to(device)
    splits = [("dev", args.dev)] + ([("test", args.test_file)] if args.test else [])
    for split, path in splits:
        rows = read_jsonl(path, args.limit)
        items, _ = encode(rows, tokenizer, args.max_len, args.evidence)
        probs = predict_probs(model, make_loader(items, None, tokenizer, args.eval_batch_size, False),
                              device, fp16)
        out = os.path.join(args.output_dir, f"strong_{run_name}_{split}.jsonl")
        write_predictions(out, rows, probs)
        print(f"{split}: macro F1 {100 * evaluate(rows, probs)['macro_f1']:.1f} -> {out}")

    with open(os.path.join(ckpt_dir, "train_log.json"), "w") as f:
        json.dump({"args": vars(args), "label_index": idx, "truncated": {"train": t_tr, "dev": t_dv},
                   "best_epoch": best_epoch, "best_dev_macro_f1": best_f1, "history": history}, f, indent=2)


def run_predict(args):
    device = pick_device(args.device)
    fp16 = args.fp16 and device.type == "cuda"
    model, tokenizer = load_model(args.checkpoint)
    model.to(device)
    print(f"device={device} label mapping (ours -> model index): {label_index(model)}")
    rows = read_jsonl(args.input, args.limit)
    items, n_trunc = encode(rows, tokenizer, args.max_len, args.evidence)
    print(f"truncated to {args.max_len} tokens: {n_trunc}/{len(rows)}")
    probs = predict_probs(model, make_loader(items, None, tokenizer, args.eval_batch_size, False), device, fp16)
    write_predictions(args.output, rows, probs)
    if all("label" in r for r in rows):
        print(f"macro F1 {100 * evaluate(rows, probs)['macro_f1']:.1f}")
    print(f"wrote {len(rows)} predictions to {args.output}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)

    def common(p):
        p.add_argument("--max-len", type=int, default=512)
        p.add_argument("--evidence", choices=["full", "gold_rationale"], default="full")
        p.add_argument("--eval-batch-size", type=int, default=16)
        p.add_argument("--device", default="auto", help="auto, cuda, mps or cpu")
        p.add_argument("--no-fp16", dest="fp16", action="store_false", help="turn off fp16 on GPU")
        p.add_argument("--limit", type=int, help="only use the first N pairs of each file (debugging)")

    t = sub.add_parser("train")
    common(t)
    t.add_argument("--model", default="roberta-large-mnli")
    t.add_argument("--train", default="data/pairs_train.jsonl")
    t.add_argument("--dev", default="data/pairs_dev.jsonl")
    t.add_argument("--test-file", default="data/pairs_test.jsonl")
    t.add_argument("--test", action="store_true", help="also write test predictions from the best checkpoint")
    t.add_argument("--lr", type=float, default=1e-5)
    t.add_argument("--epochs", type=int, default=5)
    t.add_argument("--batch-size", type=int, default=8)
    t.add_argument("--grad-accum", type=int, default=2)
    t.add_argument("--warmup", type=float, default=0.1, help="fraction of steps used for linear warmup")
    t.add_argument("--weight-decay", type=float, default=0.01)
    t.add_argument("--seed", type=int, default=1)
    t.add_argument("--grad-checkpointing", action="store_true", help="save GPU memory, ~30%% slower")
    t.add_argument("--tag", default="", help="extra text for the run name")
    t.add_argument("--checkpoint-dir", default="checkpoints")
    t.add_argument("--output-dir", default="output")

    p = sub.add_parser("predict")
    common(p)
    p.add_argument("--checkpoint", required=True, help="saved checkpoint dir or Hugging Face model name")
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)

    args = ap.parse_args()
    run_train(args) if args.mode == "train" else run_predict(args)


if __name__ == "__main__":
    main()
