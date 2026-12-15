"""Qwen extension: a small instruction-tuned LLM as a claim verifier.

Two modes, both using Qwen2.5-1.5B-Instruct by default:

  prompt   zero-shot or few-shot prompting. The model reads the abstract and the claim and is
           asked to answer Supports, Refutes or "Not enough info". We do not parse free text:
           we read the probability of the first token of each of the three answers at the
           start of the model's reply, so every pair gets exactly one of our labels.
           Few-shot demos are k training pairs (k/3 per label) whose abstracts are in neither
           dev nor test, so the model still never sees a test abstract.

  train    LoRA fine-tuning with a 3-way classification head on the last token, with the same
           protocol as the RoBERTa baseline: AdamW, linear warmup over 10% of steps, 16 pairs
           per update, 5 epochs, keep the epoch with the best dev macro F1.

Each run writes predictions for dev, test and (optionally) the claim edits:
  {out}/{run}_{dev,test,edits}.jsonl     {"id", "label", "probs"} per pair
  {out}/{run}_log.json                   settings, dev score per epoch, truncation counts
where run is qwen-zs, qwen-fs{k}_seed{s}, or qwen-ft_seed{s} (plus --tag).

Examples (from the repository root):
  python "Final Submission/code/qwen_baseline.py" prompt --shots 0
  python "Final Submission/code/qwen_baseline.py" prompt --shots 3 --seed 1
  python "Final Submission/code/qwen_baseline.py" train --lr 2e-4 --seed 1 --test
  # quick check on a few pairs with a tiny model (CPU is fine)
  python "Final Submission/code/qwen_baseline.py" train --model Qwen/Qwen2.5-0.5B-Instruct \\
      --limit 8 --epochs 1 --tag smoke
"""

import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer
from transformers import get_linear_schedule_with_warmup
import transformers

# transformers 5 renamed from_pretrained's torch_dtype argument to dtype
DTYPE_ARG = "dtype" if int(transformers.__version__.split(".")[0]) >= 5 else "torch_dtype"

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
M2 = os.path.join(ROOT, "Milestone 2")
M3 = os.path.join(ROOT, "Milestone 3")
sys.path.insert(0, os.path.join(M2, "code"))
from score import LABELS, compute_scores  # noqa: E402

ANSWERS = {"Supports": "Supports", "Refutes": "Refutes", "NEI": "Not enough info"}
SYSTEM = ("You are an expert in biomedical research. You decide whether a research abstract "
          "supports a scientific claim.")
QUESTION = ("Does the abstract support the claim, refute it, or not give enough information to "
            "decide? Answer with exactly one of: Supports, Refutes, Not enough info.")


# ---------------------------------------------------------------- data

def read_jsonl(path, limit=None):
    with open(path) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return rows[:limit] if limit else rows


def write_predictions(path, rows, probs):
    with open(path, "w") as f:
        for r, p in zip(rows, probs):
            f.write(json.dumps({"id": r["id"], "label": LABELS[int(p.argmax())],
                                "probs": {lab: round(float(x), 6) for lab, x in zip(LABELS, p)}}) + "\n")


def macro_f1(rows, probs):
    return compute_scores([r["label"] for r in rows], [LABELS[int(p.argmax())] for p in probs])["macro_f1"]


def abstract_text(row, tokenizer, max_tokens):
    """Title plus full abstract, cut to max_tokens tokens. Returns (text, was_cut)."""
    text = row["title"] + "\n" + " ".join(row["abstract_sentences"])
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if len(ids) <= max_tokens:
        return text, False
    return tokenizer.decode(ids[:max_tokens]), True


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def amp_dtype(device):
    """bf16 on GPUs that support it (A100), fp16 on older ones (T4), none on CPU/MPS."""
    if device.type != "cuda":
        return None
    # native bf16 needs compute capability 8.0+ (A100, L4); a T4 (7.5) only emulates it, so use fp16
    return torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def eval_files(args):
    """The files every run predicts on: dev and test, and the claim edits if present."""
    files = [("dev", args.dev), ("test", args.test_file)]
    if args.edits and os.path.exists(args.edits):
        files.append(("edits", args.edits))
    return files


# ---------------------------------------------------------------- prompting

def pick_demos(train, avoid_docs, k, seed):
    """k training pairs, k/3 per label, with short abstracts not in dev or test."""
    if k == 0:
        return []
    assert k % len(LABELS) == 0, "--shots must be a multiple of 3 (same number per label)"
    rng = random.Random(seed)
    pool = [r for r in train if r["doc_id"] not in avoid_docs
            and len(" ".join(r["abstract_sentences"]).split()) <= 200]
    demos = []
    for lab in LABELS:
        cands = sorted((r for r in pool if r["label"] == lab), key=lambda r: r["id"])
        demos += rng.sample(cands, k // len(LABELS))
    rng.shuffle(demos)
    return demos


def user_message(row, tokenizer, max_tokens):
    text, cut = abstract_text(row, tokenizer, max_tokens)
    return f"Abstract:\n{text}\n\nClaim: {row['claim']}\n\n{QUESTION}", cut


def build_prompt(row, demos, tokenizer, max_tokens):
    messages = [{"role": "system", "content": SYSTEM}]
    for d in demos:
        messages += [{"role": "user", "content": user_message(d, tokenizer, max_tokens)[0]},
                     {"role": "assistant", "content": ANSWERS[d["label"]]}]
    content, cut = user_message(row, tokenizer, max_tokens)
    messages.append({"role": "user", "content": content})
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False)
    return prompt, cut


@torch.no_grad()
def prompt_probs(model, tokenizer, rows, demos, args, device):
    """Probability of each label = softmax over the first tokens of the three answers."""
    first = [tokenizer(ANSWERS[lab], add_special_tokens=False)["input_ids"][0] for lab in LABELS]
    assert len(set(first)) == 3, f"answers must start with different tokens: {first}"
    prompts, n_cut = [], 0
    for r in rows:
        p, cut = build_prompt(r, demos, tokenizer, args.max_evidence_tokens)
        prompts.append(p)
        n_cut += cut
    dtype = amp_dtype(device)
    out = []
    for i in range(0, len(prompts), args.eval_batch_size):
        enc = tokenizer(prompts[i:i + args.eval_batch_size], return_tensors="pt", padding=True,
                        add_special_tokens=False).to(device)
        with torch.autocast("cuda", dtype=dtype or torch.float32, enabled=dtype is not None):
            logits = model(**enc).logits[:, -1, :].float()  # left padding: last position is real
        out.append(torch.softmax(logits[:, first], dim=-1).cpu().numpy())
    return np.concatenate(out), n_cut


def run_prompt(args):
    set_seed(args.seed)
    device = pick_device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.padding_side = "left"
    dtype = amp_dtype(device)
    model = AutoModelForCausalLM.from_pretrained(args.model, **{DTYPE_ARG: dtype or torch.float32}).to(device)
    model.eval()

    train = read_jsonl(args.train)
    avoid = {r["doc_id"] for path in (args.dev, args.test_file) for r in read_jsonl(path)}
    demos = pick_demos(train, avoid, args.shots, args.seed)
    run = ("qwen-zs" if args.shots == 0 else f"qwen-fs{args.shots}_seed{args.seed}") + \
          (f"_{args.tag}" if args.tag else "")
    print(f"{run}: model {args.model}, device {device}, dtype {dtype}, demos {[d['id'] for d in demos]}")

    os.makedirs(args.output_dir, exist_ok=True)
    log = {"args": vars(args), "demos": [d["id"] for d in demos], "truncated": {}, "dev_macro_f1": None}
    for name, path in eval_files(args):
        rows = read_jsonl(path, args.limit)
        start = time.time()
        probs, n_cut = prompt_probs(model, tokenizer, rows, demos, args, device)
        log["truncated"][name] = n_cut
        out = os.path.join(args.output_dir, f"{run}_{name}.jsonl")
        write_predictions(out, rows, probs)
        f1 = macro_f1(rows, probs)
        if name == "dev":
            log["dev_macro_f1"] = f1
        dist = {lab: int(sum(LABELS[int(p.argmax())] == lab for p in probs)) for lab in LABELS}
        print(f"{name}: macro F1 {100 * f1:.1f}  predicted {dist}  cut {n_cut}/{len(rows)}  "
              f"({time.time() - start:.0f}s) -> {out}")
    with open(os.path.join(args.output_dir, f"{run}_log.json"), "w") as f:
        json.dump(log, f, indent=2)


# ---------------------------------------------------------------- LoRA fine-tuning

def encode_cls(rows, tokenizer, max_len):
    """Abstract first and claim last, so the last token (used by the head) has read both and
    only the abstract is ever cut."""
    items, n_cut = [], 0
    for r in rows:
        tail = tokenizer(f"\n\nClaim: {r['claim']}\n{QUESTION}", add_special_tokens=False)["input_ids"]
        head = tokenizer("Abstract:\n", add_special_tokens=False)["input_ids"]
        text, cut = abstract_text(r, tokenizer, max_len - len(head) - len(tail))
        body = tokenizer(text, add_special_tokens=False)["input_ids"]
        ids = head + body + tail
        items.append({"input_ids": ids, "attention_mask": [1] * len(ids)})
        n_cut += cut
    return items, n_cut


def make_loader(items, labels, tokenizer, batch_size, shuffle, seed=0):
    data = [dict(x, labels=y) for x, y in zip(items, labels)] if labels is not None else items
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(data, batch_size=batch_size, shuffle=shuffle, generator=g,
                      collate_fn=lambda b: tokenizer.pad(b, return_tensors="pt"))


@torch.no_grad()
def cls_probs(model, loader, device):
    model.eval()
    dtype = amp_dtype(device)
    out = []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items() if k != "labels"}
        with torch.autocast("cuda", dtype=dtype or torch.float32, enabled=dtype is not None):
            logits = model(**batch).logits.float()
        out.append(torch.softmax(logits, dim=-1).cpu().numpy())  # head outputs are in LABELS order
    return np.concatenate(out)


def run_train(args):
    from peft import LoraConfig, get_peft_model

    set_seed(args.seed)
    device = pick_device(args.device)
    dtype = amp_dtype(device)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=3, id2label=dict(enumerate(LABELS)),
        label2id={lab: i for i, lab in enumerate(LABELS)}, **{DTYPE_ARG: torch.float32})
    model.config.pad_token_id = tokenizer.pad_token_id
    lora = LoraConfig(task_type="SEQ_CLS", r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05,
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lora)
    if args.grad_checkpointing:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    model.to(device)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"device {device}, autocast {dtype}, trainable parameters {n_train / 1e6:.1f}M")

    train = read_jsonl(args.train, args.limit)
    dev = read_jsonl(args.dev, args.limit)
    train_items, cut_tr = encode_cls(train, tokenizer, args.max_len)
    dev_items, cut_dv = encode_cls(dev, tokenizer, args.max_len)
    print(f"abstracts cut to fit {args.max_len} tokens: train {cut_tr}/{len(train)}, dev {cut_dv}/{len(dev)}")
    train_loader = make_loader(train_items, [LABELS.index(r["label"]) for r in train], tokenizer,
                               args.batch_size, shuffle=True, seed=args.seed)
    dev_loader = make_loader(dev_items, None, tokenizer, args.eval_batch_size, shuffle=False)

    steps = math.ceil(len(train_loader) / args.grad_accum) * args.epochs
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(args.warmup * steps), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)

    run = f"qwen-ft_seed{args.seed}" + (f"_{args.tag}" if args.tag else "")
    best_f1, best_epoch, best_state, history = -1.0, None, None, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        start, total = time.time(), 0.0
        optimizer.zero_grad()
        for step, batch in enumerate(train_loader, 1):
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast("cuda", dtype=dtype or torch.float32, enabled=dtype is not None):
                loss = model(**batch).loss / args.grad_accum
            scaler.scale(loss).backward()
            total += loss.item() * args.grad_accum
            if step % args.grad_accum == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()
        f1 = macro_f1(dev, cls_probs(model, dev_loader, device))
        history.append({"epoch": epoch, "train_loss": total / len(train_loader), "dev_macro_f1": f1})
        print(f"epoch {epoch}: loss {history[-1]['train_loss']:.4f}  dev macro F1 {100 * f1:.1f}  "
              f"({time.time() - start:.0f}s)")
        if f1 > best_f1:
            best_f1, best_epoch = f1, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.named_parameters() if v.requires_grad}
    print(f"best dev macro F1 {100 * best_f1:.1f} at epoch {best_epoch}")

    # Restore the best epoch's LoRA and head weights, then predict.
    model.load_state_dict(best_state, strict=False)
    if args.save_dir:
        model.save_pretrained(os.path.join(args.save_dir, run))
    os.makedirs(args.output_dir, exist_ok=True)
    files = eval_files(args) if args.test else [("dev", args.dev)]
    for name, path in files:
        rows = read_jsonl(path, args.limit)
        items, _ = encode_cls(rows, tokenizer, args.max_len)
        probs = cls_probs(model, make_loader(items, None, tokenizer, args.eval_batch_size, False), device)
        out = os.path.join(args.output_dir, f"{run}_{name}.jsonl")
        write_predictions(out, rows, probs)
        print(f"{name}: macro F1 {100 * macro_f1(rows, probs):.1f} -> {out}")
    with open(os.path.join(args.output_dir, f"{run}_log.json"), "w") as f:
        json.dump({"args": vars(args), "trainable_parameters": n_train,
                   "truncated": {"train": cut_tr, "dev": cut_dv}, "best_epoch": best_epoch,
                   "best_dev_macro_f1": best_f1, "history": history}, f, indent=2)


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)

    def common(p):
        p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
        p.add_argument("--train", default=os.path.join(M2, "data", "pairs_train.jsonl"))
        p.add_argument("--dev", default=os.path.join(M2, "data", "pairs_dev.jsonl"))
        p.add_argument("--test-file", default=os.path.join(M2, "data", "pairs_test.jsonl"))
        p.add_argument("--edits", default=os.path.join(M3, "data", "pairs_edits.jsonl"),
                       help="claim edits to predict on as well (skipped if the file is missing)")
        p.add_argument("--output-dir", default=os.path.join(ROOT, "Final Submission", "output", "qwen"))
        p.add_argument("--seed", type=int, default=1)
        p.add_argument("--tag", default="")
        p.add_argument("--eval-batch-size", type=int, default=8)
        p.add_argument("--device", default="auto", help="auto, cuda, mps or cpu")
        p.add_argument("--limit", type=int, help="only use the first N pairs of each file (debugging)")

    pp = sub.add_parser("prompt", help="zero-shot or few-shot prompting")
    common(pp)
    pp.add_argument("--shots", type=int, default=0, help="number of demos, a multiple of 3")
    pp.add_argument("--max-evidence-tokens", type=int, default=1024,
                    help="cut each title + abstract to this many tokens")

    tp = sub.add_parser("train", help="LoRA fine-tuning with a classification head")
    common(tp)
    tp.add_argument("--max-len", type=int, default=1024, help="total input tokens; only the abstract is cut")
    tp.add_argument("--test", action="store_true", help="also predict on test and the edits")
    tp.add_argument("--lr", type=float, default=2e-4)
    tp.add_argument("--epochs", type=int, default=5)
    tp.add_argument("--batch-size", type=int, default=8)
    tp.add_argument("--grad-accum", type=int, default=2)
    tp.add_argument("--warmup", type=float, default=0.1)
    tp.add_argument("--weight-decay", type=float, default=0.01)
    tp.add_argument("--lora-r", type=int, default=16)
    tp.add_argument("--grad-checkpointing", action="store_true")
    tp.add_argument("--save-dir", help="save the best LoRA adapter and head here")

    args = ap.parse_args()
    run_prompt(args) if args.mode == "prompt" else run_train(args)


if __name__ == "__main__":
    main()
