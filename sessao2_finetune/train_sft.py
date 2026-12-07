"""Session 2: Supervised Fine-Tuning (SFT) of Tiny-LLM for robotic voice commands.

Trains the 1-layer Tiny-LLM (~13M params) using target-masked cross-entropy loss
so 100% of model capacity focuses on generating:
    <ACTION>|<INTENSITY>|<TIME></s>
from short prompts:
    IN: <utterance>\nOUT:

Saves the best checkpoint in standard Hugging Face format (safetensors + tokenizer)
based on held-out validation operational match & action accuracy.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
SESSION1_DIR = SCRIPT_DIR.parent / "sessao1_baseline"
if str(SESSION1_DIR) not in sys.path:
    sys.path.insert(0, str(SESSION1_DIR))

from metrics import evaluate_predictions, parse_robot_command  # noqa: E402
from generate_dataset import format_sft_prompt  # noqa: E402


class RobotCommandSFTDataset(Dataset):
    """Tokenized prompt+target dataset with -100 label masking on prompt tokens."""

    def __init__(self, jsonl_path: Path, tokenizer, max_length: int = 96):
        self.samples: List[Dict[str, object]] = []
        self.encoded: List[Tuple[List[int], List[int]]] = []
        eos_id = tokenizer.eos_token_id
        assert eos_id is not None, "Tokenizer must define eos_token_id."

        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                prompt = row.get("prompt") or format_sft_prompt(str(row["utterance"]))
                target = str(row["expected_command"]).strip()

                prompt_ids = tokenizer.encode(prompt, add_special_tokens=True)
                full_ids = tokenizer.encode(f"{prompt} {target}", add_special_tokens=True) + [eos_id]

                # Verify clean SentencePiece prefix alignment; fallback safely if ever merged
                if full_ids[: len(prompt_ids)] == prompt_ids:
                    prompt_len = len(prompt_ids)
                else:
                    target_ids = tokenizer.encode(f" {target}", add_special_tokens=False) + [eos_id]
                    full_ids = prompt_ids + target_ids
                    prompt_len = len(prompt_ids)

                if len(full_ids) > max_length:
                    full_ids = full_ids[:max_length]

                labels = [-100] * prompt_len + full_ids[prompt_len:]
                self.samples.append(row)
                self.encoded.append((full_ids, labels))

    def __len__(self) -> int:
        return len(self.encoded)

    def __getitem__(self, idx: int) -> Tuple[List[int], List[int]]:
        return self.encoded[idx]


def make_collate_fn(pad_token_id: int):
    def collate(batch: List[Tuple[List[int], List[int]]]) -> Dict[str, torch.Tensor]:
        max_len = max(len(ids) for ids, _ in batch)
        input_ids = []
        attention_mask = []
        labels = []
        for ids, lbls in batch:
            pad_n = max_len - len(ids)
            input_ids.append(ids + [pad_token_id] * pad_n)
            attention_mask.append([1] * len(ids) + [0] * pad_n)
            labels.append(lbls + [-100] * pad_n)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    return collate


@torch.inference_mode()
def evaluate_validation_generation(
    model: torch.nn.Module,
    tokenizer,
    val_samples: List[Dict[str, object]],
    device: torch.device,
    max_new_tokens: int = 12,
    max_eval_samples: int = 240,
) -> Dict[str, object]:
    """Run greedy decoding on validation samples to measure real command accuracy."""
    model.eval()
    eos_id = tokenizer.eos_token_id
    subset = val_samples[:max_eval_samples]
    records: List[Dict[str, object]] = []

    for row in subset:
        prompt = row.get("prompt") or format_sft_prompt(str(row["utterance"]))
        input_ids = tokenizer(prompt, return_tensors="pt")["input_ids"].to(device)
        out = model(input_ids=input_ids, use_cache=True)
        next_tok = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
        pkv = out.past_key_values

        gen_ids: List[int] = []
        tok_id = int(next_tok.item())
        if eos_id is None or tok_id != eos_id:
            gen_ids.append(tok_id)
            for _ in range(max_new_tokens - 1):
                out = model(input_ids=next_tok, past_key_values=pkv, use_cache=True)
                next_tok = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
                pkv = out.past_key_values
                tok_id = int(next_tok.item())
                if eos_id is not None and tok_id == eos_id:
                    break
                gen_ids.append(tok_id)

        gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
        parsed = parse_robot_command(gen_text)
        records.append(
            {
                "expected_action": row["action"],
                "expected_intensity": row["intensity"],
                "expected_duration": row["duration"],
                "strict_valid": parsed.strict_valid,
                "relaxed_valid": parsed.relaxed_valid,
                "pred_action": parsed.action,
                "pred_intensity": parsed.intensity,
                "pred_duration": parsed.duration,
            }
        )

    return evaluate_predictions(records)


def compute_val_loss(
    model: torch.nn.Module, val_loader: DataLoader, device: torch.device
) -> float:
    model.eval()
    total_loss = 0.0
    total_batches = 0
    with torch.inference_mode():
        for batch in val_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            total_loss += float(outputs.loss.item())
            total_batches += 1
    return total_loss / max(total_batches, 1)


def parse_args() -> argparse.Namespace:
    default_model = SCRIPT_DIR.parent / "Tiny-LLM"
    default_data = SCRIPT_DIR / "data"
    default_ckpt = SCRIPT_DIR / "checkpoints" / "tiny_llm_robot_sft"

    parser = argparse.ArgumentParser(description="Session 2 SFT trainer for Tiny-LLM.")
    parser.add_argument("--model-path", type=Path, default=default_model)
    parser.add_argument("--train-file", type=Path, default=default_data / "train_commands.jsonl")
    parser.add_argument("--val-file", type=Path, default=default_data / "val_commands.jsonl")
    parser.add_argument("--output-dir", type=Path, default=default_ckpt)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.08)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--device", type=str, default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-eval-samples", type=int, default=240)
    parser.add_argument("--quick", action="store_true", help="Fast smoke test (1 epoch, 64 train samples).")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    if not args.train_file.exists() or not args.val_file.exists():
        print(
            "[ERROR] Train/val dataset not found. Run generate_dataset.py first.",
            file=sys.stderr,
        )
        return 1

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    tokenizer = AutoTokenizer.from_pretrained(str(args.model_path), local_files_only=True)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    train_ds = RobotCommandSFTDataset(args.train_file, tokenizer)
    val_ds = RobotCommandSFTDataset(args.val_file, tokenizer)

    if args.quick:
        train_ds.encoded = train_ds.encoded[:64]
        train_ds.samples = train_ds.samples[:64]
        val_ds.encoded = val_ds.encoded[:12]
        val_ds.samples = val_ds.samples[:12]
        args.epochs = 1
        args.val_eval_samples = 12

    collate_fn = make_collate_fn(pad_id)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
    )

    # Train in FP32 (only ~50 MB weights, avoids FP16 underflow on 1-layer model)
    model = AutoModelForCausalLM.from_pretrained(
        str(args.model_path),
        local_files_only=True,
    ).to(dtype=torch.float32, device=device)

    total_steps = max(len(train_loader) * args.epochs, 1)
    warmup_steps = int(total_steps * args.warmup_ratio)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.95),
    )

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(warmup_steps, 1))
        progress = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    print("=" * 76)
    print("SESSION 2 — TINY-LLM SUPERVISED FINE-TUNING (SFT)")
    print("=" * 76)
    print(f"Base model:   {args.model_path}")
    print(f"Device:       {device}")
    print(f"Train/Val:    {len(train_ds)} / {len(val_ds)} samples")
    print(f"Epochs/BS/LR: {args.epochs} / {args.batch_size} / {args.lr}")
    print(f"Output dir:   {args.output_dir}")
    print("=" * 76)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    history: List[Dict[str, object]] = []
    best_score = (-1.0, -1.0, float("-inf"))
    best_epoch = 0

    t_train_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        ep_t0 = time.perf_counter()
        running_loss = 0.0

        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            outputs = model(**batch)
            loss = outputs.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            scheduler.step()
            running_loss += float(loss.item())

        train_loss = running_loss / max(len(train_loader), 1)
        val_loss = compute_val_loss(model, val_loader, device)
        val_metrics = evaluate_validation_generation(
            model,
            tokenizer,
            val_ds.samples,
            device=device,
            max_eval_samples=args.val_eval_samples,
        )
        ep_time = time.perf_counter() - ep_t0

        op_match = float(val_metrics.get("operational_match", 0.0))
        act_acc = float(val_metrics.get("action_accuracy", 0.0))
        valid_rate = float(val_metrics.get("strict_valid_rate", 0.0))
        exact_match = float(val_metrics.get("strict_exact_match", 0.0))

        ep_record = {
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "val_loss": round(val_loss, 5),
            "val_strict_valid_rate": valid_rate,
            "val_action_accuracy": act_acc,
            "val_operational_match": op_match,
            "val_strict_exact_match": exact_match,
            "lr": round(scheduler.get_last_lr()[0], 7),
            "epoch_time_s": round(ep_time, 2),
        }
        history.append(ep_record)

        score = (op_match, exact_match, -val_loss)
        marker = ""
        if score > best_score:
            best_score = score
            best_epoch = epoch
            model.save_pretrained(str(args.output_dir), safe_serialization=True)
            tokenizer.save_pretrained(str(args.output_dir))
            marker = " *BEST*"

        print(
            f"[Epoch {epoch:02d}/{args.epochs:02d}] "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
            f"valid={valid_rate:.1%} | action={act_acc:.1%} | "
            f"op_match={op_match:.1%} | exact={exact_match:.1%} | "
            f"{ep_time:.1f}s{marker}"
        )

    total_time = time.perf_counter() - t_train_start
    meta = {
        "base_model": str(args.model_path),
        "device": str(device),
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "best_epoch": best_epoch,
        "total_train_time_s": round(total_time, 2),
        "history": history,
    }
    with open(args.output_dir / "training_history.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print("=" * 76)
    print(f"Training completed in {total_time:.1f}s. Best checkpoint: epoch {best_epoch}")
    print(f"Saved model + tokenizer to: {args.output_dir}")
    print("=" * 76)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
