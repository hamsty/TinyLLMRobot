"""Session 2: Post-Fine-Tuning Evaluation & CPU/GPU Benchmark (Full vs. Pruned lm_head).

Evaluates the fine-tuned Tiny-LLM checkpoint on Session 1's 60 held-out test commands
across devices (CPU Grace vs. GPU Blackwell), numerical precisions (FP32, FP16, INT8,
INT4, Fixed-Point Q4.12 & Q8.8), and head modes (full 32k lm_head vs. pruned ~23-token
lm_head engineered for DE10-Lite M9K BRAM).
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import platform
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
SESSION1_DIR = SCRIPT_DIR.parent / "sessao1_baseline"
if str(SESSION1_DIR) not in sys.path:
    sys.path.insert(0, str(SESSION1_DIR))

from energy_monitor import EnergyMonitor  # noqa: E402
from metrics import evaluate_predictions, parse_robot_command  # noqa: E402
from quantization import (  # noqa: E402
    FixedPointLinear,
    SUPPORTED_PRECISIONS,
    apply_precision,
    collect_fixed_point_activation_stats,
)

from generate_dataset import format_sft_prompt  # noqa: E402
from pruned_head import compute_robot_output_token_ids, prune_model_lm_head  # noqa: E402


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _percentile(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    sorted_v = sorted(values)
    idx = (len(sorted_v) - 1) * (p / 100.0)
    lo = int(idx)
    hi = min(lo + 1, len(sorted_v) - 1)
    frac = idx - lo
    return sorted_v[lo] * (1.0 - frac) + sorted_v[hi] * frac


def _collect_hardware_info() -> Dict[str, object]:
    info: Dict[str, object] = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "os": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or "unknown",
        "cpu_count_logical": os.cpu_count(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["cuda_version"] = torch.version.cuda
        info["gpu_name"] = props.name
        info["gpu_total_memory_gb"] = round(props.total_memory / (1024**3), 2)
    return info


def load_eval_dataset(path: Path, quick: bool = False) -> List[Dict[str, object]]:
    samples: List[Dict[str, object]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                samples.append(json.loads(line))
    if quick:
        seen = set()
        subset = []
        for s in samples:
            if s["action"] not in seen:
                seen.add(s["action"])
                subset.append(s)
        return subset
    return samples


def _set_fixed_point_tracking(model: torch.nn.Module, enabled: bool) -> None:
    for mod in model.modules():
        if isinstance(mod, FixedPointLinear):
            mod.track_clipping = enabled
            if enabled:
                mod.act_clipped_total = 0
                mod.act_elements_total = 0


@torch.inference_mode()
def greedy_generate_sft_timed(
    model: torch.nn.Module,
    tokenizer,
    prompt: str,
    device: torch.device,
    max_new_tokens: int = 12,
    kept_token_ids: Optional[List[int]] = None,
) -> Tuple[str, int, int, float, float, float]:
    """Deterministic greedy decoding supporting both full and pruned lm_head."""
    enc = tokenizer(prompt, return_tensors="pt")
    input_ids = enc["input_ids"].to(device)
    input_len = int(input_ids.shape[1])

    eos_id = tokenizer.eos_token_id
    id_map = (
        torch.tensor(kept_token_ids, dtype=torch.long, device=device)
        if kept_token_ids is not None
        else None
    )

    generated_ids: List[int] = []

    _sync_device(device)
    t0 = time.perf_counter()

    # Step 0: prefill
    outputs = model(input_ids=input_ids, use_cache=True)
    local_tok = torch.argmax(outputs.logits[:, -1, :], dim=-1, keepdim=True)
    next_token = id_map[local_tok] if id_map is not None else local_tok
    past_key_values = outputs.past_key_values

    _sync_device(device)
    t_first = time.perf_counter()

    first_id = int(next_token.item())
    if eos_id is None or first_id != eos_id:
        generated_ids.append(first_id)
        for _ in range(max_new_tokens - 1):
            outputs = model(
                input_ids=next_token,
                past_key_values=past_key_values,
                use_cache=True,
            )
            local_tok = torch.argmax(outputs.logits[:, -1, :], dim=-1, keepdim=True)
            next_token = id_map[local_tok] if id_map is not None else local_tok
            past_key_values = outputs.past_key_values

            tok_id = int(next_token.item())
            if eos_id is not None and tok_id == eos_id:
                break
            generated_ids.append(tok_id)

    _sync_device(device)
    t_end = time.perf_counter()

    text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    ttft_ms = (t_first - t0) * 1000.0
    total_ms = (t_end - t0) * 1000.0
    decode_ms = max(total_ms - ttft_ms, 0.0)
    return text, input_len, len(generated_ids), ttft_ms, decode_ms, total_ms


def run_configuration(
    checkpoint_path: Path,
    tokenizer,
    dataset: List[Dict[str, object]],
    device_str: str,
    precision: str,
    head_mode: str,
    kept_token_ids: List[int],
    max_new_tokens: int,
    warmup_runs: int,
    repeats: int,
    quantize_embeddings: bool,
    int4_group_size: int,
    output_dir: Path,
) -> Dict[str, object]:
    device = torch.device(device_str)
    print(
        f"\n[RUN] device={device_str} | precision={precision} | head={head_mode} "
        f"| samples={len(dataset)} | repeats={repeats}"
    )

    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    model = AutoModelForCausalLM.from_pretrained(
        str(checkpoint_path),
        local_files_only=True,
    )

    active_kept_ids: Optional[List[int]] = None
    if head_mode == "pruned":
        active_kept_ids = prune_model_lm_head(model, kept_token_ids)

    model, q_stats = apply_precision(
        model,
        precision=precision,
        device=device,
        quantize_embeddings=quantize_embeddings,
        int4_group_size=int4_group_size,
    )
    _sync_device(device)

    # Compute exact lm_head bytes separately for FPGA reporting
    lm_head_bytes = sum(
        p.numel() * p.element_size() for p in model.lm_head.parameters()
    ) + sum(
        b.numel() * b.element_size()
        for b in model.lm_head.buffers()
        if b is not None
    )

    # Disable .item() clipping sync during timed runs so GPU latency is clean
    _set_fixed_point_tracking(model, enabled=False)

    # Warmup
    warmup_prompt = format_sft_prompt(str(dataset[0]["utterance"]))
    for _ in range(warmup_runs):
        _ = greedy_generate_sft_timed(
            model,
            tokenizer,
            warmup_prompt,
            device=device,
            max_new_tokens=max_new_tokens,
            kept_token_ids=active_kept_ids,
        )

    all_ttft_ms: List[float] = []
    all_total_ms: List[float] = []
    all_decode_ms: List[float] = []
    all_out_tokens: List[int] = []
    all_in_tokens: List[int] = []
    prediction_records: List[Dict[str, object]] = []

    with EnergyMonitor(device_type=device.type) as emon:
        for rep in range(repeats):
            for sample in dataset:
                prompt = format_sft_prompt(str(sample["utterance"]))
                gen_text, in_toks, out_toks, ttft_ms, decode_ms, total_ms = (
                    greedy_generate_sft_timed(
                        model,
                        tokenizer,
                        prompt,
                        device=device,
                        max_new_tokens=max_new_tokens,
                        kept_token_ids=active_kept_ids,
                    )
                )
                all_ttft_ms.append(ttft_ms)
                all_total_ms.append(total_ms)
                all_decode_ms.append(decode_ms)
                all_out_tokens.append(out_toks)
                all_in_tokens.append(in_toks)

                if rep == 0:
                    parsed = parse_robot_command(gen_text)
                    tpot_ms = (
                        decode_ms / max(out_toks - 1, 1) if out_toks > 1 else 0.0
                    )
                    prediction_records.append(
                        {
                            "id": sample["id"],
                            "difficulty": sample.get("difficulty", "unknown"),
                            "utterance": sample["utterance"],
                            "expected_command": sample["expected_command"],
                            "expected_action": sample["action"],
                            "expected_intensity": sample["intensity"],
                            "expected_duration": sample["duration"],
                            "raw_output": gen_text,
                            "first_line": parsed.first_line,
                            "parsed_command": parsed.normalized(),
                            "strict_valid": parsed.strict_valid,
                            "relaxed_valid": parsed.relaxed_valid,
                            "pred_action": parsed.action,
                            "pred_intensity": parsed.intensity,
                            "pred_duration": parsed.duration,
                            "input_tokens": in_toks,
                            "output_tokens": out_toks,
                            "ttft_ms": round(ttft_ms, 3),
                            "tpot_ms": round(tpot_ms, 3),
                            "total_ms": round(total_ms, 3),
                        }
                    )

    # Separate untimed 1-pass diagnostic for Fixed-Point activation clipping
    fixed_act_stats = None
    if precision.startswith("fixed_"):
        _set_fixed_point_tracking(model, enabled=True)
        for sample in dataset[: min(len(dataset), 20)]:
            prompt = format_sft_prompt(str(sample["utterance"]))
            _ = greedy_generate_sft_timed(
                model,
                tokenizer,
                prompt,
                device=device,
                max_new_tokens=max_new_tokens,
                kept_token_ids=active_kept_ids,
            )
        fixed_act_stats = collect_fixed_point_activation_stats(model)
        _set_fixed_point_tracking(model, enabled=False)

    total_inferences = len(all_total_ms)
    total_generated_tokens = sum(all_out_tokens)
    total_decode_tokens = sum(max(t - 1, 0) for t in all_out_tokens)
    total_elapsed_s = sum(all_total_ms) / 1000.0

    avg_ttft_ms = statistics.mean(all_ttft_ms)
    avg_total_ms = statistics.mean(all_total_ms)
    p50_total_ms = _percentile(all_total_ms, 50)
    p95_total_ms = _percentile(all_total_ms, 95)
    avg_tpot_ms = (
        sum(all_decode_ms) / total_decode_tokens if total_decode_tokens > 0 else 0.0
    )
    throughput_tok_s = (
        total_generated_tokens / total_elapsed_s if total_elapsed_s > 0 else 0.0
    )
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2)
        if device.type == "cuda"
        else None
    )

    nlp_metrics = evaluate_predictions(prediction_records)
    energy_dict = (
        emon.report.to_dict(
            num_inferences=total_inferences,
            total_tokens=total_generated_tokens,
        )
        if emon.report is not None
        else {}
    )

    q_dict = q_stats.to_dict()
    q_dict["lm_head_kb"] = round(lm_head_bytes / 1024.0, 2)
    q_dict["trf_plus_lm_head_mb"] = round(
        (q_stats.transformer_weight_bytes + lm_head_bytes) / (1024 * 1024), 4
    )

    pred_file = output_dir / f"predictions_{device_str}_{precision}_{head_mode}.jsonl"
    with open(pred_file, "w", encoding="utf-8") as f:
        for rec in prediction_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(
        f"  -> valid={nlp_metrics['strict_valid_rate']:.1%} | "
        f"action={nlp_metrics['action_accuracy']:.1%} | "
        f"op_match={nlp_metrics['operational_match']:.1%} | "
        f"exact={nlp_metrics['strict_exact_match']:.1%} | "
        f"lat={avg_total_ms:.1f}ms | tok/s={throughput_tok_s:.1f} | "
        f"trf+head={q_dict['trf_plus_lm_head_mb']:.2f}MB (head={q_dict['lm_head_kb']:.1f}KB) | "
        f"power={energy_dict.get('avg_power_w')}W"
    )

    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "status": "ok",
        "device": device_str,
        "precision": precision,
        "head_mode": head_mode,
        "quantization": q_dict,
        "fixed_point_activation_stats": fixed_act_stats,
        "performance": {
            "total_inferences": total_inferences,
            "avg_input_tokens": round(statistics.mean(all_in_tokens), 2),
            "avg_output_tokens": round(statistics.mean(all_out_tokens), 2),
            "total_generated_tokens": total_generated_tokens,
            "avg_ttft_ms": round(avg_ttft_ms, 3),
            "avg_tpot_ms": round(avg_tpot_ms, 3),
            "avg_total_ms": round(avg_total_ms, 3),
            "p50_total_ms": round(p50_total_ms, 3),
            "p95_total_ms": round(p95_total_ms, 3),
            "throughput_tokens_per_s": round(throughput_tok_s, 2),
            "peak_vram_mb": peak_vram_mb,
        },
        "energy": energy_dict,
        "nlp_metrics": nlp_metrics,
        "predictions_file": pred_file.name,
    }


def write_summary_csv(results: List[Dict[str, object]], csv_path: Path) -> None:
    fieldnames = [
        "device",
        "precision",
        "head_mode",
        "status",
        "total_weight_mb",
        "transformer_weight_mb",
        "lm_head_kb",
        "trf_plus_lm_head_mb",
        "strict_valid_rate",
        "action_accuracy",
        "operational_match",
        "strict_exact_match",
        "intensity_mae",
        "duration_mae",
        "avg_ttft_ms",
        "avg_tpot_ms",
        "avg_total_ms",
        "p95_total_ms",
        "throughput_tokens_per_s",
        "peak_vram_mb",
        "avg_power_w",
        "energy_per_inference_mj",
        "tokens_per_joule",
        "power_source",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            if r.get("status") != "ok":
                writer.writerow(
                    {
                        "device": r.get("device"),
                        "precision": r.get("precision"),
                        "head_mode": r.get("head_mode"),
                        "status": r.get("status"),
                    }
                )
                continue
            q, p, e, m = r["quantization"], r["performance"], r["energy"], r["nlp_metrics"]
            writer.writerow(
                {
                    "device": r["device"],
                    "precision": r["precision"],
                    "head_mode": r["head_mode"],
                    "status": "ok",
                    "total_weight_mb": q["total_weight_mb"],
                    "transformer_weight_mb": q["transformer_weight_mb"],
                    "lm_head_kb": q["lm_head_kb"],
                    "trf_plus_lm_head_mb": q["trf_plus_lm_head_mb"],
                    "strict_valid_rate": m["strict_valid_rate"],
                    "action_accuracy": m["action_accuracy"],
                    "operational_match": m["operational_match"],
                    "strict_exact_match": m["strict_exact_match"],
                    "intensity_mae": m["intensity_mae"],
                    "duration_mae": m["duration_mae"],
                    "avg_ttft_ms": p["avg_ttft_ms"],
                    "avg_tpot_ms": p["avg_tpot_ms"],
                    "avg_total_ms": p["avg_total_ms"],
                    "p95_total_ms": p["p95_total_ms"],
                    "throughput_tokens_per_s": p["throughput_tokens_per_s"],
                    "peak_vram_mb": p["peak_vram_mb"],
                    "avg_power_w": e.get("avg_power_w"),
                    "energy_per_inference_mj": e.get("energy_per_inference_mj"),
                    "tokens_per_joule": e.get("tokens_per_joule"),
                    "power_source": e.get("power_source"),
                }
            )


def write_markdown_report(
    hw_info: Dict[str, object],
    results: List[Dict[str, object]],
    kept_token_count: int,
    report_path: Path,
) -> None:
    lines = [
        "# Sessão 2 — Relatório Pós-Fine-Tuning (Tiny-LLM SFT + Quantização + Poda de `lm_head`)",
        "",
        "## 1. Ambiente de Execução",
        f"- **Data:** {hw_info.get('timestamp')}",
        f"- **SO / Arquitetura:** {hw_info.get('os')} (`{hw_info.get('machine')}`)",
        f"- **CPU:** {hw_info.get('processor')} ({hw_info.get('cpu_count_logical')} threads)",
        f"- **GPU:** {hw_info.get('gpu_name', 'N/A')} ({hw_info.get('gpu_total_memory_gb', 'N/A')} GB)"
        if hw_info.get("cuda_available")
        else "- **GPU:** Não disponível neste ambiente",
        f"- **Vocabulário podado (`lm_head`):** `{kept_token_count}` tokens (redução de ~{32000 // max(kept_token_count, 1)}× em relação aos 32.000 originais)",
        "",
        "## 2. Comparativo Pós-Fine-Tuning (60 Comandos Inéditos da Sessão 1)",
        "",
        "| Device | Precisão | `lm_head` | Trf+Head (MB) | Head (KB) | Válido | Ação | Match Op. | Exato | MAE Int. | MAE Tempo | Latência (ms) | TTFT (ms) | Tok/s | Potência (W) | mJ/Cmd |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for r in results:
        if r.get("status") != "ok":
            lines.append(
                f"| {r['device']} | `{r['precision']}` | `{r['head_mode']}` | — | — | ERRO: {r.get('error')} | — | — | — | — | — | — | — | — | — | — |"
            )
            continue
        q, p, e, m = r["quantization"], r["performance"], r["energy"], r["nlp_metrics"]
        pwr = f"{e['avg_power_w']:.2f}" if e.get("avg_power_w") is not None else "N/A"
        mj = f"{e['energy_per_inference_mj']:.2f}" if e.get("energy_per_inference_mj") is not None else "N/A"
        mae_i = f"{m['intensity_mae']:.1f}" if m.get("intensity_mae") is not None else "N/A"
        mae_t = f"{m['duration_mae']:.2f}" if m.get("duration_mae") is not None else "N/A"
        lines.append(
            f"| {r['device']} | `{r['precision']}` | `{r['head_mode']}` | "
            f"{q['trf_plus_lm_head_mb']:.2f} | {q['lm_head_kb']:.1f} | "
            f"{m['strict_valid_rate']:.1%} | {m['action_accuracy']:.1%} | "
            f"{m['operational_match']:.1%} | {m['strict_exact_match']:.1%} | "
            f"{mae_i} | {mae_t} | {p['avg_total_ms']:.1f} | {p['avg_ttft_ms']:.1f} | "
            f"{p['throughput_tokens_per_s']:.1f} | {pwr} | {mj} |"
        )

    # Fixed-point clipping summary
    fp_runs = [r for r in results if r.get("status") == "ok" and r["precision"].startswith("fixed_")]
    if fp_runs:
        lines.extend(["", "## 3. Diagnóstico de Ponto Fixo (Alinhamento DE10-Lite 18×18 DSP)", ""])
        seen = set()
        for r in fp_runs:
            key = (r["precision"], r["head_mode"])
            if key in seen:
                continue
            seen.add(key)
            act = r.get("fixed_point_activation_stats") or {}
            lines.append(
                f"- `{r['precision']}` (`head={r['head_mode']}`): "
                f"weight_clip={r['quantization']['weight_clip_rate_pct']:.4f}%, "
                f"act_clip={act.get('act_clip_rate_pct', 0.0):.4f}%"
            )

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def parse_args() -> argparse.Namespace:
    default_ckpt = SCRIPT_DIR / "checkpoints" / "tiny_llm_robot_sft"
    default_eval = SESSION1_DIR / "data" / "eval_commands.jsonl"
    default_out = SCRIPT_DIR / "results"

    parser = argparse.ArgumentParser(
        description="Session 2 post-SFT evaluation and CPU/GPU benchmark."
    )
    parser.add_argument("--checkpoint", type=Path, default=default_ckpt)
    parser.add_argument("--dataset", type=Path, default=default_eval)
    parser.add_argument("--devices", type=str, default="cpu,cuda")
    parser.add_argument(
        "--precisions",
        type=str,
        default="fp32,fp16,int8,int4,fixed_q4_12,fixed_q8_8",
    )
    parser.add_argument(
        "--head-modes",
        type=str,
        default="full,pruned",
        help="Comma-separated lm_head modes: full,pruned.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=12)
    parser.add_argument("--warmup-runs", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--int4-group-size", type=int, default=32)
    parser.add_argument("--no-quantize-embeddings", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=default_out)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    if not args.checkpoint.exists():
        print(f"[ERROR] Checkpoint not found: {args.checkpoint}. Run train_sft.py first.", file=sys.stderr)
        return 1

    args.output_dir.mkdir(parents=True, exist_ok=True)

    devices: List[str] = []
    for d in [x.strip().lower() for x in args.devices.split(",") if x.strip()]:
        if d == "cuda" and not torch.cuda.is_available():
            print("[WARN] CUDA not available; skipping 'cuda'.")
            continue
        devices.append(d)

    precisions = [p.strip().lower() for p in args.precisions.split(",") if p.strip()]
    head_modes = [h.strip().lower() for h in args.head_modes.split(",") if h.strip()]

    warmup_runs = 1 if args.quick else args.warmup_runs
    repeats = 1 if args.quick else args.repeats
    dataset = load_eval_dataset(args.dataset, quick=args.quick)
    hw_info = _collect_hardware_info()

    tokenizer = AutoTokenizer.from_pretrained(str(args.checkpoint), local_files_only=True)
    kept_token_ids = compute_robot_output_token_ids(tokenizer)

    print("=" * 76)
    print("SESSION 2 — POST-SFT BENCHMARK (CPU vs. GPU, 6 PRECISIONS, FULL vs. PRUNED HEAD)")
    print("=" * 76)
    print(f"Checkpoint:       {args.checkpoint}")
    print(f"Held-out dataset: {args.dataset} ({len(dataset)} samples, quick={args.quick})")
    print(f"Devices:          {devices}")
    print(f"Precisions:       {precisions}")
    print(f"Head modes:       {head_modes} (pruned vocab={len(kept_token_ids)} tokens)")
    print("=" * 76)

    results: List[Dict[str, object]] = []
    for device_str in devices:
        for head_mode in head_modes:
            for precision in precisions:
                try:
                    res = run_configuration(
                        checkpoint_path=args.checkpoint,
                        tokenizer=tokenizer,
                        dataset=dataset,
                        device_str=device_str,
                        precision=precision,
                        head_mode=head_mode,
                        kept_token_ids=kept_token_ids,
                        max_new_tokens=args.max_new_tokens,
                        warmup_runs=warmup_runs,
                        repeats=repeats,
                        quantize_embeddings=not args.no_quantize_embeddings,
                        int4_group_size=args.int4_group_size,
                        output_dir=args.output_dir,
                    )
                except Exception as exc:
                    print(f"  [ERROR] {device_str}/{precision}/{head_mode}: {exc}", file=sys.stderr)
                    res = {
                        "status": "error",
                        "device": device_str,
                        "precision": precision,
                        "head_mode": head_mode,
                        "error": str(exc),
                    }
                results.append(res)

    summary_json = args.output_dir / "summary.json"
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "session": "session_2_post_sft_benchmark",
                "hardware": hw_info,
                "pruned_vocab_size": len(kept_token_ids),
                "kept_token_ids": kept_token_ids,
                "results": results,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    write_summary_csv(results, args.output_dir / "summary.csv")
    write_markdown_report(hw_info, results, len(kept_token_ids), args.output_dir / "session2_report.md")

    print("\nSaved:")
    print(f"  - {summary_json}")
    print(f"  - {args.output_dir / 'summary.csv'}")
    print(f"  - {args.output_dir / 'session2_report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
