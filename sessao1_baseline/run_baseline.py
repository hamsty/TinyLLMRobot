"""Session 1: Baseline evaluation and CPU/GPU benchmark for Tiny-LLM (without fine-tuning).

Evaluates the cloned Tiny-LLM model across devices (CPU / CUDA GPU) and numerical
precisions (FP32, FP16, INT8, INT4, Fixed-Point) on English robotic commands,
measuring:
- NLP accuracy (format validity, 6-class action accuracy, intensity/time MAE, exact match)
- Inference performance (TTFT, TPOT, total latency p50/p95, throughput in tokens/s)
- Memory footprint (full model & Transformer-only weight MB, peak VRAM/RSS)
- Power and energy efficiency (W, J, mJ/inference, tokens/J)
- Automated Session 1 -> Session 2 (Fine-Tuning vs. FPGA) decision gate.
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

from energy_monitor import EnergyMonitor
from metrics import (
    DECISION_THRESHOLDS,
    decide_next_session,
    evaluate_predictions,
    parse_robot_command,
)
from prompts import build_prompt
from quantization import (
    SUPPORTED_PRECISIONS,
    apply_precision,
    collect_fixed_point_activation_stats,
)


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _get_process_rss_mb() -> Optional[float]:
    """Return current process RSS in MB on Linux (via /proc/self/status) or None."""
    status_path = "/proc/self/status"
    if not os.path.exists(status_path):
        return None
    try:
        with open(status_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    kb = int(line.split()[1])
                    return round(kb / 1024.0, 2)
    except OSError:
        return None
    return None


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
    """Load evaluation JSONL dataset. If quick=True, pick 1 sample per action class (6 total)."""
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
            act = s["action"]
            if act not in seen:
                seen.add(act)
                subset.append(s)
        return subset
    return samples


@torch.inference_mode()
def greedy_generate_timed(
    model: torch.nn.Module,
    tokenizer,
    prompt: str,
    device: torch.device,
    max_new_tokens: int = 16,
    stop_on_newline: bool = True,
) -> Tuple[str, int, int, float, float, float]:
    """Run deterministic greedy decoding with KV-cache and exact TTFT/decode timing.

    Returns:
        (generated_text, input_tokens, output_tokens, ttft_ms, decode_ms, total_ms)
    """
    enc = tokenizer(prompt, return_tensors="pt")
    input_ids = enc["input_ids"].to(device)
    input_len = int(input_ids.shape[1])

    eos_id = tokenizer.eos_token_id
    generated_ids: List[int] = []

    _sync_device(device)
    t0 = time.perf_counter()

    # Step 0: Prefill + first token
    outputs = model(input_ids=input_ids, use_cache=True)
    next_token = torch.argmax(outputs.logits[:, -1, :], dim=-1, keepdim=True)
    past_key_values = outputs.past_key_values

    _sync_device(device)
    t_first = time.perf_counter()

    first_id = int(next_token.item())
    if eos_id is None or first_id != eos_id:
        generated_ids.append(first_id)

        # Autoregressive decode steps
        for _ in range(max_new_tokens - 1):
            outputs = model(
                input_ids=next_token,
                past_key_values=past_key_values,
                use_cache=True,
            )
            next_token = torch.argmax(outputs.logits[:, -1, :], dim=-1, keepdim=True)
            past_key_values = outputs.past_key_values

            tok_id = int(next_token.item())
            if eos_id is not None and tok_id == eos_id:
                break
            generated_ids.append(tok_id)

            if stop_on_newline and len(generated_ids) >= 2:
                partial = tokenizer.decode(generated_ids, skip_special_tokens=True)
                # Stop once a non-empty line finishes with a newline
                if "\n" in partial.lstrip():
                    break

    _sync_device(device)
    t_end = time.perf_counter()

    generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    ttft_ms = (t_first - t0) * 1000.0
    total_ms = (t_end - t0) * 1000.0
    decode_ms = max(total_ms - ttft_ms, 0.0)
    return generated_text, input_len, len(generated_ids), ttft_ms, decode_ms, total_ms


def _percentile(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    sorted_v = sorted(values)
    idx = (len(sorted_v) - 1) * (p / 100.0)
    lo = int(idx)
    hi = min(lo + 1, len(sorted_v) - 1)
    frac = idx - lo
    return sorted_v[lo] * (1.0 - frac) + sorted_v[hi] * frac


def run_single_configuration(
    model_path: Path,
    tokenizer,
    dataset: List[Dict[str, object]],
    device_str: str,
    precision: str,
    prompt_mode: str,
    max_new_tokens: int,
    warmup_runs: int,
    repeats: int,
    quantize_embeddings: bool,
    int4_group_size: int,
    stop_on_newline: bool,
    output_dir: Path,
) -> Dict[str, object]:
    """Load, quantize, warm up, evaluate, and benchmark one (device, precision, prompt_mode) run."""
    device = torch.device(device_str)
    print(
        f"\n[RUN] device={device_str} | precision={precision} | prompt_mode={prompt_mode} "
        f"| samples={len(dataset)} | repeats={repeats}"
    )

    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    load_t0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        str(model_path),
        local_files_only=True,
    )
    model, q_stats = apply_precision(
        model,
        precision=precision,
        device=device,
        quantize_embeddings=quantize_embeddings,
        int4_group_size=int4_group_size,
    )
    _sync_device(device)
    load_time_s = time.perf_counter() - load_t0

    # Warmup (excluded from metrics & energy)
    warmup_prompt = build_prompt(str(dataset[0]["utterance"]), mode=prompt_mode)
    for _ in range(warmup_runs):
        _ = greedy_generate_timed(
            model,
            tokenizer,
            warmup_prompt,
            device=device,
            max_new_tokens=max_new_tokens,
            stop_on_newline=stop_on_newline,
        )

    # Reset fixed-point activation telemetry after warmup
    for mod in model.modules():
        if hasattr(mod, "act_clipped_total"):
            mod.act_clipped_total = 0
            mod.act_elements_total = 0

    all_ttft_ms: List[float] = []
    all_total_ms: List[float] = []
    all_decode_ms: List[float] = []
    all_out_tokens: List[int] = []
    all_in_tokens: List[int] = []
    prediction_records: List[Dict[str, object]] = []

    with EnergyMonitor(device_type=device.type) as emon:
        for rep in range(repeats):
            for sample in dataset:
                prompt = build_prompt(str(sample["utterance"]), mode=prompt_mode)
                gen_text, in_toks, out_toks, ttft_ms, decode_ms, total_ms = (
                    greedy_generate_timed(
                        model,
                        tokenizer,
                        prompt,
                        device=device,
                        max_new_tokens=max_new_tokens,
                        stop_on_newline=stop_on_newline,
                    )
                )
                all_ttft_ms.append(ttft_ms)
                all_total_ms.append(total_ms)
                all_decode_ms.append(decode_ms)
                all_out_tokens.append(out_toks)
                all_in_tokens.append(in_toks)

                # Deterministic greedy decoding: save predictions on first pass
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
    rss_mb = _get_process_rss_mb()

    nlp_metrics = evaluate_predictions(prediction_records)
    energy_dict = (
        emon.report.to_dict(
            num_inferences=total_inferences,
            total_tokens=total_generated_tokens,
        )
        if emon.report is not None
        else {}
    )
    fixed_act_stats = (
        collect_fixed_point_activation_stats(model)
        if precision.startswith("fixed_")
        else None
    )

    # Save per-sample predictions
    pred_file = output_dir / f"predictions_{device_str}_{precision}_{prompt_mode}.jsonl"
    with open(pred_file, "w", encoding="utf-8") as f:
        for rec in prediction_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    result = {
        "status": "ok",
        "device": device_str,
        "precision": precision,
        "prompt_mode": prompt_mode,
        "load_time_s": round(load_time_s, 3),
        "quantization": q_stats.to_dict(),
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
            "process_rss_mb": rss_mb,
        },
        "energy": energy_dict,
        "nlp_metrics": nlp_metrics,
        "predictions_file": pred_file.name,
    }

    print(
        f"  -> valid={nlp_metrics['strict_valid_rate']:.1%} | "
        f"action_acc={nlp_metrics['action_accuracy']:.1%} | "
        f"op_match={nlp_metrics['operational_match']:.1%} | "
        f"avg_lat={avg_total_ms:.1f}ms | tok/s={throughput_tok_s:.1f} | "
        f"weights={q_stats.total_weight_mb:.2f}MB (trf={q_stats.transformer_weight_mb:.2f}MB) | "
        f"power={energy_dict.get('avg_power_w')}W ({energy_dict.get('power_source')})"
    )

    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return result


def write_summary_csv(results: List[Dict[str, object]], csv_path: Path) -> None:
    fieldnames = [
        "device",
        "precision",
        "prompt_mode",
        "status",
        "total_weight_mb",
        "transformer_weight_mb",
        "strict_valid_rate",
        "relaxed_valid_rate",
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
                        "prompt_mode": r.get("prompt_mode"),
                        "status": r.get("status"),
                    }
                )
                continue
            q = r["quantization"]
            p = r["performance"]
            e = r["energy"]
            m = r["nlp_metrics"]
            writer.writerow(
                {
                    "device": r["device"],
                    "precision": r["precision"],
                    "prompt_mode": r["prompt_mode"],
                    "status": "ok",
                    "total_weight_mb": q["total_weight_mb"],
                    "transformer_weight_mb": q["transformer_weight_mb"],
                    "strict_valid_rate": m["strict_valid_rate"],
                    "relaxed_valid_rate": m["relaxed_valid_rate"],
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
    decision: str,
    decision_reasons: List[str],
    best_run: Optional[Dict[str, object]],
    report_path: Path,
) -> None:
    lines: List[str] = [
        "# Sessão 1 — Relatório de Baseline (Tiny-LLM sem Fine-Tuning)",
        "",
        "## 1. Ambiente de Execução",
        f"- **Data:** {hw_info.get('timestamp')}",
        f"- **SO / Arquitetura:** {hw_info.get('os')} (`{hw_info.get('machine')}`)",
        f"- **CPU:** {hw_info.get('processor')} ({hw_info.get('cpu_count_logical')} threads)",
        f"- **GPU:** {hw_info.get('gpu_name', 'N/A')} ({hw_info.get('gpu_total_memory_gb', 'N/A')} GB)"
        if hw_info.get("cuda_available")
        else "- **GPU:** Não disponível neste ambiente",
        f"- **PyTorch / Transformers:** `{hw_info.get('torch_version')}` / `{hw_info.get('transformers_version')}`",
        "",
        "## 2. Resultados Comparativos (CPU vs. GPU e Precisões)",
        "",
        "| Device | Precisão | Modo | Pesos (MB) | Bloco Trf (MB) | Formato Válido | Acurácia Ação | Match Operacional | Latência (ms) | TTFT (ms) | Tokens/s | Potência (W) | mJ/Cmd |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for r in results:
        if r.get("status") != "ok":
            lines.append(
                f"| {r['device']} | {r['precision']} | {r['prompt_mode']} | — | — | ERRO: {r.get('error', 'falha')} | — | — | — | — | — | — | — |"
            )
            continue
        q = r["quantization"]
        p = r["performance"]
        e = r["energy"]
        m = r["nlp_metrics"]
        pwr = f"{e['avg_power_w']:.2f}" if e.get("avg_power_w") is not None else "N/A"
        mj = (
            f"{e['energy_per_inference_mj']:.2f}"
            if e.get("energy_per_inference_mj") is not None
            else "N/A"
        )
        lines.append(
            f"| {r['device']} | `{r['precision']}` | `{r['prompt_mode']}` | "
            f"{q['total_weight_mb']:.2f} | {q['transformer_weight_mb']:.2f} | "
            f"{m['strict_valid_rate']:.1%} | {m['action_accuracy']:.1%} | "
            f"{m['operational_match']:.1%} | {p['avg_total_ms']:.1f} | "
            f"{p['avg_ttft_ms']:.1f} | {p['throughput_tokens_per_s']:.1f} | {pwr} | {mj} |"
        )

    lines.extend(
        [
            "",
            "## 3. Portão de Decisão (Sessão 1 -> Sessão 2)",
            f"- **Critérios mínimos:** Formato válido >= {DECISION_THRESHOLDS['min_valid_format_rate']:.0%}, "
            f"Acurácia de Ação >= {DECISION_THRESHOLDS['min_action_accuracy']:.0%}, "
            f"Match Operacional >= {DECISION_THRESHOLDS['min_operational_match']:.0%}.",
        ]
    )

    if best_run is not None:
        bm = best_run["nlp_metrics"]
        lines.append(
            f"- **Melhor configuração sem fine-tuning:** `{best_run['device']}` / `{best_run['precision']}` / `{best_run['prompt_mode']}` "
            f"(valid={bm['strict_valid_rate']:.1%}, action={bm['action_accuracy']:.1%}, op_match={bm['operational_match']:.1%})."
        )

    verdict_pt = (
        "**EXECUTAR SESSÃO 2 (FINE-TUNING)** — o modelo base não atingiu os limiares mínimos de interpretação."
        if decision == "PROCEED_TO_SESSION_2_FINETUNING"
        else "**SEGUIR DIRETO PARA IMPLEMENTAÇÃO NO FPGA** — o baseline atingiu os limiares definidos."
    )
    lines.append(f"- **Decisão recomendada:** {verdict_pt}")
    for reason in decision_reasons:
        lines.append(f"  - {reason}")

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    default_model = script_dir.parent / "Tiny-LLM"
    default_dataset = script_dir / "data" / "eval_commands.jsonl"
    default_output = script_dir / "results"

    parser = argparse.ArgumentParser(
        description="Session 1 baseline benchmark for Tiny-LLM (CPU vs. GPU, 5 precisions, no fine-tuning)."
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=default_model,
        help=f"Path to local Tiny-LLM directory (default: {default_model})",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=default_dataset,
        help=f"Path to evaluation JSONL dataset (default: {default_dataset})",
    )
    parser.add_argument(
        "--devices",
        type=str,
        default="cpu,cuda",
        help="Comma-separated devices to test (default: cpu,cuda). Unavailable cuda is skipped.",
    )
    parser.add_argument(
        "--precisions",
        type=str,
        default="fp32,fp16,int8,int4,fixed_q4_12,fixed_q8_8",
        help=f"Comma-separated precisions from {SUPPORTED_PRECISIONS}.",
    )
    parser.add_argument(
        "--prompt-modes",
        type=str,
        default="zero_shot,few_shot",
        help="Comma-separated prompt modes: zero_shot,few_shot.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=16,
        help="Maximum generated tokens per command (default: 16).",
    )
    parser.add_argument(
        "--warmup-runs",
        type=int,
        default=5,
        help="Warmup inferences per configuration before timing (default: 5).",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=2,
        help="Full dataset passes per configuration for stable latency/energy (default: 2).",
    )
    parser.add_argument(
        "--int4-group-size",
        type=int,
        default=32,
        help="Group size for symmetric INT4 quantization (default: 32).",
    )
    parser.add_argument(
        "--no-quantize-embeddings",
        action="store_true",
        help="Keep embed_tokens in FP32 while quantizing all Linear layers.",
    )
    parser.add_argument(
        "--no-stop-on-newline",
        action="store_true",
        help="Always decode full max-new-tokens instead of stopping at newline.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=default_output,
        help=f"Directory to save results (default: {default_output}).",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Fast smoke-test mode (6 samples — 1 per action class, 1 repeat, 1 warmup).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    if not args.model_path.exists():
        print(f"[ERROR] Model directory not found: {args.model_path}", file=sys.stderr)
        return 1
    if not args.dataset.exists():
        print(f"[ERROR] Dataset file not found: {args.dataset}", file=sys.stderr)
        return 1

    args.output_dir.mkdir(parents=True, exist_ok=True)

    requested_devices = [d.strip().lower() for d in args.devices.split(",") if d.strip()]
    devices: List[str] = []
    for d in requested_devices:
        if d == "cuda" and not torch.cuda.is_available():
            print("[WARN] CUDA requested but not available on this machine; skipping 'cuda'.")
            continue
        devices.append(d)

    if not devices:
        print("[ERROR] No valid execution devices available.", file=sys.stderr)
        return 1

    precisions = [p.strip().lower() for p in args.precisions.split(",") if p.strip()]
    prompt_modes = [m.strip().lower() for m in args.prompt_modes.split(",") if m.strip()]

    warmup_runs = 1 if args.quick else args.warmup_runs
    repeats = 1 if args.quick else args.repeats
    dataset = load_eval_dataset(args.dataset, quick=args.quick)
    hw_info = _collect_hardware_info()

    print("=" * 76)
    print("SESSION 1 — TINY-LLM BASELINE BENCHMARK (NO FINE-TUNING)")
    print("=" * 76)
    print(f"Model:        {args.model_path}")
    print(f"Dataset:      {args.dataset} ({len(dataset)} samples, quick={args.quick})")
    print(f"Devices:      {devices}")
    print(f"Precisions:   {precisions}")
    print(f"Prompt modes: {prompt_modes}")
    print(f"Hardware:     {hw_info['machine']} | GPU={hw_info.get('gpu_name', 'N/A')}")
    print("=" * 76)

    tokenizer = AutoTokenizer.from_pretrained(
        str(args.model_path),
        local_files_only=True,
    )

    results: List[Dict[str, object]] = []
    for device_str in devices:
        for precision in precisions:
            for prompt_mode in prompt_modes:
                try:
                    res = run_single_configuration(
                        model_path=args.model_path,
                        tokenizer=tokenizer,
                        dataset=dataset,
                        device_str=device_str,
                        precision=precision,
                        prompt_mode=prompt_mode,
                        max_new_tokens=args.max_new_tokens,
                        warmup_runs=warmup_runs,
                        repeats=repeats,
                        quantize_embeddings=not args.no_quantize_embeddings,
                        int4_group_size=args.int4_group_size,
                        stop_on_newline=not args.no_stop_on_newline,
                        output_dir=args.output_dir,
                    )
                except Exception as exc:
                    print(
                        f"  [ERROR] {device_str}/{precision}/{prompt_mode} failed: {exc}",
                        file=sys.stderr,
                    )
                    res = {
                        "status": "error",
                        "device": device_str,
                        "precision": precision,
                        "prompt_mode": prompt_mode,
                        "error": str(exc),
                    }
                results.append(res)

    ok_runs = [r for r in results if r.get("status") == "ok"]
    best_run: Optional[Dict[str, object]] = None
    if ok_runs:
        best_run = max(
            ok_runs,
            key=lambda r: (
                r["nlp_metrics"]["operational_match"],
                r["nlp_metrics"]["action_accuracy"],
                r["nlp_metrics"]["strict_valid_rate"],
            ),
        )
        decision, reasons = decide_next_session(best_run["nlp_metrics"])
    else:
        decision = "PROCEED_TO_SESSION_2_FINETUNING"
        reasons = ["No successful benchmark configuration completed."]

    summary_payload = {
        "session": "session_1_baseline_no_finetuning",
        "hardware": hw_info,
        "config": {
            "model_path": str(args.model_path),
            "dataset": str(args.dataset),
            "num_samples": len(dataset),
            "quick": args.quick,
            "devices": devices,
            "precisions": precisions,
            "prompt_modes": prompt_modes,
            "max_new_tokens": args.max_new_tokens,
            "warmup_runs": warmup_runs,
            "repeats": repeats,
            "quantize_embeddings": not args.no_quantize_embeddings,
            "int4_group_size": args.int4_group_size,
        },
        "decision_gate": {
            "decision": decision,
            "reasons": reasons,
            "thresholds": DECISION_THRESHOLDS,
            "best_config": {
                "device": best_run["device"],
                "precision": best_run["precision"],
                "prompt_mode": best_run["prompt_mode"],
            }
            if best_run
            else None,
        },
        "results": results,
    }

    summary_json = args.output_dir / "summary.json"
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2, ensure_ascii=False)

    summary_csv = args.output_dir / "summary.csv"
    write_summary_csv(results, summary_csv)

    report_md = args.output_dir / "baseline_report.md"
    write_markdown_report(
        hw_info=hw_info,
        results=results,
        decision=decision,
        decision_reasons=reasons,
        best_run=best_run,
        report_path=report_md,
    )

    print("\n" + "=" * 76)
    print(f"DECISION GATE: {decision}")
    for reason in reasons:
        print(f"  - {reason}")
    print(f"Saved: {summary_json}")
    print(f"Saved: {summary_csv}")
    print(f"Saved: {report_md}")
    print("=" * 76)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
