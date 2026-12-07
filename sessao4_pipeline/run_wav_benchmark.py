"""Reproducible WAV Audio Benchmark Runner (with Wildcard 'X' Support) for Session 4."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import statistics
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from llm_backends import UnifiedLLMBackend
from session_logger import S4_DIR, WavDatasetManager, match_command_with_wildcard
from stt_engine import FasterWhisperSTT


def run_wav_benchmark_with_backend(
    wav_mgr: WavDatasetManager,
    stt: FasterWhisperSTT,
    llm: UnifiedLLMBackend,
    output_dir: Path,
    whisper_task: str = "transcribe",
    language_override: Optional[str] = None,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Run every labeled WAV clip through faster-whisper -> Tiny-LLM (supports 'X' wildcards!)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    items = wav_mgr.load()
    if not items:
        raise RuntimeError("Dataset WAV vazio! Marque comandos na interface para salvar clipes WAV rotulados.")

    recs: List[Dict[str, Any]] = []
    stt_times, hw_times, ttft_times, wall_times, react_times, energies = [], [], [], [], [], []

    for idx, it in enumerate(items, 1):
        wav_path = wav_mgr.resolve_wav_path(it)
        if not wav_path.exists():
            continue
        lang = language_override or it.get("language", "en")
        task = "translate" if (lang == "pt" and whisper_task == "translate") else "transcribe"
        if progress_cb:
            progress_cb(f"[{idx}/{len(items)}] {it['id']} ({lang}/{task})...")

        t0 = time.perf_counter()
        stt_res = stt.transcribe_wav(wav_path, language=lang, task=task)
        llm_res = llm.infer(stt_res.text)
        t_react_ms = (time.perf_counter() - t0) * 1000.0

        stt_times.append(stt_res.stt_ms)
        hw_times.append(llm_res.hw_total_ms)
        ttft_times.append(llm_res.hw_ttft_ms)
        wall_times.append(llm_res.wall_total_ms)
        react_times.append(t_react_ms)
        energies.append(llm_res.est_chip_energy_mj)

        p = llm_res.parsed
        pred_norm = p.normalized()
        act_ok, exact_ok = match_command_with_wildcard(pred_norm, it["expected_command"])

        recs.append({
            "id": it["id"],
            "wav_rel_path": it["wav_rel_path"],
            "language": lang,
            "category": it.get("category", "clean"),
            "whisper_task": task,
            "spoken_text_ref": it.get("spoken_text_ref", ""),
            "utterance": stt_res.text,
            "expected_command": it["expected_command"],
            "raw_output": llm_res.raw_output,
            "parsed_command": pred_norm,
            "strict_valid": p.strict_valid,
            "action_match": act_ok,
            "wildcard_exact_match": exact_ok,
            "t_stt_ms": stt_res.stt_ms,
            "t_llm_hw_ms": llm_res.hw_total_ms,
            "t_llm_ttft_ms": llm_res.hw_ttft_ms,
            "t_llm_wall_ms": llm_res.wall_total_ms,
            "t_reaction_total_ms": round(t_react_ms, 2),
            "hw_decode_tok_s": llm_res.hw_decode_tok_s,
            "est_chip_energy_mj": llm_res.est_chip_energy_mj,
            "panic_triggered": llm_res.panic_triggered,
        })

    n = max(len(recs), 1)
    valid_rate = sum(1 for r in recs if r["strict_valid"]) / n
    act_acc = sum(1 for r in recs if r["action_match"]) / n
    exact_rate = sum(1 for r in recs if r["wildcard_exact_match"]) / n

    # Per-category breakdown
    by_cat: Dict[str, Any] = {}
    for cat in sorted({r["category"] for r in recs}):
        sub = [r for r in recs if r["category"] == cat]
        m = max(len(sub), 1)
        by_cat[cat] = {
            "count": len(sub),
            "strict_valid_rate": sum(1 for r in sub if r["strict_valid"]) / m,
            "action_accuracy": sum(1 for r in sub if r["action_match"]) / m,
            "strict_exact_match": sum(1 for r in sub if r["wildcard_exact_match"]) / m,
            "avg_reaction_ms": round(statistics.mean(r["t_reaction_total_ms"] for r in sub), 1),
        }

    summary: Dict[str, Any] = {
        "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
        "backend": llm.backend_kind,
        "precision": llm.precision,
        "head_mode": llm.head_mode,
        "whisper_model": stt.model_size,
        "whisper_task": whisper_task,
        "num_clips": len(recs),
        "strict_valid_rate": valid_rate,
        "action_accuracy": act_acc,
        "strict_exact_match": exact_rate,
        "avg_stt_ms": round(statistics.mean(stt_times), 2) if stt_times else 0.0,
        "avg_llm_hw_ms": round(statistics.mean(hw_times), 2) if hw_times else 0.0,
        "avg_llm_ttft_ms": round(statistics.mean(ttft_times), 2) if ttft_times else 0.0,
        "avg_llm_wall_ms": round(statistics.mean(wall_times), 2) if wall_times else 0.0,
        "avg_reaction_ms": round(statistics.mean(react_times), 2) if react_times else 0.0,
        "avg_chip_energy_mj": round(statistics.mean(energies), 2) if energies else 0.0,
        "by_category": by_cat,
    }

    (output_dir / "wav_predictions.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n", encoding="utf-8"
    )
    (output_dir / "wav_benchmark.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    md = [
        f"# Sessão 4 — Benchmark de Voz (.WAV, suporte a Wildcard `X`) — `{llm.backend_kind}` (`{llm.precision}` / `{llm.head_mode}`)",
        "",
        f"- **Data:** `{summary['timestamp']}`",
        f"- **STT:** `faster-whisper ({stt.model_size}, int8 CPU)` | **Tarefa:** `{whisper_task}`",
        f"- **Clipes avaliados:** `{len(recs)}`",
        f"- **Válido:** `{valid_rate:.1%}` | **Ação:** `{act_acc:.1%}` | **Match Exato (com `X`):** **`{exact_rate:.1%}`**",
        f"- **Decomposição do Tempo de Reação:** STT = `{summary['avg_stt_ms']:.1f} ms` | LLM HW = `{summary['avg_llm_hw_ms']:.1f} ms` (TTFT `{summary['avg_llm_ttft_ms']:.1f} ms`) | Wall+UART = `{summary['avg_llm_wall_ms']:.1f} ms` | **Reação Total = `{summary['avg_reaction_ms']:.1f} ms`**",
        f"- **Energia média chip FPGA:** `{summary['avg_chip_energy_mj']:.1f} mJ/cmd`",
        "",
        "## Desempenho por Categoria",
        "",
        "| Categoria | N | Válido | Ação | Exato (c/ `X`) | Reação Média (ms) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for cat, cm in by_cat.items():
        md.append(
            f"| `{cat}` | {cm['count']} | {cm['strict_valid_rate']:.1%} | "
            f"{cm['action_accuracy']:.1%} | {cm['strict_exact_match']:.1%} | {cm['avg_reaction_ms']:.1f} |"
        )
    md += [
        "",
        "## Resultados por Áudio",
        "",
        "| ID | Idioma | Cat | Transcrição STT | Esperado | Obtido | Match | STT (ms) | LLM (ms) | Reação (ms) |",
        "|---|---|---|---|---|---|---:|---:|---:|---:|",
    ]
    for r in recs:
        ok = "SIM" if r["wildcard_exact_match"] else "NÃO"
        md.append(
            f"| `{r['id']}` | `{r['language']}` | `{r['category']}` | {r['utterance']} | "
            f"`{r['expected_command']}` | `{r['parsed_command'] or r['raw_output']}` | {ok} | "
            f"{r['t_stt_ms']:.0f} | {r['t_llm_hw_ms']:.1f} | {r['t_reaction_total_ms']:.0f} |"
        )
    (output_dir / "wav_benchmark_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="CLI WAV Benchmark Runner (Wildcard X) for Session 4.")
    parser.add_argument("--backend", type=str, default="fpga_de10", choices=["fpga_de10", "pytorch_cpu", "pytorch_gpu"])
    parser.add_argument("--port", type=str, default="COM4")
    parser.add_argument("--precision", type=str, default="int8")
    parser.add_argument("--head-mode", type=str, default="pruned", choices=["pruned", "full"])
    parser.add_argument("--upload-weights", action="store_true")
    parser.add_argument("--whisper-model", type=str, default="base")
    parser.add_argument("--whisper-task", type=str, default="transcribe", choices=["transcribe", "translate"])
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    wav_mgr = WavDatasetManager()
    stt = FasterWhisperSTT(model_size=args.whisper_model, device="cpu", compute_type="int8")
    llm = UnifiedLLMBackend()
    try:
        print(llm.connect(
            backend_kind=args.backend,
            precision=args.precision,
            head_mode=args.head_mode,
            port=args.port,
            upload_weights=args.upload_weights,
            status_cb=print,
        ))
        out_dir = args.output_dir or (
            S4_DIR / "results_wav_benchmark" / f"run_{args.backend}_{args.precision}_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}"
        )
        summary = run_wav_benchmark_with_backend(
            wav_mgr=wav_mgr,
            stt=stt,
            llm=llm,
            output_dir=out_dir,
            whisper_task=args.whisper_task,
            progress_cb=print,
        )
        print(f"\n[DONE] Exact={summary['strict_exact_match']:.1%} | Action={summary['action_accuracy']:.1%} | "
              f"STT={summary['avg_stt_ms']:.1f}ms | LLM={summary['avg_llm_hw_ms']:.1f}ms | Reaction={summary['avg_reaction_ms']:.1f}ms")
        print(f"Saved report: {out_dir / 'wav_benchmark_report.md'}")
    finally:
        llm.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
