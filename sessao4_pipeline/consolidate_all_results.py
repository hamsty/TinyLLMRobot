"""Consolidate ALL Sessions (1, 2 GB10, 3 DE10-Lite v1/v2/v3, 4 Voice/Missions) into Charts & Tables."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
S2_JSON = ROOT_DIR / "sessao2_finetune" / "results_GB10" / "summary.json"
S3_V1_JSON = ROOT_DIR / "sessao3_fpga_verilog" / "results_de10_lite" / "fpga_benchmark.json"
S3_V2_JSON = ROOT_DIR / "sessao3_fpga_verilog" / "results_de10_lite_v2" / "fpga_benchmark.json"
S3_V3_JSON = ROOT_DIR / "sessao3_fpga_verilog" / "results_de10_lite_v3" / "fpga_benchmark.json"
OUT_DIR = Path(__file__).resolve().parent / "final_analysis"

PRECS = ["fp32", "fp16", "fixed_q4_12", "fixed_q8_8", "int8", "int4"]
PREC_LABELS = ["FP32", "FP16", "Q4.12", "Q8.8", "INT8", "INT4"]


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    s2_raw = _load_json(S2_JSON) or {}
    s2 = s2_raw.get("results", []) if isinstance(s2_raw, dict) else s2_raw
    v1 = _load_json(S3_V1_JSON) or []
    v2 = _load_json(S3_V2_JSON) or []
    v3 = _load_json(S3_V3_JSON) or []

    # Index by (precision, head_mode)
    gb_cpu = {(e["precision"], e["head_mode"]): e for e in s2 if e.get("device") == "cpu"}
    gb_gpu = {(e["precision"], e["head_mode"]): e for e in s2 if e.get("device") == "cuda"}
    fp_v1 = {(e["precision"], e.get("head_mode", "pruned")): e for e in v1}
    fp_v2 = {(e["precision"], e["head_mode"]): e for e in v2}
    fp_v3 = {(e["precision"], e["head_mode"]): e for e in v3}

    # ---- Chart 1: FPGA Architectural Evolution (v1 -> v2 -> v3) on Pruned Head ----
    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=220)
    x = np.arange(len(PRECS))
    w = 0.26
    v1_vals = [fp_v1.get((p, "pruned"), {}).get("avg_hw_total_ms", 0) for p in PRECS]
    v2_vals = [fp_v2.get((p, "pruned"), {}).get("avg_hw_total_ms", 0) for p in PRECS]
    v3_vals = [fp_v3.get((p, "pruned"), {}).get("avg_hw_total_ms", 0) for p in PRECS]

    b1 = ax.bar(x - w, v1_vals, width=w, label="DE10-Lite v1 (50MHz, 1-word)", color="#94A3B8")
    b2 = ax.bar(x, v2_vals, width=w, label="DE10-Lite v2 (50MHz Burst + 4-Bank)", color="#38BDF8")
    b3 = ax.bar(x + w, v3_vals, width=w, label="DE10-Lite v3 (100MHz + M9K + Batch B=4)", color="#22C55E")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(PREC_LABELS, fontsize=10, fontweight="bold")
    ax.set_ylabel("Latência HW por Comando (ms, escala log)")
    ax.set_title("Evolução Arquitetural na FPGA DE10-Lite (v1 -> v2 -> v3 | lm_head pruned)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend()
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            if h > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, h * 1.07, f"{h:.0f}" if h >= 100 else f"{h:.1f}", ha="center", va="bottom", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig1_fpga_evolution_v1_v2_v3.png")
    plt.close(fig)

    # ---- Chart 2: Cross-Platform Latency Comparison (GB10 GPU vs GB10 CPU vs DE10-Lite v3) ----
    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=220)
    gpu_vals = [gb_gpu.get((p, "pruned"), {}).get("performance", {}).get("avg_total_ms", 0) for p in PRECS]
    cpu_vals = [gb_cpu.get((p, "pruned"), {}).get("performance", {}).get("avg_total_ms", 0) for p in PRECS]
    b_gpu = ax.bar(x - w, gpu_vals, width=w, label="NVIDIA GB10 GPU (Blackwell ~18 W)", color="#A855F7")
    b_cpu = ax.bar(x, cpu_vals, width=w, label="NVIDIA GB10 CPU (Grace ARM64)", color="#F59E0B")
    b_fpga = ax.bar(x + w, v3_vals, width=w, label="DE10-Lite FPGA v3 (MAX 10 ~0.43 W die)", color="#22C55E")
    ax.set_xticks(x)
    ax.set_xticklabels(PREC_LABELS, fontsize=10, fontweight="bold")
    ax.set_ylabel("Latência Média por Comando (ms)")
    ax.set_title("Comparativo de Latência: GB10 GPU vs. GB10 CPU vs. DE10-Lite FPGA v3 (pruned)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend()
    for bars in (b_gpu, b_cpu, b_fpga):
        for bar in bars:
            h = bar.get_height()
            if h > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, h + 2.5, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig2_cross_platform_latency.png")
    plt.close(fig)

    # ---- Chart 3: Energy-Latency Pareto (GB10 GPU vs DE10-Lite v2 vs DE10-Lite v3) ----
    fig, ax = plt.subplots(figsize=(8.8, 5.4), dpi=220)
    for p, lbl in zip(PRECS, PREC_LABELS):
        if (p, "pruned") in gb_gpu:
            e = gb_gpu[(p, "pruned")]
            lat = e.get("performance", {}).get("avg_total_ms", 0)
            en = e.get("energy", {}).get("energy_per_inference_mj") or 0
            if lat and en:
                ax.scatter(lat, en, color="#A855F7", s=85, marker="s", zorder=4)
                ax.annotate(f"GPU {lbl}", (lat, en), xytext=(5, 4), textcoords="offset points", fontsize=8, color="#6B21A8")
        if (p, "pruned") in fp_v3:
            e = fp_v3[(p, "pruned")]
            en = e.get("est_chip_energy_mj", 0)
            ax.scatter(e["avg_hw_total_ms"], en, color="#16A34A", s=95, marker="o", zorder=5)
            ax.annotate(f"FPGA v3 {lbl}", (e["avg_hw_total_ms"], en), xytext=(5, -9), textcoords="offset points", fontsize=8, color="#166534", fontweight="bold")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Latência por Comando (ms, escala log — menor é melhor)")
    ax.set_ylabel("Energia por Comando (mJ/cmd, escala log — menor é melhor)")
    ax.set_title("Fronteira de Pareto: Latência vs. Energia (GB10 GPU placa vs. DE10-Lite v3 die*)")
    ax.grid(True, which="both", linestyle="--", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig3_pareto_latency_energy.png")
    plt.close(fig)

    # ---- Master Markdown Comparison Table ----
    md = [
        "# Consolidação Comparativa Final — GB10 (CPU/GPU) vs. DE10-Lite FPGA (v1 / v2 / v3)",
        "",
        "> *Nota metodológica:* Potência da GB10 GPU medida na placa via NVML (~17–19 W); potência da DE10-Lite medida no die MAX 10 via Quartus Power Analyzer (`0,253 W` v1, `0,274 W` v2, `0,426 W` v3, sem SDRAM/reguladores externos).",
        "",
        "## Tabela Mestre (`lm_head` `pruned` — 60 comandos)",
        "",
        "| Precisão | GB10 GPU (ms / mJ) | GB10 CPU (ms) | FPGA v1 (ms) | FPGA v2 (ms / mJ) | **FPGA v3 (ms / mJ)** | Exato v3 | Speedup v1→v3 | Speedup v2→v3 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for p in PRECS:
        g = gb_gpu.get((p, "pruned"), {})
        c = gb_cpu.get((p, "pruned"), {})
        e1 = fp_v1.get((p, "pruned"), {})
        e2 = fp_v2.get((p, "pruned"), {})
        e3 = fp_v3.get((p, "pruned"), {})
        g_ms = g.get("performance", {}).get("avg_total_ms", 0)
        g_mj = g.get("energy", {}).get("energy_per_inference_mj") or 0
        c_ms = c.get("performance", {}).get("avg_total_ms", 0)
        v1_ms = e1.get("avg_hw_total_ms", 0)
        v2_ms = e2.get("avg_hw_total_ms", 0)
        v2_mj = e2.get("est_chip_energy_mj", 0)
        v3_ms = e3.get("avg_hw_total_ms", 0)
        v3_mj = e3.get("est_chip_energy_mj", 0)
        ex3 = e3.get("nlp_metrics", {}).get("strict_exact_match", 0)
        sp13 = f"{v1_ms / v3_ms:.1f}x" if (v1_ms and v3_ms) else "—"
        sp23 = f"{v2_ms / v3_ms:.2f}x" if (v2_ms and v3_ms) else "—"
        md.append(
            f"| `{p}` | {g_ms:.1f} ms / {g_mj:.1f} mJ | {c_ms:.1f} ms | "
            f"{f'{v1_ms:.1f} ms' if v1_ms else '—'} | {v2_ms:.1f} ms / {v2_mj:.1f} mJ | "
            f"**{v3_ms:.1f} ms / {v3_mj:.1f} mJ** | **{ex3:.1%}** | {sp13} | {sp23} |"
        )
    (OUT_DIR / "master_comparison.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Generated charts & master table in: {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
