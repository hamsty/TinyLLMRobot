"""Prepare Verilog $readmemh simulation images for tb/tb_tiny_llm_core.v.

Creates:
  1. tb/sim_sdram_image.mem  : Combined 4 MB SDRAM image holding fixed_q4_12 (0x000000),
                               int8 (0x100000), and int4 (0x180000) core weights!
  2. tb/sim_fwd01_embeds.mem : Exact Q8.8 prompt embeddings for golden vector fwd_01
                               ("Move forward at 50 percent speed for 3 seconds.").
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
S3_DIR = SCRIPT_DIR.parent
ROOT_DIR = S3_DIR.parent
ARTIFACTS_DIR = ROOT_DIR / "sessao2_finetune" / "fpga_artifacts"
TB_DIR = S3_DIR / "tb"

MEM_WORDS = 0x580000  # 11.5 MB window (covers all 6 core precisions!)
BASE_WORDS = {
    "fixed_q4_12": 0x000000,
    "fixed_q8_8": 0x100000,
    "int8": 0x200000,
    "int4": 0x280000,
    "fp16": 0x300000,
    "fp32": 0x400000,
}


def main() -> int:
    TB_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Build combined 16-bit word SDRAM image
    sdram = np.zeros(MEM_WORDS, dtype=np.uint16)
    files = {
        "fixed_q4_12": ARTIFACTS_DIR / "weights_fixed_q4_12" / "sdram_core_fixed_q4_12.bin",
        "fixed_q8_8": ARTIFACTS_DIR / "weights_fixed_q8_8" / "sdram_core_fixed_q8_8.bin",
        "int8": ARTIFACTS_DIR / "weights_int8" / "sdram_core_int8.bin",
        "int4": ARTIFACTS_DIR / "weights_int4" / "sdram_core_int4.bin",
        "fp16": ARTIFACTS_DIR / "weights_fp16" / "sdram_core_fp16.bin",
        "fp32": ARTIFACTS_DIR / "weights_fp32" / "sdram_core_fp32.bin",
    }
    for name, path in files.items():
        raw = path.read_bytes()
        if len(raw) % 2 != 0:
            raw += b"\x00"
        words = np.frombuffer(raw, dtype="<u2")
        base = BASE_WORDS[name]
        sdram[base : base + len(words)] = words
        print(f"Placed {name:12s} ({len(words):7d} words) @ 0x{base:06X}")

    sdram_mem_path = TB_DIR / "sim_sdram_image.mem"
    with open(sdram_mem_path, "w", encoding="utf-8") as f:
        for w in sdram:
            f.write(f"{int(w):04X}\n")
    print(f"Saved combined SDRAM sim image -> {sdram_mem_path}")

    # 2. Extract exact Q8.8 prompt embeddings for fwd_01
    meta = json.loads(
        (ARTIFACTS_DIR / "golden_vectors" / "fwd_01" / "golden_meta.json").read_text(encoding="utf-8")
    )
    prompt_ids = meta["prompt_input_ids"]
    emb_raw = (ARTIFACTS_DIR / "weights_fixed_q4_12" / "embed_tokens.bin").read_bytes()
    embed_q4_12 = np.frombuffer(emb_raw, dtype="<i2").reshape(32000, 192)

    emb_mem_path = TB_DIR / "sim_fwd01_embeds.mem"
    with open(emb_mem_path, "w", encoding="utf-8") as f:
        for tid in prompt_ids:
            row_q8_8 = np.clip((embed_q4_12[int(tid)].astype(np.int32) + 8) >> 4, -32768, 32767)
            for v in row_q8_8:
                f.write(f"{int(v) & 0xFFFF:04X}\n")
    print(
        f"Saved fwd_01 prompt embeddings ({len(prompt_ids)} tokens x 192 = {len(prompt_ids)*192} words) "
        f"-> {emb_mem_path}"
    )
    print(f"Expected step-0 pred_local_id = {meta['step0_pred_local_id']} ('F' of {meta['expected_command']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
