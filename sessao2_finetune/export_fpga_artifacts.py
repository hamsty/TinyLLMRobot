"""Session 2 (v2): Export ALL 6 precisions (full + pruned lm_head), prefix ROM, and golden vectors for DE10-Lite.

Exports hardware-ready artifacts for Session 3 v2:
1. Pruned lm_head vocabulary table (22 tokens, < 10 KB in 16-bit fixed-point).
2. Core SDRAM images (Transformer + pruned lm_head) for ALL 6 precisions:
   - fixed_q4_12 (int16 Q4.12)
   - fixed_q8_8  (int16 Q8.8)
   - int8        (per-channel int8 + FP16 scale)
   - int4        (group-32 packed uint8 + FP16 scale)
   - fp16        (IEEE-754 float16 linear weights + Q4.12 norm weights)
   - fp32        (IEEE-754 float32 linear weights + Q4.12 norm weights)
3. Full lm_head (32,000 tokens) SDRAM slot images for ALL 6 precisions (loaded on demand at 0xD00000).
4. On-chip Prompt Prefix/Suffix ROM (prefix_rom.mem: 3 prefix tokens '<s> IN:' + 3 suffix tokens '\\nOUT:').
5. Exact memory_map.json and layer-by-layer golden vectors.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
SESSION1_DIR = SCRIPT_DIR.parent / "sessao1_baseline"
SESSION3_LUTS_DIR = SCRIPT_DIR.parent / "sessao3_fpga_verilog" / "rtl" / "luts"
if str(SESSION1_DIR) not in sys.path:
    sys.path.insert(0, str(SESSION1_DIR))

from quantization import _pack_int4_symmetric, _quantize_fixed_signed  # noqa: E402
from generate_dataset import format_sft_prompt  # noqa: E402
from pruned_head import (  # noqa: E402
    compute_robot_output_token_ids,
    describe_pruned_vocab,
    prune_model_lm_head,
)


def _write_mem_int16(tensor: torch.Tensor, path: Path) -> None:
    flat = tensor.detach().cpu().to(torch.int16).reshape(-1).tolist()
    with open(path, "w", encoding="utf-8") as f:
        for val in flat:
            f.write(f"{val & 0xFFFF:04X}\n")


def _write_bin_le(arr: np.ndarray, path: Path) -> bytes:
    raw = np.ascontiguousarray(arr).tobytes()
    with open(path, "wb") as f:
        f.write(raw)
    return raw


def _quantize_act_q8_8(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    q, _ = _quantize_fixed_signed(x, frac_bits=8, total_bits=16)
    return q, q.float() / 256.0


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    variance = x.float().pow(2).mean(dim=-1, keepdim=True)
    return x.float() * torch.rsqrt(variance + eps) * weight.float()


def _apply_rope(q: torch.Tensor, k: torch.Tensor, rope_theta: float = 10000.0):
    seq_len, head_dim = q.shape[2], q.shape[3]
    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    positions = torch.arange(seq_len, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = emb.cos()[None, None, :, :]
    sin = emb.sin()[None, None, :, :]

    def rotate_half(t: torch.Tensor) -> torch.Tensor:
        half = t.shape[-1] // 2
        return torch.cat((-t[..., half:], t[..., :half]), dim=-1)

    return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)


@torch.inference_mode()
def fixed_point_reference_step(model, input_ids: torch.Tensor, kept_token_ids: List[int]) -> Dict[str, object]:
    cfg = model.config
    layer = model.model.layers[0]
    eps = float(cfg.rms_norm_eps)
    rope_theta = float(getattr(cfg, "rope_theta", 10000.0))

    def q_w(t: torch.Tensor) -> torch.Tensor:
        q, _ = _quantize_fixed_signed(t, frac_bits=12, total_bits=16)
        return q.float() / 4096.0

    def q_linear(x: torch.Tensor, lin: torch.nn.Linear):
        _, x_q = _quantize_act_q8_8(x)
        y = F.linear(x_q, q_w(lin.weight))
        return _quantize_act_q8_8(y)

    h0_i16, h0_q = _quantize_act_q8_8(F.embedding(input_ids, q_w(model.model.embed_tokens.weight)))
    n1_i16, n1_q = _quantize_act_q8_8(_rms_norm(h0_q, q_w(layer.input_layernorm.weight), eps))
    q_i16, q_f = q_linear(n1_q, layer.self_attn.q_proj)
    k_i16, k_f = q_linear(n1_q, layer.self_attn.k_proj)
    v_i16, v_f = q_linear(n1_q, layer.self_attn.v_proj)

    bsz, seq_len, _ = h0_q.shape
    num_q, num_kv = int(cfg.num_attention_heads), int(cfg.num_key_value_heads)
    head_dim = int(cfg.hidden_size) // num_q

    q_h = q_f.view(bsz, seq_len, num_q, head_dim).transpose(1, 2)
    k_h = k_f.view(bsz, seq_len, num_kv, head_dim).transpose(1, 2)
    v_h = v_f.view(bsz, seq_len, num_kv, head_dim).transpose(1, 2)
    q_h, k_h = _apply_rope(q_h, k_h, rope_theta=rope_theta)
    if num_kv != num_q:
        k_h = k_h.repeat_interleave(num_q // num_kv, dim=1)
        v_h = v_h.repeat_interleave(num_q // num_kv, dim=1)

    scores = torch.matmul(q_h, k_h.transpose(-2, -1)) / math.sqrt(head_dim)
    scores = scores + torch.triu(torch.full((seq_len, seq_len), float("-inf")), diagonal=1)[None, None, :, :]
    attn_ctx = torch.matmul(F.softmax(scores, dim=-1), v_h).transpose(1, 2).contiguous().view(bsz, seq_len, cfg.hidden_size)
    attn_i16, attn_q = _quantize_act_q8_8(attn_ctx)

    o_i16, o_f = q_linear(attn_q, layer.self_attn.o_proj)
    res1_i16, res1_q = _quantize_act_q8_8(h0_q + o_f)
    n2_i16, n2_q = _quantize_act_q8_8(_rms_norm(res1_q, q_w(layer.post_attention_layernorm.weight), eps))
    gate_i16, gate_f = q_linear(n2_q, layer.mlp.gate_proj)
    up_i16, up_f = q_linear(n2_q, layer.mlp.up_proj)
    swiglu_i16, swiglu_q = _quantize_act_q8_8(F.silu(gate_f) * up_f)
    down_i16, down_f = q_linear(swiglu_q, layer.mlp.down_proj)
    res2_i16, res2_q = _quantize_act_q8_8(res1_q + down_f)
    fnorm_i16, fnorm_q = _quantize_act_q8_8(_rms_norm(res2_q, q_w(model.model.norm.weight), eps))
    logits_i16, logits_f = q_linear(fnorm_q, model.lm_head)

    pred_local = int(torch.argmax(logits_f[0, -1]).item())
    return {
        "embed_last_q8_8": h0_i16[0, -1],
        "logits_last_q8_8": logits_i16[0, -1],
        "pred_local_id": pred_local,
        "pred_vocab_id": int(kept_token_ids[pred_local]),
    }


def _pack_tensor_for_format(w: torch.Tensor, fmt: str, int4_group_size: int = 32) -> Tuple[bytes, bytes, Dict[str, object]]:
    """Return (weight_bytes, scale_bytes, metadata) for a 1D norm or 2D linear weight tensor."""
    wf = w.detach().cpu().float()
    if wf.ndim == 1:
        # 1D RMSNorm weights: Q8.8 for fixed_q8_8, Q4.12 for all others
        fb = 8 if fmt == "fixed_q8_8" else 12
        q_w, clipped = _quantize_fixed_signed(wf, frac_bits=fb, total_bits=16)
        raw = np.ascontiguousarray(q_w.numpy().astype("<i2")).tobytes()
        return raw, b"", {"dtype": f"int16_Q{16-fb}.{fb}", "clipped_weights": clipped}

    if fmt == "fixed_q4_12":
        q_w, clipped = _quantize_fixed_signed(wf, frac_bits=12, total_bits=16)
        raw = np.ascontiguousarray(q_w.numpy().astype("<i2")).tobytes()
        return raw, b"", {"dtype": "int16_Q4.12", "clipped_weights": clipped}

    if fmt == "fixed_q8_8":
        q_w, clipped = _quantize_fixed_signed(wf, frac_bits=8, total_bits=16)
        raw = np.ascontiguousarray(q_w.numpy().astype("<i2")).tobytes()
        return raw, b"", {"dtype": "int16_Q8.8", "clipped_weights": clipped}

    if fmt == "int8":
        max_abs = wf.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
        scale = (max_abs / 127.0).squeeze(-1).to(torch.float16)
        q_w = torch.clamp(torch.round(wf / (max_abs / 127.0)), -127, 127).to(torch.int8)
        raw_w = np.ascontiguousarray(q_w.numpy().astype(np.int8)).tobytes()
        raw_s = np.ascontiguousarray(scale.numpy().astype("<f2")).tobytes()
        return raw_w, raw_s, {"dtype": "int8_per_channel + fp16_scale"}

    if fmt == "int4":
        packed, scale, padded_in = _pack_int4_symmetric(wf, group_size=int4_group_size)
        raw_w = np.ascontiguousarray(packed.numpy().astype(np.uint8)).tobytes()
        raw_s = np.ascontiguousarray(scale.numpy().astype("<f2")).tobytes()
        return raw_w, raw_s, {
            "dtype": "uint8_packed_2x_int4 + fp16_group_scale",
            "padded_in": padded_in,
            "group_size": int4_group_size,
        }

    if fmt == "fp16":
        raw_w = np.ascontiguousarray(wf.to(torch.float16).numpy().astype("<f2")).tobytes()
        return raw_w, b"", {"dtype": "ieee754_fp16"}

    if fmt == "fp32":
        raw_w = np.ascontiguousarray(wf.numpy().astype("<f4")).tobytes()
        return raw_w, b"", {"dtype": "ieee754_fp32"}

    raise ValueError(f"Unsupported format: {fmt}")


def export_all_weights(
    model,
    full_lm_head_weight: torch.Tensor,
    out_dir: Path,
    int4_group_size: int = 32,
) -> Dict[str, object]:
    """Export ALL 6 precisions for both core (Trf + pruned lm_head) and full lm_head (32k)."""
    layer = model.model.layers[0]
    core_tensors: List[Tuple[str, torch.Tensor]] = [
        ("input_layernorm", layer.input_layernorm.weight),
        ("q_proj", layer.self_attn.q_proj.weight),
        ("k_proj", layer.self_attn.k_proj.weight),
        ("v_proj", layer.self_attn.v_proj.weight),
        ("o_proj", layer.self_attn.o_proj.weight),
        ("post_attention_layernorm", layer.post_attention_layernorm.weight),
        ("gate_proj", layer.mlp.gate_proj.weight),
        ("up_proj", layer.mlp.up_proj.weight),
        ("down_proj", layer.mlp.down_proj.weight),
        ("final_norm", model.model.norm.weight),
        ("lm_head_pruned", model.lm_head.weight),
    ]

    # Exact SDRAM 16-bit word base addresses matching tiny_llm_core.v (64 MB = 0x2000000 words)
    sdram_base_words = {
        "fixed_q4_12": 0x000000,
        "fixed_q8_8": 0x100000,
        "int8": 0x200000,
        "int4": 0x280000,
        "fp16": 0x300000,
        "fp32": 0x400000,
        "embed_tokens": 0x600000,
        "full_head_slot": 0xD00000,
    }

    memory_map: Dict[str, object] = {
        "fpga_target": "Terasic DE10-Lite (Intel MAX 10 10M50DAF484C7G)",
        "sdram_base_words": {k: f"0x{v:06X}" for k, v in sdram_base_words.items()},
        "architecture": {
            "hidden_size": int(model.config.hidden_size),
            "intermediate_size": int(model.config.intermediate_size),
            "num_hidden_layers": int(model.config.num_hidden_layers),
            "num_attention_heads": int(model.config.num_attention_heads),
            "num_key_value_heads": int(model.config.num_key_value_heads),
            "full_lm_head_vocab": int(full_lm_head_weight.shape[0]),
            "pruned_lm_head_vocab": int(model.lm_head.out_features),
            "rms_norm_eps": float(model.config.rms_norm_eps),
        },
        "formats": {},
    }

    all_formats = ("fixed_q4_12", "fixed_q8_8", "int8", "int4", "fp16", "fp32")
    file_suffix = {
        "fixed_q4_12": "q4_12",
        "fixed_q8_8": "q8_8",
        "int8": "int8",
        "int4": "int4",
        "fp16": "fp16",
        "fp32": "fp32",
    }

    # Export embed_tokens once in Q4.12 (int16)
    emb_dir = out_dir / "weights_fixed_q4_12"
    emb_dir.mkdir(parents=True, exist_ok=True)
    emb_q4, emb_clipped = _quantize_fixed_signed(model.model.embed_tokens.weight, frac_bits=12, total_bits=16)
    emb_raw = _write_bin_le(emb_q4.numpy().astype("<i2"), emb_dir / "embed_tokens.bin")

    for fmt in all_formats:
        fmt_dir = out_dir / f"weights_{fmt}"
        fmt_dir.mkdir(parents=True, exist_ok=True)
        sdram_core = bytearray()
        entries = []

        for name, w in core_tensors:
            raw_w, raw_s, meta = _pack_tensor_for_format(w, fmt, int4_group_size=int4_group_size)
            assert len(raw_w) % 2 == 0 and len(raw_s) % 2 == 0, f"Unaligned byte length for {fmt}/{name}"
            off_w = len(sdram_core)
            sdram_core.extend(raw_w)
            off_s = len(sdram_core)
            sdram_core.extend(raw_s)

            entry = {
                "name": name,
                "shape": list(w.shape),
                "weight_bytes": len(raw_w),
                "scale_bytes": len(raw_s),
                "sdram_offset": off_w,
                "sdram_word_offset": off_w // 2,
                **meta,
            }
            if len(raw_s) > 0:
                entry["scale_offset"] = off_s
                entry["scale_word_offset"] = off_s // 2
            entries.append(entry)

        sfx = file_suffix[fmt]
        core_file = fmt_dir / f"sdram_core_{sfx}.bin"
        core_file.write_bytes(sdram_core)

        # Export full lm_head (32,000 x 192) for the dynamic SDRAM slot at 0xD00000
        fh_w, fh_s, fh_meta = _pack_tensor_for_format(full_lm_head_weight, fmt, int4_group_size=int4_group_size)
        assert len(fh_w) % 2 == 0 and len(fh_s) % 2 == 0
        full_head_blob = fh_w + fh_s
        full_head_file = fmt_dir / f"sdram_full_head_{sfx}.bin"
        full_head_file.write_bytes(full_head_blob)

        memory_map["formats"][fmt] = {
            "sdram_base_word": sdram_base_words[fmt],
            "core_bytes": len(sdram_core),
            "core_words": len(sdram_core) // 2,
            "core_kb": round(len(sdram_core) / 1024.0, 2),
            "core_file": f"weights_{fmt}/sdram_core_{sfx}.bin",
            "full_head_slot_word": sdram_base_words["full_head_slot"],
            "full_head_weight_bytes": len(fh_w),
            "full_head_scale_bytes": len(fh_s),
            "full_head_scale_word_offset": len(fh_w) // 2,
            "full_head_total_mb": round(len(full_head_blob) / (1024 * 1024), 3),
            "full_head_file": f"weights_{fmt}/sdram_full_head_{sfx}.bin",
            "full_head_meta": fh_meta,
            "tensors": entries,
        }

    memory_map["embed_tokens"] = {
        "sdram_base_word": sdram_base_words["embed_tokens"],
        "bytes": len(emb_raw),
        "mb": round(len(emb_raw) / (1024 * 1024), 3),
        "clipped": emb_clipped,
        "file": "weights_fixed_q4_12/embed_tokens.bin",
    }
    return memory_map


def export_prefix_rom(model, tokenizer, out_dir: Path, rtl_luts_dir: Path) -> Dict[str, object]:
    """Export on-chip Q8.8 embeddings for fixed prompt prefix ('<s> IN:') and suffix ('\\nOUT:').

    Slots 0..2: prefix_ids = [1 ('<s>'), 2672 ('IN'), 29901 (':')]
    Slots 3..5: suffix_ids = [13 ('\\n'), 12015 ('OUT'), 29901 (':')]
    Total = 6 x 192 = 1,152 int16 words (padded to 2,048 words = 4 KB M9K ROM).
    """
    sample_prompt = format_sft_prompt("Move.")
    ids = tokenizer.encode(sample_prompt, add_special_tokens=True)
    # Prefix is first 3 tokens: <s>, IN, :
    # Suffix is last 3 tokens: \n, OUT, :
    prefix_ids = [int(i) for i in ids[:3]]
    suffix_ids = [int(i) for i in ids[-3:]]
    all_ids = prefix_ids + suffix_ids

    emb_q4, _ = _quantize_fixed_signed(model.model.embed_tokens.weight, frac_bits=12, total_bits=16)
    emb_np = emb_q4.numpy().astype(np.int32)

    words: List[int] = []
    for tid in all_ids:
        row_q8_8 = np.clip((emb_np[tid] + 8) >> 4, -32768, 32767)
        words.extend(int(v) & 0xFFFF for v in row_q8_8)

    # Pad to 2048 words (power-of-2 M9K ROM depth)
    while len(words) < 2048:
        words.append(0)

    rtl_luts_dir.mkdir(parents=True, exist_ok=True)
    for dest in (out_dir / "prefix_rom.mem", rtl_luts_dir / "prefix_rom.mem"):
        with open(dest, "w", encoding="utf-8") as f:
            for w in words:
                f.write(f"{w:04X}\n")

    info = {
        "prefix_token_ids": prefix_ids,
        "prefix_pieces": [tokenizer.convert_ids_to_tokens(i) for i in prefix_ids],
        "suffix_token_ids": suffix_ids,
        "suffix_pieces": [tokenizer.convert_ids_to_tokens(i) for i in suffix_ids],
        "num_tokens": len(all_ids),
        "rom_words": len(words),
        "rom_kb": round(len(words) * 2 / 1024.0, 2),
    }
    (out_dir / "prefix_rom.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


def main() -> int:
    default_ckpt = SCRIPT_DIR / "checkpoints" / "tiny_llm_robot_sft"
    default_out = SCRIPT_DIR / "fpga_artifacts"

    parser = argparse.ArgumentParser(description="Export ALL 6 precisions (full+pruned) + prefix ROM for DE10-Lite v2.")
    parser.add_argument("--checkpoint", type=Path, default=default_ckpt)
    parser.add_argument("--output-dir", type=Path, default=default_out)
    parser.add_argument("--int4-group-size", type=int, default=32)
    args = parser.parse_args()

    if not args.checkpoint.exists():
        print(f"[ERROR] Checkpoint not found: {args.checkpoint}", file=sys.stderr)
        return 1

    args.output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(str(args.checkpoint), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(str(args.checkpoint), local_files_only=True).to(
        dtype=torch.float32, device="cpu"
    )
    model.eval()

    # Save full lm_head weight before pruning
    full_lm_head_w = model.lm_head.weight.detach().clone()

    kept_token_ids = compute_robot_output_token_ids(tokenizer)
    prune_model_lm_head(model, kept_token_ids)

    vocab_desc = describe_pruned_vocab(tokenizer, kept_token_ids)
    (args.output_dir / "vocab_pruned.json").write_text(
        json.dumps(
            {
                "pruned_vocab_size": len(kept_token_ids),
                "eos_vocab_id": int(tokenizer.eos_token_id),
                "eos_local_id": kept_token_ids.index(int(tokenizer.eos_token_id)),
                "tokens": vocab_desc,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("Exporting ALL 6 precisions (core pruned + full 32k lm_head)...")
    memory_map = export_all_weights(model, full_lm_head_w, args.output_dir, int4_group_size=args.int4_group_size)
    (args.output_dir / "memory_map.json").write_text(json.dumps(memory_map, indent=2), encoding="utf-8")

    print("Exporting on-chip Prompt Prefix/Suffix ROM...")
    prefix_info = export_prefix_rom(model, tokenizer, args.output_dir, SESSION3_LUTS_DIR)

    print("\n" + "=" * 78)
    print("DE10-LITE v2 FPGA ARTIFACTS EXPORTED (6 PRECISIONS x FULL & PRUNED)")
    print("=" * 78)
    print(f"Prefix ROM: {prefix_info['prefix_pieces']} + {prefix_info['suffix_pieces']} ({prefix_info['rom_kb']} KB)")
    for fmt, info in memory_map["formats"].items():
        print(
            f"  {fmt:12s} @ {memory_map['sdram_base_words'][fmt]} | "
            f"core(pruned)={info['core_kb']:7.1f} KB ({info['core_words']:7d} w) | "
            f"full_head(32k)={info['full_head_total_mb']:6.2f} MB"
        )
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
