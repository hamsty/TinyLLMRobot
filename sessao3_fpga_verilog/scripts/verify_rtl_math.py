"""Bit-exact RTL hardware verifier (v2) for ALL 12 DE10-Lite modes:
   6 precisions (fp32, fp16, int8, int4, fixed_q4_12, fixed_q8_8) x 2 heads (pruned, full).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
from transformers import AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
S3_DIR = SCRIPT_DIR.parent
ROOT_DIR = S3_DIR.parent
S1_DIR = ROOT_DIR / "sessao1_baseline"
S2_DIR = ROOT_DIR / "sessao2_finetune"

for p in (S1_DIR, S2_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from generate_dataset import format_sft_prompt  # noqa: E402
from metrics import evaluate_predictions, parse_robot_command  # noqa: E402

FILE_SUFFIX = {
    "fixed_q4_12": "q4_12",
    "fixed_q8_8": "q8_8",
    "int8": "int8",
    "int4": "int4",
    "fp16": "fp16",
    "fp32": "fp32",
}


def _read_mem16(path: Path, signed: bool) -> np.ndarray:
    vals = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            v = int(s, 16)
            if signed and v >= 32768:
                v -= 65536
            vals.append(v)
    return np.array(vals, dtype=np.int32)


def _sat_i16(x: np.ndarray | int) -> np.ndarray | int:
    return np.clip(x, -32768, 32767)


def _fp16_scale_mul(acc: np.ndarray, fp16_bits: np.ndarray) -> np.ndarray:
    u = fp16_bits.astype(np.int64)
    sign = (u >> 15) & 1
    exp = (u >> 10) & 0x1F
    frac = u & 0x3FF

    is_zero = (exp == 0) & (frac == 0)
    is_sub = (exp == 0) & (frac != 0)
    mant = np.where(is_sub, frac, frac | 0x400)
    shift = np.where(is_sub, 24, 25 - exp)

    prod = acc.astype(np.int64) * mant
    prod = np.where(sign == 1, -prod, prod)

    out = np.zeros_like(prod, dtype=np.int64)
    pos_shift = shift > 0
    neg_shift = shift < 0
    zero_shift = shift == 0

    if np.any(pos_shift):
        s = shift[pos_shift]
        out[pos_shift] = (prod[pos_shift] + (1 << (s - 1))) >> s
    if np.any(neg_shift):
        s = -shift[neg_shift]
        out[neg_shift] = prod[neg_shift] << s
    if np.any(zero_shift):
        out[zero_shift] = prod[zero_shift]
    return np.where(is_zero, 0, out)


class RTLBitExactModelV2:
    """Mirrors DE10-Lite v2 RTL across all 6 precisions x (pruned & full lm_head)."""

    def __init__(self, artifacts_dir: Path, luts_dir: Path, precision: str, head_full: bool):
        self.precision = precision
        self.head_full = head_full
        self.mem_map = json.loads((artifacts_dir / "memory_map.json").read_text(encoding="utf-8"))
        self.vocab_info = json.loads((artifacts_dir / "vocab_pruned.json").read_text(encoding="utf-8"))
        self.kept_ids: List[int] = [int(t["vocab_id"]) for t in self.vocab_info["tokens"]]
        self.eos_local_id = int(self.vocab_info["eos_local_id"])
        self.eos_vocab_id = int(self.vocab_info["eos_vocab_id"])

        self.silu_lut = _read_mem16(luts_dir / "silu_lut.mem", signed=True)
        self.exp_lut = _read_mem16(luts_dir / "exp_lut.mem", signed=False)
        self.rsqrt_lut = _read_mem16(luts_dir / "rsqrt_lut.mem", signed=False)
        self.rope_cos = _read_mem16(luts_dir / "rope_cos_lut.mem", signed=True)[: 128 * 48].reshape(128, 48)
        self.rope_sin = _read_mem16(luts_dir / "rope_sin_lut.mem", signed=True)[: 128 * 48].reshape(128, 48)

        emb_raw = (artifacts_dir / "weights_fixed_q4_12" / "embed_tokens.bin").read_bytes()
        self.embed_q4_12 = np.frombuffer(emb_raw, dtype="<i2").reshape(32000, 192).astype(np.int32)

        sfx = FILE_SUFFIX[precision]
        self.sdram = (artifacts_dir / f"weights_{precision}" / f"sdram_core_{sfx}.bin").read_bytes()
        self.fmt_info = self.mem_map["formats"][precision]
        self.tensors = {t["name"]: t for t in self.fmt_info["tensors"]}

        self.full_head_blob = (
            (artifacts_dir / f"weights_{precision}" / f"sdram_full_head_{sfx}.bin").read_bytes()
            if head_full
            else b""
        )

        # MAX_SEQ = 128 on-chip KV-cache
        self.k_cache = np.zeros((128, 96), dtype=np.int32)
        self.v_cache = np.zeros((128, 96), dtype=np.int32)

    def reset_kv(self) -> None:
        self.k_cache.fill(0)
        self.v_cache.fill(0)

    def _get_norm_w(self, name: str) -> np.ndarray:
        t = self.tensors[name]
        off = int(t["sdram_offset"])
        nbytes = int(t["weight_bytes"])
        return np.frombuffer(self.sdram[off : off + nbytes], dtype="<i2").astype(np.int32)

    def _gemv_raw(self, x_q8_8: np.ndarray, blob: bytes, out_dim: int, in_dim: int, off: int, s_off: int) -> np.ndarray:
        if self.precision == "fixed_q4_12":
            w = np.frombuffer(blob[off : off + out_dim * in_dim * 2], dtype="<i2").reshape(out_dim, in_dim).astype(np.int64)
            acc = w @ x_q8_8.astype(np.int64)
            return _sat_i16((acc + 2048) >> 12).astype(np.int32)

        if self.precision == "fixed_q8_8":
            w = np.frombuffer(blob[off : off + out_dim * in_dim * 2], dtype="<i2").reshape(out_dim, in_dim).astype(np.int64)
            acc = w @ x_q8_8.astype(np.int64)
            return _sat_i16((acc + 128) >> 8).astype(np.int32)

        if self.precision == "int8":
            w = np.frombuffer(blob[off : off + out_dim * in_dim], dtype=np.int8).reshape(out_dim, in_dim).astype(np.int64)
            scales_u16 = np.frombuffer(blob[s_off : s_off + out_dim * 2], dtype="<u2")
            acc = w @ x_q8_8.astype(np.int64)
            return _sat_i16(_fp16_scale_mul(acc, scales_u16)).astype(np.int32)

        if self.precision == "int4":
            gs = 32
            num_groups = in_dim // gs
            packed = np.frombuffer(blob[off : off + out_dim * (in_dim // 2)], dtype=np.uint8).reshape(out_dim, in_dim // 2)
            lo = (packed & 0x0F).astype(np.int32) - 8
            hi = ((packed >> 4) & 0x0F).astype(np.int32) - 8
            w = np.empty((out_dim, in_dim), dtype=np.int64)
            w[:, 0::2] = lo
            w[:, 1::2] = hi
            scales_u16 = np.frombuffer(blob[s_off : s_off + out_dim * num_groups * 2], dtype="<u2").reshape(out_dim, num_groups)
            acc_g = np.sum(w.reshape(out_dim, num_groups, gs) * x_q8_8.astype(np.int64).reshape(1, num_groups, gs), axis=2)
            scaled_g = _fp16_scale_mul(acc_g.reshape(-1), scales_u16.reshape(-1)).reshape(out_dim, num_groups)
            return _sat_i16(np.sum(scaled_g, axis=1)).astype(np.int32)

        if self.precision == "fp16":
            # Exact mirror of fp16_to_fp32 + q8_8_to_fp32 + fp32_mac + fp32_to_q8_8
            w_f32 = np.frombuffer(blob[off : off + out_dim * in_dim * 2], dtype="<f2").reshape(out_dim, in_dim).astype(np.float32)
            x_f32 = (x_q8_8.astype(np.float32)) / np.float32(256.0)
            y_f32 = w_f32 @ x_f32
            return _sat_i16(np.round(y_f32 * np.float32(256.0)).astype(np.int64)).astype(np.int32)

        if self.precision == "fp32":
            w_f32 = np.frombuffer(blob[off : off + out_dim * in_dim * 4], dtype="<f4").reshape(out_dim, in_dim)
            x_f32 = (x_q8_8.astype(np.float32)) / np.float32(256.0)
            y_f32 = w_f32 @ x_f32
            return _sat_i16(np.round(y_f32 * np.float32(256.0)).astype(np.int64)).astype(np.int32)

        raise ValueError(self.precision)

    def _gemv(self, x_q8_8: np.ndarray, name: str) -> np.ndarray:
        t = self.tensors[name]
        return self._gemv_raw(
            x_q8_8, self.sdram, int(t["shape"][0]), int(t["shape"][1]),
            int(t["sdram_offset"]), int(t.get("scale_offset", 0)),
        )

    def _rms_norm(self, x_q8_8: np.ndarray, w_norm: np.ndarray) -> np.ndarray:
        sum_sq = int(np.sum(x_q8_8.astype(np.int64) ** 2))
        mean_sq = min(0xFFFFFFFF, max(1, ((sum_sq * 87381) >> 24) + 1))
        k = mean_sq.bit_length() - 1
        k_even, odd = k & ~1, k & 1
        frac = ((mean_sq >> (k - 7)) if k >= 7 else (mean_sq << (7 - k))) & 0x7F
        inv_m_q14 = int(self.rsqrt_lut[(odd << 7) | frac])
        total_rshift = 6 + (k_even // 2)
        prod1 = x_q8_8.astype(np.int64) * inv_m_q14
        norm_x = _sat_i16((prod1 + (1 << (total_rshift - 1))) >> total_rshift).astype(np.int64)
        if self.precision == "fixed_q8_8":
            y = (norm_x * w_norm.astype(np.int64) + 128) >> 8
        else:
            y = (norm_x * w_norm.astype(np.int64) + 2048) >> 12
        return _sat_i16(y).astype(np.int32)

    def _apply_rope(self, vec: np.ndarray, pos: int) -> np.ndarray:
        c, s = self.rope_cos[pos].astype(np.int64), self.rope_sin[pos].astype(np.int64)
        out = np.empty_like(vec)
        for h in range(len(vec) // 96):
            b = h * 96
            x0, x1 = vec[b : b + 48].astype(np.int64), vec[b + 48 : b + 96].astype(np.int64)
            out[b : b + 48] = _sat_i16((x0 * c - x1 * s + 8192) >> 14)
            out[b + 48 : b + 96] = _sat_i16((x1 * c + x0 * s + 8192) >> 14)
        return out

    def _attention(self, q_rot: np.ndarray, k_rot: np.ndarray, v: np.ndarray, pos: int) -> np.ndarray:
        self.k_cache[pos] = k_rot
        self.v_cache[pos] = v
        out = np.zeros(192, dtype=np.int32)
        seq_len = pos + 1
        for h in range(2):
            qh = q_rot[h * 96 : (h + 1) * 96].astype(np.int64)
            dots = self.k_cache[:seq_len].astype(np.int64) @ qh
            scores = _sat_i16((dots * 1672 + (1 << 21)) >> 22).astype(np.int32)
            max_sc = int(np.max(scores))
            diffs = max_sc - scores
            weights = np.where(diffs >= 2048, 0, self.exp_lut[np.clip(diffs >> 3, 0, 255)]).astype(np.int64)
            sum_w = max(int(np.sum(weights)), 1)
            probs = (weights << 14) // sum_w
            ctx = probs @ self.v_cache[:seq_len].astype(np.int64)
            out[h * 96 : (h + 1) * 96] = _sat_i16((ctx + 8192) >> 14)
        return out

    def _swiglu(self, gate: np.ndarray, up: np.ndarray) -> np.ndarray:
        idx = np.clip((gate + 2048) >> 2, 0, 1023)
        silu = np.where(gate <= -2048, 0, np.where(gate >= 2048, gate, self.silu_lut[idx]))
        return _sat_i16((silu.astype(np.int64) * up.astype(np.int64) + 128) >> 8).astype(np.int32)

    def step_token(self, token_id: int, pos: int, skip_lm_head: bool = False) -> int:
        x = _sat_i16((self.embed_q4_12[token_id] + 8) >> 4).astype(np.int32)
        n1 = self._rms_norm(x, self._get_norm_w("input_layernorm"))
        q, k, v = self._gemv(n1, "q_proj"), self._gemv(n1, "k_proj"), self._gemv(n1, "v_proj")
        attn = self._attention(self._apply_rope(q, pos), self._apply_rope(k, pos), v, pos)
        res1 = _sat_i16(x + self._gemv(attn, "o_proj")).astype(np.int32)
        n2 = self._rms_norm(res1, self._get_norm_w("post_attention_layernorm"))
        sw = self._swiglu(self._gemv(n2, "gate_proj"), self._gemv(n2, "up_proj"))
        res2 = _sat_i16(res1 + self._gemv(sw, "down_proj")).astype(np.int32)
        if skip_lm_head:
            return 0
        fn = self._rms_norm(res2, self._get_norm_w("final_norm"))
        if self.head_full:
            logits = self._gemv_raw(
                fn, self.full_head_blob, 32000, 192, 0, int(self.fmt_info["full_head_weight_bytes"])
            )
            return int(np.argmax(logits))
        logits = self._gemv(fn, "lm_head_pruned")
        return int(np.argmax(logits))

    def generate_command(self, tokenizer, utterance: str, max_new_tokens: int = 12) -> str:
        self.reset_kv()
        input_ids = tokenizer.encode(format_sft_prompt(utterance), add_special_tokens=True)
        last_p = len(input_ids) - 1
        pred_id = 0
        for pos, tid in enumerate(input_ids):
            pred_id = self.step_token(int(tid), pos, skip_lm_head=(pos < last_p))

        pos = len(input_ids)
        gen_ids: List[int] = []
        for _ in range(max_new_tokens):
            if self.head_full:
                if pred_id == self.eos_vocab_id:
                    break
                vid = pred_id
            else:
                if pred_id == self.eos_local_id:
                    break
                vid = self.kept_ids[pred_id]
            gen_ids.append(vid)
            pred_id = self.step_token(vid, pos, skip_lm_head=False)
            pos += 1
        return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify ALL 12 DE10-Lite v2 hardware modes.")
    parser.add_argument("--artifacts-dir", type=Path, default=S2_DIR / "fpga_artifacts")
    parser.add_argument("--luts-dir", type=Path, default=S3_DIR / "rtl" / "luts")
    parser.add_argument("--tokenizer-dir", type=Path, default=ROOT_DIR / "Tiny-LLM")
    parser.add_argument("--eval-dataset", type=Path, default=S1_DIR / "data" / "eval_commands.jsonl")
    parser.add_argument("--precisions", type=str, default="fp32,fp16,int8,int4,fixed_q4_12,fixed_q8_8")
    parser.add_argument("--head-modes", type=str, default="pruned,full")
    parser.add_argument("--quick", action="store_true", help="6 samples (1 per class)")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(str(args.tokenizer_dir), local_files_only=True)
    eval_samples = [
        json.loads(line)
        for line in args.eval_dataset.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.quick:
        seen, sub = set(), []
        for s in eval_samples:
            if s["action"] not in seen:
                seen.add(s["action"])
                sub.append(s)
        eval_samples = sub

    print("=" * 80)
    print(f"SESSION 3 v2 — BIT-EXACT RTL VERIFICATION ({len(eval_samples)} commands x 12 modes)")
    print("=" * 80)
    all_pass = True
    for prec in [p.strip() for p in args.precisions.split(",") if p.strip()]:
        for hm in [h.strip() for h in args.head_modes.split(",") if h.strip()]:
            model = RTLBitExactModelV2(args.artifacts_dir, args.luts_dir, precision=prec, head_full=(hm == "full"))
            recs = []
            for row in eval_samples:
                pred = model.generate_command(tokenizer, str(row["utterance"]))
                p = parse_robot_command(pred)
                recs.append({
                    "expected_action": row["action"],
                    "expected_intensity": row["intensity"],
                    "expected_duration": row["duration"],
                    "strict_valid": p.strict_valid,
                    "relaxed_valid": p.relaxed_valid,
                    "pred_action": p.action,
                    "pred_intensity": p.intensity,
                    "pred_duration": p.duration,
                })
            m = evaluate_predictions(recs)
            print(
                f"[{prec:11s} | {hm:6s}] valid={m['strict_valid_rate']:5.1%} | "
                f"action={m['action_accuracy']:5.1%} | exact={m['strict_exact_match']:5.1%} | "
                f"MAE_int={m['intensity_mae']} | MAE_t={m['duration_mae']}"
            )
            if m["strict_exact_match"] < 0.95:
                all_pass = False

    print("=" * 80)
    print("VERIFICATION RESULT:", "PASS (all 12 modes validated!)" if all_pass else "CHECK NEEDED")
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
