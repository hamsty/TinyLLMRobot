"""Generate exact Verilog $readmemh ROM initialization files (.mem) for DE10-Lite.

Generates:
  1. silu_lut.mem     : 1024 x 16-bit signed Q8.8, covering x in [-8.0, +8.0) step 1/64
  2. exp_lut.mem      : 256  x 16-bit unsigned Q0.16, covering d = x - max in [-8.0, 0.0] step 1/32
  3. rsqrt_lut.mem    : 256  x 16-bit unsigned Q2.14, covering normalized mantissa m in [1.0, 4.0)
                        (indexed by 1 bit of exponent parity + 7 MSBs of mantissa)
  4. rope_cos_lut.mem : 3072 x 16-bit signed Q2.14 (64 positions x 48 frequency pairs)
  5. rope_sin_lut.mem : 3072 x 16-bit signed Q2.14 (64 positions x 48 frequency pairs)

Total ROM footprint: ~16 KB (fits in < 8% of DE10-Lite's 204 KB M9K BRAM).
"""

from __future__ import annotations

import math
from pathlib import Path

MAX_SEQ = 128
HEAD_DIM = 96
HALF_DIM = HEAD_DIM // 2  # 48
ROPE_THETA = 10000.0


def _write_hex16(values: list[int], path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for v in values:
            f.write(f"{v & 0xFFFF:04X}\n")


def gen_silu_lut() -> list[int]:
    """1024 entries covering Q8.8 inputs in [-2048, +2044] ([-8.0, +7.984375]), step 4 LSBs (1/64).

    Index mapping in hardware:
      if x <= -2048 -> return 0
      if x >= +2048 -> return x
      else idx = (x + 2048) >> 2   (range 0..1023)
    """
    lut = []
    for idx in range(1024):
        # Bin center: q8_8 = idx * 4 - 2048 + 2 -> float = (idx * 4 - 2046) / 256.0
        x = (idx * 4 - 2046) / 256.0
        y = x / (1.0 + math.exp(-x))
        q = int(round(y * 256.0))
        q = max(-32768, min(32767, q))
        lut.append(q)
    return lut


def gen_exp_lut() -> list[int]:
    """256 entries for exp(d) where d = x - max_x in [-8.0, 0.0], Q0.16 unsigned.

    Hardware index mapping (for diff_q8_8 = max_q8_8 - x_q8_8 >= 0):
      if diff_q8_8 >= 2048 (>= 8.0) -> return 0
      else idx = diff_q8_8 >> 3     (range 0..255, step 8/256 = 1/32 = 0.03125)
    """
    lut = []
    for idx in range(256):
        d = -(idx * 8) / 256.0
        y = math.exp(d)
        q = int(round(y * 65535.0))
        q = max(0, min(65535, q))
        lut.append(q)
    return lut


def gen_rsqrt_lut() -> list[int]:
    """256 entries for 1/sqrt(m) in Q2.14 unsigned, where m is normalized into [1.0, 4.0).

    Given a positive 32-bit unsigned integer V representing mean_sq in Q16.16 (value = V / 2^16):
      Find MSB position k = floor(log2(V)) in [0..31].
      Let k_even = k & ~1 (even integer, so 2^k_even has exact integer sqrt = 2^(k_even/2)).
      Then V = m * 2^k_even with m in [1.0, 4.0):
        - bit 7 of idx = (k & 1)   (0 => m in [1,2), 1 => m in [2,4))
        - bits 6..0 of idx = top 7 fractional bits below MSB of V
      Then 1/sqrt(V / 2^16) = 2^(8 - k_even/2) * (1 / sqrt(m)).
      LUT stores round((1 / sqrt(m)) * 2^14) in [8192, 16384].
    """
    lut = []
    for idx in range(256):
        odd = (idx >> 7) & 1
        frac = idx & 0x7F
        # Midpoint of mantissa bin
        mant = 1.0 + (frac + 0.5) / 128.0
        m = mant * (2.0 if odd else 1.0)
        val = 1.0 / math.sqrt(m)
        q = int(round(val * 16384.0))
        q = max(0, min(65535, q))
        lut.append(q)
    return lut


def gen_rope_luts() -> tuple[list[int], list[int]]:
    """64 positions x 48 frequency pairs of cos/sin in signed Q2.14 (scale = 16384)."""
    cos_lut = []
    sin_lut = []
    inv_freq = [1.0 / (ROPE_THETA ** ((2.0 * j) / HEAD_DIM)) for j in range(HALF_DIM)]
    for pos in range(MAX_SEQ):
        for j in range(HALF_DIM):
            angle = pos * inv_freq[j]
            c = max(-32768, min(32767, int(round(math.cos(angle) * 16384.0))))
            s = max(-32768, min(32767, int(round(math.sin(angle) * 16384.0))))
            cos_lut.append(c)
            sin_lut.append(s)
    # Pad to 8192 entries (next power-of-2 M9K ROM depth for 128 x 48 = 6144 words)
    while len(cos_lut) < 8192:
        cos_lut.append(0)
        sin_lut.append(0)
    return cos_lut, sin_lut


def main() -> int:
    out_dir = Path(__file__).resolve().parent.parent / "rtl" / "luts"
    out_dir.mkdir(parents=True, exist_ok=True)

    silu = gen_silu_lut()
    exp = gen_exp_lut()
    rsqrt = gen_rsqrt_lut()
    rope_cos, rope_sin = gen_rope_luts()

    _write_hex16(silu, out_dir / "silu_lut.mem")
    _write_hex16(exp, out_dir / "exp_lut.mem")
    _write_hex16(rsqrt, out_dir / "rsqrt_lut.mem")
    _write_hex16(rope_cos, out_dir / "rope_cos_lut.mem")
    _write_hex16(rope_sin, out_dir / "rope_sin_lut.mem")

    total_bytes = (len(silu) + len(exp) + len(rsqrt) + len(rope_cos) + len(rope_sin)) * 2
    print(f"Generated 5 hardware LUT files in {out_dir}")
    print(f"  silu_lut.mem     : {len(silu):4d} words ({len(silu)*2} B)")
    print(f"  exp_lut.mem      : {len(exp):4d} words ({len(exp)*2} B)")
    print(f"  rsqrt_lut.mem    : {len(rsqrt):4d} words ({len(rsqrt)*2} B)")
    print(f"  rope_cos_lut.mem : {len(rope_cos):4d} words ({len(rope_cos)*2} B)")
    print(f"  rope_sin_lut.mem : {len(rope_sin):4d} words ({len(rope_sin)*2} B)")
    print(f"  Total LUT ROM    : {total_bytes / 1024.0:.2f} KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
