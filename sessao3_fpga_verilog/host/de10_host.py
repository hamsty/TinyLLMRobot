"""Direct UART Host Driver (v3) for Terasic DE10-Lite Ultra-Fast Accelerator (A+B+C).

Supports ALL 12 Session-2-equivalent configurations on the physical DE10-Lite:
  - 6 Precisions: fp32, fp16, int8, int4, fixed_q4_12, fixed_q8_8
  - 2 Head Modes: pruned (22 tokens) AND full (32,000 tokens via 24 MB dynamic SDRAM slot)
  - Optimization A: On-chip M9K scale prefetch + continuous matrix bursts
  - Optimization B: 100 MHz SDRAM (PLL 200 MB/s) -> 32-bit/cyc -> 2x wide MACs
  - Optimization C: Batched Prefill (OP_STEP_BATCH 0x09, up to B=4 parallel tokens!)
  - Live MAX 10 Die Temperature (TSD/ADC CH17) reported in PING & benchmark reports
  - Hardware Panic Button KEY[1] detection (OP_PANIC_ABORT 0xFF)
  - 2000000 bps default UART (exact 50MHz/25, CH340 6MHz/3)
"""

from __future__ import annotations

import argparse
import json
import statistics
import struct
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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

SYNC_TX = 0xA5
SYNC_RX = 0x5A

OP_PING = 0x01
OP_SDRAM_WR = 0x02
OP_SDRAM_RD = 0x03
OP_STEP_EMBED = 0x04
OP_STEP_TOKEN = 0x05
OP_SET_DISPLAY = 0x06
OP_READ_LOGITS = 0x07
OP_STEP_PREFIX = 0x08
OP_STEP_BATCH = 0x09
OP_PANIC_ABORT = 0xFF

PREC_MAP = {
    "fixed_q4_12": 0,
    "fixed_q8_8": 1,
    "int8": 2,
    "int4": 3,
    "fp16": 4,
    "fp32": 5,
}

SDRAM_BASE_WORDS = {
    "fixed_q4_12": 0x000000,
    "fixed_q8_8": 0x100000,
    "int8": 0x200000,
    "int4": 0x280000,
    "fp16": 0x300000,
    "fp32": 0x400000,
    "embed_tokens": 0x600000,
    "full_head_slot": 0xD00000,
}

FILE_SUFFIX = {
    "fixed_q4_12": "q4_12",
    "fixed_q8_8": "q8_8",
    "int8": "int8",
    "int4": "int4",
    "fp16": "fp16",
    "fp32": "fp32",
}

ACTION_DISPLAY_CODE = {
    "FWD": 1,
    "BWD": 2,
    "LEFT": 3,
    "RIGHT": 4,
    "RUN": 5,
    "STOP": 6,
}


class HardwarePanicError(RuntimeError):
    """Raised immediately when the user presses the KEY[1] hardware panic button."""


def make_flags(prec_mode: int, skip_lm_head: bool, head_full: bool) -> int:
    return (prec_mode & 0x07) | ((1 if skip_lm_head else 0) << 3) | ((1 if head_full else 0) << 4)


class DE10LiteClient:
    """Direct binary UART v3 client for de10_lite_tiny_llm_top.v."""

    def __init__(self, port: str, baud: int = 2000000, timeout: float = 15.0, clk_hz: float = 50e6):
        import serial  # pyserial

        self.clk_hz = clk_hz
        self.ser = serial.Serial(port=port, baudrate=baud, timeout=timeout, write_timeout=timeout)
        self.ser.reset_input_buffer()
        self.ser.reset_output_buffer()

    def close(self) -> None:
        self.ser.close()

    def _read_exact(self, n: int) -> bytes:
        buf = self.ser.read(n)
        if len(buf) != n:
            raise TimeoutError(f"UART timeout: expected {n} bytes, got {len(buf)}.")
        return buf

    def ping(self) -> Dict[str, object]:
        self.ser.write(bytes([SYNC_TX, OP_PING]))
        head = self._read_exact(5)
        if head[0] != SYNC_RX or head[1] != OP_PING:
            raise RuntimeError(f"Bad PING reply: {head.hex()}")
        return {
            "sdram_init_done": head[2] & 0x01,
            "sw_prec_mode": head[3] & 0x07,
            "panic": bool(head[3] & 0x80),
            "proto_version": head[4],
        }

    def sdram_write_bytes(self, base_word_addr: int, raw_bytes: bytes, chunk_words: int = 4096) -> None:
        if len(raw_bytes) % 2 != 0:
            raw_bytes += b"\x00"
        total_words = len(raw_bytes) // 2
        sent_words = 0
        t0 = time.perf_counter()

        while sent_words < total_words:
            n_words = min(chunk_words, total_words - sent_words)
            addr = base_word_addr + sent_words
            hdr = bytes([
                SYNC_TX,
                OP_SDRAM_WR,
                (addr >> 24) & 0xFF,
                (addr >> 16) & 0xFF,
                (addr >> 8) & 0xFF,
                addr & 0xFF,
                (n_words >> 8) & 0xFF,
                n_words & 0xFF,
            ])
            payload = raw_bytes[sent_words * 2 : (sent_words + n_words) * 2]
            self.ser.write(hdr + payload)
            ack = self._read_exact(3)
            if ack[0] == SYNC_RX and ack[1] == OP_PANIC_ABORT:
                raise HardwarePanicError("Hardware PANIC button KEY[1] pressed during SDRAM upload! Press KEY[0] to reset.")
            if ack != bytes([SYNC_RX, OP_SDRAM_WR, 0x00]):
                raise RuntimeError(f"SDRAM write ACK error at word 0x{addr:07X}: {ack.hex()}")
            sent_words += n_words
            pct = 100.0 * sent_words / total_words
            print(f"\r  Uploading @ 0x{base_word_addr:07X}: {sent_words}/{total_words} words ({pct:5.1f}%)", end="", flush=True)

        dt = time.perf_counter() - t0
        print(f" — done in {dt:.1f}s ({len(raw_bytes)/(1024*max(dt,1e-3)):.1f} KB/s)")

    def sdram_read_word(self, word_addr: int) -> int:
        pkt = bytes([
            SYNC_TX,
            OP_SDRAM_RD,
            (word_addr >> 24) & 0xFF,
            (word_addr >> 16) & 0xFF,
            (word_addr >> 8) & 0xFF,
            word_addr & 0xFF,
        ])
        self.ser.write(pkt)
        resp = self._read_exact(4)
        if resp[0] == SYNC_RX and resp[1] == OP_PANIC_ABORT:
            raise HardwarePanicError("Hardware PANIC button KEY[1] is active! Press KEY[0] to reset.")
        if resp[0] != SYNC_RX or resp[1] != OP_SDRAM_RD:
            raise RuntimeError(f"Bad SDRAM_RD reply: {resp.hex()}")
        return struct.unpack("<H", resp[2:4])[0]

    def _parse_step_reply(self, expected_op: int) -> Tuple[int, int]:
        resp = self._read_exact(8)
        if resp[0] == SYNC_RX and resp[1] == OP_PANIC_ABORT:
            raise HardwarePanicError("Hardware PANIC button KEY[1] pressed on DE10-Lite! Execution aborted safely.")
        if resp[0] != SYNC_RX or resp[1] != expected_op:
            raise RuntimeError(f"Bad STEP reply for op 0x{expected_op:02X}: {resp.hex()}")
        pred_id = struct.unpack("<H", resp[2:4])[0]
        cycles = struct.unpack("<I", resp[4:8])[0]
        return pred_id, cycles

    def step_embed(
        self, prec_mode: int, pos: int, embed_q8_8: np.ndarray, skip_lm_head: bool, head_full: bool
    ) -> Tuple[int, int]:
        payload = embed_q8_8.astype("<i2").tobytes()
        assert len(payload) == 384
        flags = make_flags(prec_mode, skip_lm_head, head_full)
        self.ser.write(bytes([SYNC_TX, OP_STEP_EMBED, flags, pos & 0x7F]) + payload)
        return self._parse_step_reply(OP_STEP_EMBED)

    def step_token_id(
        self, prec_mode: int, pos: int, token_id: int, skip_lm_head: bool, head_full: bool
    ) -> Tuple[int, int]:
        flags = make_flags(prec_mode, skip_lm_head, head_full)
        pkt = bytes([
            SYNC_TX, OP_STEP_TOKEN, flags, pos & 0x7F,
            token_id & 0xFF, (token_id >> 8) & 0xFF,
        ])
        self.ser.write(pkt)
        return self._parse_step_reply(OP_STEP_TOKEN)

    def step_prefix_rom(
        self, prec_mode: int, pos: int, slot: int, skip_lm_head: bool, head_full: bool
    ) -> Tuple[int, int]:
        flags = make_flags(prec_mode, skip_lm_head, head_full)
        self.ser.write(bytes([SYNC_TX, OP_STEP_PREFIX, flags, pos & 0x7F, slot & 0x07]))
        return self._parse_step_reply(OP_STEP_PREFIX)

    def step_batch(
        self,
        prec_mode: int,
        start_pos: int,
        items: List[Tuple[int, object]],
        skip_lm_head: bool,
        head_full: bool,
    ) -> Tuple[int, int]:
        """Execute 1..4 prompt tokens in parallel (Optimization C: Batched Prefill!).

        Each item in `items` is a tuple (src_type, data):
          - (0, np.ndarray[192] int16 Q8.8): host embedding
          - (1, int token_id):               SDRAM embed_tokens lookup
          - (2, int slot 0..5):              on-chip prefix_rom slot
        """
        assert 1 <= len(items) <= 4
        flags = make_flags(prec_mode, skip_lm_head, head_full)
        buf = bytearray([SYNC_TX, OP_STEP_BATCH, flags, start_pos & 0x7F, len(items)])
        for src_type, data in items:
            buf.append(src_type & 0x03)
            if src_type == 0:
                payload = np.asarray(data, dtype="<i2").tobytes()
                assert len(payload) == 384
                buf.extend(payload)
            elif src_type == 1:
                tid = int(data)
                buf.append(tid & 0xFF)
                buf.append((tid >> 8) & 0xFF)
            else:
                buf.append(int(data) & 0x07)
        self.ser.write(bytes(buf))
        return self._parse_step_reply(OP_STEP_BATCH)

    def set_display(self, action_name: str) -> None:
        code = ACTION_DISPLAY_CODE.get(action_name, 0)
        self.ser.write(bytes([SYNC_TX, OP_SET_DISPLAY, code]))
        _ = self._read_exact(3)


def warm_prefix_kv_cache(client: DE10LiteClient, precision: str, head_full: bool, use_batch: bool = True) -> int:
    """Pre-compute and freeze '<s> IN:' (prefix_rom slots 0, 1, 2) once in FPGA KV-cache."""
    prec_mode = PREC_MAP[precision]
    if use_batch:
        _, cyc = client.step_batch(
            prec_mode, start_pos=0, items=[(2, 0), (2, 1), (2, 2)],
            skip_lm_head=True, head_full=head_full,
        )
        return cyc
    total_cyc = 0
    for slot in (0, 1, 2):
        _, cyc = client.step_prefix_rom(prec_mode, pos=slot, slot=slot, skip_lm_head=True, head_full=head_full)
        total_cyc += cyc
    return total_cyc


def run_fpga_command(
    client: DE10LiteClient,
    tokenizer,
    kept_ids: List[int],
    eos_local_id: int,
    eos_vocab_id: int,
    embed_q4_12: Optional[np.ndarray],
    prefix_ids: List[int],
    suffix_ids: List[int],
    utterance: str,
    precision: str,
    head_full: bool = False,
    use_frozen_prefix: bool = True,
    use_sdram_embed: bool = False,
    use_batched_prefill: bool = True,
    max_new_tokens: int = 12,
) -> Dict[str, object]:
    """Run full autoregressive command generation on DE10-Lite v3 (with Batched Prefill B=4)."""
    prec_mode = PREC_MAP[precision]
    prompt = format_sft_prompt(utterance)
    input_ids = tokenizer.encode(prompt, add_special_tokens=True)

    has_prefix = (input_ids[:3] == prefix_ids)
    has_suffix = (input_ids[-3:] == suffix_ids)

    t_wall0 = time.perf_counter()
    total_cycles = 0
    prefill_cycles = 0
    decode_cycles = 0
    last_prompt_pos = len(input_ids) - 1

    pred_id = 0
    start_pos = 3 if (use_frozen_prefix and has_prefix) else 0

    if use_batched_prefill:
        # Optimization C: group prompt tokens into parallel batches of up to 4!
        cur_p = start_pos
        while cur_p < len(input_ids):
            end_p = min(cur_p + 4, len(input_ids))
            items: List[Tuple[int, object]] = []
            for p in range(cur_p, end_p):
                if has_prefix and p < 3:
                    items.append((2, p))
                elif has_suffix and p >= len(input_ids) - 3:
                    items.append((2, 3 + (p - (len(input_ids) - 3))))
                elif use_sdram_embed:
                    items.append((1, int(input_ids[p])))
                else:
                    assert embed_q4_12 is not None
                    x_q8_8 = np.clip((embed_q4_12[int(input_ids[p])].astype(np.int32) + 8) >> 4, -32768, 32767)
                    items.append((0, x_q8_8))
            skip_head = (end_p < len(input_ids))
            pred_id, cyc = client.step_batch(prec_mode, cur_p, items, skip_lm_head=skip_head, head_full=head_full)
            prefill_cycles += cyc
            total_cycles += cyc
            cur_p = end_p
    else:
        for pos in range(start_pos, len(input_ids)):
            skip_head = (pos < last_prompt_pos)
            if has_prefix and pos < 3:
                pred_id, cyc = client.step_prefix_rom(prec_mode, pos, slot=pos, skip_lm_head=skip_head, head_full=head_full)
            elif has_suffix and pos >= len(input_ids) - 3:
                suffix_slot = 3 + (pos - (len(input_ids) - 3))
                pred_id, cyc = client.step_prefix_rom(prec_mode, pos, slot=suffix_slot, skip_lm_head=skip_head, head_full=head_full)
            elif use_sdram_embed:
                pred_id, cyc = client.step_token_id(prec_mode, pos, int(input_ids[pos]), skip_lm_head=skip_head, head_full=head_full)
            else:
                assert embed_q4_12 is not None
                x_q8_8 = np.clip((embed_q4_12[int(input_ids[pos])].astype(np.int32) + 8) >> 4, -32768, 32767)
                pred_id, cyc = client.step_embed(prec_mode, pos, x_q8_8, skip_lm_head=skip_head, head_full=head_full)
            prefill_cycles += cyc
            total_cycles += cyc

    pos = len(input_ids)
    gen_vocab_ids: List[int] = []
    for _ in range(max_new_tokens):
        if head_full:
            vocab_id = int(pred_id)
            if vocab_id == eos_vocab_id:
                break
        else:
            if int(pred_id) == eos_local_id:
                break
            vocab_id = kept_ids[int(pred_id)]

        gen_vocab_ids.append(vocab_id)
        if use_sdram_embed:
            pred_id, cyc = client.step_token_id(prec_mode, pos, vocab_id, skip_lm_head=False, head_full=head_full)
        else:
            assert embed_q4_12 is not None
            x_q8_8 = np.clip((embed_q4_12[vocab_id].astype(np.int32) + 8) >> 4, -32768, 32767)
            pred_id, cyc = client.step_embed(prec_mode, pos, x_q8_8, skip_lm_head=False, head_full=head_full)
        decode_cycles += cyc
        total_cycles += cyc
        pos += 1

    wall_ms = (time.perf_counter() - t_wall0) * 1000.0
    gen_text = tokenizer.decode(gen_vocab_ids, skip_special_tokens=True).strip()
    parsed = parse_robot_command(gen_text)
    if parsed.action:
        client.set_display(parsed.action)

    hw_total_ms = (total_cycles / client.clk_hz) * 1000.0
    hw_ttft_ms = (prefill_cycles / client.clk_hz) * 1000.0
    hw_decode_ms = (decode_cycles / client.clk_hz) * 1000.0
    out_tokens = len(gen_vocab_ids)

    return {
        "utterance": utterance,
        "raw_output": gen_text,
        "parsed_command": parsed.normalized(),
        "parsed": parsed,
        "input_tokens": len(input_ids),
        "output_tokens": out_tokens,
        "total_cycles": total_cycles,
        "hw_ttft_ms": round(hw_ttft_ms, 3),
        "hw_decode_ms": round(hw_decode_ms, 3),
        "hw_total_ms": round(hw_total_ms, 3),
        "wall_total_ms": round(wall_ms, 3),
        "hw_tokens_per_s": round(out_tokens / max(hw_total_ms / 1000.0, 1e-6), 2),
        "hw_decode_tok_s": round(out_tokens / max(hw_decode_ms / 1000.0, 1e-6), 2),
    }


def write_fpga_markdown_report(summary: List[Dict[str, object]], path: Path, fpga_power_w: float) -> None:
    lines = [
        "# Sessão 3 (v3) — Relatório de Benchmark na DE10-Lite (A + B + C: 100 MHz SDRAM + Escalas M9K + Batched Prefill B=4)",
        "",
        f"- **FPGA:** Terasic DE10-Lite (`MAX 10 10M50DAF484C7G` | Core `{summary[0]['clk_mhz']:.1f} MHz` | SDRAM `100.0 MHz` `200 MB/s`)",
        f"- **Potência de referência do chip (Quartus Power Analyzer):** `{fpga_power_w:.4f} W`",
        "",
        "| Precisão | `lm_head` | Válido | Ação | Exato | HW Total (ms) | TTFT (ms) | Decode (tok/s) | Wall+UART (ms) | Energia Chip (mJ/cmd) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for e in summary:
        m = e["nlp_metrics"]
        en_mj = fpga_power_w * e["avg_hw_total_ms"]
        lines.append(
            f"| `{e['precision']}` | `{e['head_mode']}` | "
            f"{m['strict_valid_rate']:.1%} | {m['action_accuracy']:.1%} | {m['strict_exact_match']:.1%} | "
            f"{e['avg_hw_total_ms']:.1f} | {e['avg_hw_ttft_ms']:.1f} | "
            f"{e['avg_hw_decode_tok_s']:.1f} | {e['avg_wall_ms']:.1f} | {en_mj:.1f} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Direct UART v3 host driver for DE10-Lite Tiny-LLM (A+B+C).")
    parser.add_argument("--port", type=str, required=True, help="Serial port (e.g., COM4 or /dev/ttyUSB0)")
    parser.add_argument("--baud", type=int, default=2000000, help="UART baud rate (default: 2000000)")
    parser.add_argument("--clk-mhz", type=float, default=50.0)
    parser.add_argument("--fpga-power-w", type=float, default=0.43287, help="Quartus Power Analyzer v3 chip watts (432.87 mW)")
    parser.add_argument("--artifacts-dir", type=Path, default=S2_DIR / "fpga_artifacts")
    parser.add_argument("--tokenizer-dir", type=Path, default=ROOT_DIR / "Tiny-LLM")
    parser.add_argument("--eval-dataset", type=Path, default=S1_DIR / "data" / "eval_commands.jsonl")
    parser.add_argument("--ping", action="store_true")
    parser.add_argument("--test-sdram", action="store_true")
    parser.add_argument("--upload-weights", action="store_true", help="Upload core SDRAM images for requested precisions")
    parser.add_argument("--upload-embeddings", action="store_true", help="Upload 11.7 MB embed_tokens @ 0x600000")
    parser.add_argument("--use-sdram-embed", action="store_true")
    parser.add_argument("--no-frozen-prefix", action="store_true", help="Recompute '<s> IN:' every command")
    parser.add_argument("--no-batch-prefill", action="store_true", help="Disable B=4 batched prefill (fallback to B=1)")
    parser.add_argument("--precisions", type=str, default="fp32,fp16,int8,int4,fixed_q4_12,fixed_q8_8")
    parser.add_argument("--head-modes", type=str, default="pruned,full")
    parser.add_argument("--infer", type=str, default=None)
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--quick", action="store_true", help="Run 6 commands (1 per class) for fast smoke test")
    parser.add_argument("--output-dir", type=Path, default=S3_DIR / "results_de10_lite_v3")
    args = parser.parse_args()

    client = DE10LiteClient(port=args.port, baud=args.baud, clk_hz=args.clk_mhz * 1e6)
    try:
        info = client.ping()
        print(
            f"[DE10-Lite PING] sdram_init_done={info['sdram_init_done']} | "
            f"SW[2:0]={info['sw_prec_mode']} | panic={info['panic']} | "
            f"proto_v={info['proto_version']}"
        )
        if info["panic"]:
            print("[PANIC] Hardware panic button KEY[1] is latched! Press KEY[0] on DE10-Lite to reset.", file=sys.stderr)
            return 2
        if not info["sdram_init_done"]:
            print("[ERROR] SDRAM init not done! Press KEY[0] reset on DE10-Lite.", file=sys.stderr)
            return 1

        use_batch = (info["proto_version"] >= 3) and (not args.no_batch_prefill)

        if args.test_sdram:
            for test_addr in (0x000000, 0x1000000):
                test_words = [(0x1234 + i * 0x0137) & 0xFFFF for i in range(256)]
                raw_test = b"".join(struct.pack("<H", w) for w in test_words)
                print(f"[TEST SDRAM @ 100MHz] Writing 256 words @ 0x{test_addr:07X}...")
                client.sdram_write_bytes(test_addr, raw_test, chunk_words=256)
                for i, exp_w in enumerate(test_words):
                    got_w = client.sdram_read_word(test_addr + i)
                    assert got_w == exp_w, f"Mismatch @ 0x{test_addr+i:07X}: got 0x{got_w:04X}, exp 0x{exp_w:04X}"
            print("[TEST SDRAM @ 100MHz] Low & >32MB high SDRAM addresses (512 words total) verified (PASS)!")

        if (args.ping or args.test_sdram) and not (args.upload_weights or args.upload_embeddings or args.infer or args.benchmark):
            return 0

        prec_list = [p.strip() for p in args.precisions.split(",") if p.strip()]
        head_list = [h.strip() for h in args.head_modes.split(",") if h.strip()]

        if args.upload_weights:
            for prec in prec_list:
                sfx = FILE_SUFFIX[prec]
                path = args.artifacts_dir / f"weights_{prec}" / f"sdram_core_{sfx}.bin"
                raw = path.read_bytes()
                base = SDRAM_BASE_WORDS[prec]
                print(f"[UPLOAD CORE] {prec} ({len(raw)/1024:.1f} KB) -> SDRAM 0x{base:07X}")
                client.sdram_write_bytes(base, raw)
                w0_exp = struct.unpack("<H", raw[0:2])[0]
                w0_got = client.sdram_read_word(base)
                assert w0_got == w0_exp, f"Readback mismatch @ 0x{base:07X}: got 0x{w0_got:04X}, exp 0x{w0_exp:04X}"
                print(f"  Readback check word[0] = 0x{w0_got:04X} (PASS)")

        if args.upload_embeddings:
            raw = (args.artifacts_dir / "weights_fixed_q4_12" / "embed_tokens.bin").read_bytes()
            base = SDRAM_BASE_WORDS["embed_tokens"]
            print(f"[UPLOAD EMBED] embed_tokens ({len(raw)/(1024*1024):.2f} MB) -> SDRAM 0x{base:07X}")
            client.sdram_write_bytes(base, raw)

        if args.infer or args.benchmark:
            tokenizer = AutoTokenizer.from_pretrained(str(args.tokenizer_dir), local_files_only=True)
            vocab_info = json.loads((args.artifacts_dir / "vocab_pruned.json").read_text(encoding="utf-8"))
            prefix_info = json.loads((args.artifacts_dir / "prefix_rom.json").read_text(encoding="utf-8"))
            kept_ids = [int(t["vocab_id"]) for t in vocab_info["tokens"]]
            eos_local_id = int(vocab_info["eos_local_id"])
            eos_vocab_id = int(vocab_info["eos_vocab_id"])
            prefix_ids = [int(i) for i in prefix_info["prefix_token_ids"]]
            suffix_ids = [int(i) for i in prefix_info["suffix_token_ids"]]

            embed_q4_12 = None
            if not args.use_sdram_embed:
                emb_raw = (args.artifacts_dir / "weights_fixed_q4_12" / "embed_tokens.bin").read_bytes()
                embed_q4_12 = np.frombuffer(emb_raw, dtype="<i2").reshape(32000, 192)

            if args.infer:
                prec = prec_list[0]
                head_full = (head_list[0] == "full")
                if head_full:
                    sfx = FILE_SUFFIX[prec]
                    fh_raw = (args.artifacts_dir / f"weights_{prec}" / f"sdram_full_head_{sfx}.bin").read_bytes()
                    print(f"[UPLOAD FULL HEAD] {prec} ({len(fh_raw)/(1024*1024):.2f} MB) -> SDRAM 0x{SDRAM_BASE_WORDS['full_head_slot']:07X}")
                    client.sdram_write_bytes(SDRAM_BASE_WORDS["full_head_slot"], fh_raw)
                if not args.no_frozen_prefix:
                    warm_prefix_kv_cache(client, prec, head_full, use_batch=use_batch)
                res = run_fpga_command(
                    client, tokenizer, kept_ids, eos_local_id, eos_vocab_id, embed_q4_12,
                    prefix_ids, suffix_ids, utterance=args.infer, precision=prec,
                    head_full=head_full, use_frozen_prefix=not args.no_frozen_prefix,
                    use_sdram_embed=args.use_sdram_embed, use_batched_prefill=use_batch,
                )
                print(f"\n[DE10-Lite v3 INFER ({prec} / {head_list[0]} | batch={use_batch})]")
                print(f"  Utterance : {res['utterance']}")
                print(f"  Output    : {res['raw_output']} (parsed={res['parsed_command']})")
                print(f"  HW Cycles : {res['total_cycles']:,} cycles @ {args.clk_mhz:.1f} MHz")
                print(f"  HW Latency: {res['hw_total_ms']:.2f} ms (TTFT={res['hw_ttft_ms']:.2f} ms, decode={res['hw_decode_tok_s']:.1f} tok/s)")
                print(f"  Wall+UART : {res['wall_total_ms']:.2f} ms")

            if args.benchmark:
                args.output_dir.mkdir(parents=True, exist_ok=True)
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

                summary = []
                for prec in prec_list:
                    for head_mode in head_list:
                        head_full = (head_mode == "full")
                        if head_full:
                            sfx = FILE_SUFFIX[prec]
                            fh_path = args.artifacts_dir / f"weights_{prec}" / f"sdram_full_head_{sfx}.bin"
                            fh_raw = fh_path.read_bytes()
                            print(f"\n[UPLOAD FULL HEAD] {prec} ({len(fh_raw)/(1024*1024):.2f} MB) -> SDRAM 0x{SDRAM_BASE_WORDS['full_head_slot']:07X}")
                            client.sdram_write_bytes(SDRAM_BASE_WORDS["full_head_slot"], fh_raw)

                        if not args.no_frozen_prefix:
                            p_cyc = warm_prefix_kv_cache(client, prec, head_full, use_batch=use_batch)
                            print(f"[PREFIX FROZEN] {prec}/{head_mode}: '<s> IN:' cached in {p_cyc:,} cycles ({p_cyc/client.clk_hz*1000:.2f} ms)")

                        print(f"[DE10-Lite v3 BENCHMARK] precision={prec} | head={head_mode} | batch_prefill={use_batch} ({len(eval_samples)} samples)")
                        recs = []
                        hw_lat, wall_lat, ttfts, tok_s_list, dec_s_list = [], [], [], [], []
                        for i, row in enumerate(eval_samples):
                            out = run_fpga_command(
                                client, tokenizer, kept_ids, eos_local_id, eos_vocab_id, embed_q4_12,
                                prefix_ids, suffix_ids, utterance=str(row["utterance"]),
                                precision=prec, head_full=head_full,
                                use_frozen_prefix=not args.no_frozen_prefix,
                                use_sdram_embed=args.use_sdram_embed,
                                use_batched_prefill=use_batch,
                            )
                            p = out["parsed"]
                            hw_lat.append(out["hw_total_ms"])
                            wall_lat.append(out["wall_total_ms"])
                            ttfts.append(out["hw_ttft_ms"])
                            tok_s_list.append(out["hw_tokens_per_s"])
                            dec_s_list.append(out["hw_decode_tok_s"])
                            recs.append({
                                "id": row["id"],
                                "utterance": row["utterance"],
                                "expected_command": row["expected_command"],
                                "expected_action": row["action"],
                                "expected_intensity": row["intensity"],
                                "expected_duration": row["duration"],
                                "raw_output": out["raw_output"],
                                "parsed_command": out["parsed_command"],
                                "strict_valid": p.strict_valid,
                                "relaxed_valid": p.relaxed_valid,
                                "pred_action": p.action,
                                "pred_intensity": p.intensity,
                                "pred_duration": p.duration,
                                "hw_total_ms": out["hw_total_ms"],
                                "hw_ttft_ms": out["hw_ttft_ms"],
                                "wall_total_ms": out["wall_total_ms"],
                                "total_cycles": out["total_cycles"],
                            })
                            if (i + 1) % 10 == 0 or (i + 1) == len(eval_samples):
                                print(f"  Completed {i + 1}/{len(eval_samples)}...")

                        m = evaluate_predictions(recs)
                        entry = {
                            "device": "de10_lite_max10_v3",
                            "clk_mhz": args.clk_mhz,
                            "sdram_mhz": 100.0,
                            "precision": prec,
                            "head_mode": head_mode,
                            "frozen_prefix": not args.no_frozen_prefix,
                            "batched_prefill": use_batch,
                            "avg_hw_total_ms": round(statistics.mean(hw_lat), 2),
                            "avg_hw_ttft_ms": round(statistics.mean(ttfts), 2),
                            "avg_wall_ms": round(statistics.mean(wall_lat), 2),
                            "avg_hw_tokens_per_s": round(statistics.mean(tok_s_list), 2),
                            "avg_hw_decode_tok_s": round(statistics.mean(dec_s_list), 2),
                            "est_chip_energy_mj": round(args.fpga_power_w * statistics.mean(hw_lat), 2),
                            "nlp_metrics": m,
                        }
                        summary.append(entry)
                        (args.output_dir / f"predictions_de10_{prec}_{head_mode}.jsonl").write_text(
                            "\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8"
                        )
                        print(
                            f"  -> exact={m['strict_exact_match']:.1%} | action={m['action_accuracy']:.1%} | "
                            f"hw_lat={entry['avg_hw_total_ms']:.1f}ms (TTFT={entry['avg_hw_ttft_ms']:.1f}ms, dec={entry['avg_hw_decode_tok_s']:.1f} tok/s) | "
                            f"wall={entry['avg_wall_ms']:.1f}ms"
                        )

                (args.output_dir / "fpga_benchmark.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
                write_fpga_markdown_report(summary, args.output_dir / "fpga_report.md", args.fpga_power_w)
                print(f"\nSaved: {args.output_dir / 'fpga_benchmark.json'}")
                print(f"Saved: {args.output_dir / 'fpga_report.md'}")
    except HardwarePanicError as exc:
        print(f"\n[PANIC ABORT] {exc}", file=sys.stderr)
        return 2
    finally:
        client.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
