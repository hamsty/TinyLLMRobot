"""Unified Tiny-LLM Backend Wrapper (DE10-Lite FPGA v3, PyTorch CPU, PyTorch GPU) for Session 4."""

from __future__ import annotations

import json
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
S1_DIR = ROOT_DIR / "sessao1_baseline"
S2_DIR = ROOT_DIR / "sessao2_finetune"
S3_HOST_DIR = ROOT_DIR / "sessao3_fpga_verilog" / "host"

for p in (S1_DIR, S2_DIR, S3_HOST_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from metrics import ParsedCommand, parse_robot_command  # noqa: E402
from de10_host import (  # noqa: E402
    DE10LiteClient,
    FILE_SUFFIX,
    HardwarePanicError,
    SDRAM_BASE_WORDS,
    run_fpga_command,
    warm_prefix_kv_cache,
)

# Quartus Power Analyzer v3 official die power (W)
FPGA_V3_CHIP_POWER_W = 0.42628


@dataclass
class LLMInferenceResult:
    backend: str
    precision: str
    head_mode: str
    utterance: str
    raw_output: str
    parsed: ParsedCommand
    safe_command: str
    hw_total_ms: float
    hw_ttft_ms: float
    wall_total_ms: float
    hw_decode_tok_s: float
    total_cycles: int
    est_chip_energy_mj: float
    panic_triggered: bool = False
    error_message: str = ""


class UnifiedLLMBackend:
    """Switchable Tiny-LLM runner with a single pre-selected precision for Session 4."""

    def __init__(self) -> None:
        self.backend_kind: str = "uninitialized"
        self.is_connected: bool = False
        self._serial_lock = threading.Lock()
        self.precision: str = "int8"
        self.head_mode: str = "pruned"
        self.port: str = "COM4"
        self.baud: int = 2000000

        # FPGA state
        self._fpga_client: Optional[DE10LiteClient] = None
        self._tokenizer = None
        self._embed_q4_12: Optional[np.ndarray] = None
        self._kept_ids = []
        self._eos_local_id = 0
        self._eos_vocab_id = 2
        self._prefix_ids = []
        self._suffix_ids = []
        self._prefix_ready = False

        # PyTorch state
        self._pt_model = None
        self._pt_device = "cpu"
        self._pt_head = None

    def close(self) -> None:
        self.is_connected = False
        with self._serial_lock:
            if self._fpga_client is not None:
                try:
                    self._fpga_client.close()
                except Exception:
                    pass
                self._fpga_client = None
            self._prefix_ready = False

    def _load_shared_fpga_meta(self) -> None:
        if self._tokenizer is not None and self._embed_q4_12 is not None:
            return
        from transformers import AutoTokenizer

        artifacts_dir = S2_DIR / "fpga_artifacts"
        self._tokenizer = AutoTokenizer.from_pretrained(str(ROOT_DIR / "Tiny-LLM"), local_files_only=True)
        vocab_info = json.loads((artifacts_dir / "vocab_pruned.json").read_text(encoding="utf-8"))
        prefix_info = json.loads((artifacts_dir / "prefix_rom.json").read_text(encoding="utf-8"))
        self._kept_ids = [int(t["vocab_id"]) for t in vocab_info["tokens"]]
        self._eos_local_id = int(vocab_info["eos_local_id"])
        self._eos_vocab_id = int(vocab_info["eos_vocab_id"])
        self._prefix_ids = [int(i) for i in prefix_info["prefix_token_ids"]]
        self._suffix_ids = [int(i) for i in prefix_info["suffix_token_ids"]]
        emb_raw = (artifacts_dir / "weights_fixed_q4_12" / "embed_tokens.bin").read_bytes()
        self._embed_q4_12 = np.frombuffer(emb_raw, dtype="<i2").reshape(32000, 192)

    def connect(
        self,
        backend_kind: str,
        precision: str = "int8",
        head_mode: str = "pruned",
        port: str = "COM4",
        baud: int = 2000000,
        upload_weights: bool = False,
        status_cb=None,
    ) -> str:
        """Initialize selected backend ('fpga_de10', 'pytorch_cpu', 'pytorch_gpu')."""
        self.close()
        self.precision = precision
        self.head_mode = head_mode
        self.port = port
        self.baud = baud

        def _say(msg: str) -> None:
            if status_cb:
                status_cb(msg)

        if backend_kind == "fpga_de10":
            with self._serial_lock:
                _say(f"Conectando DE10-Lite em {port} @ {baud} bps...")
                self._load_shared_fpga_meta()
                self._fpga_client = DE10LiteClient(port=port, baud=baud, clk_hz=50e6)
                info = self._fpga_client.ping()
                if info["panic"]:
                    self._fpga_client.close()
                    self._fpga_client = None
                    raise HardwarePanicError("Botão de Pânico KEY[1] está travado! Pressione KEY[0] na DE10-Lite.")
                if not info["sdram_init_done"]:
                    self._fpga_client.close()
                    self._fpga_client = None
                    raise RuntimeError("SDRAM da DE10-Lite não inicializada. Pressione KEY[0].")

                artifacts_dir = S2_DIR / "fpga_artifacts"
                sfx = FILE_SUFFIX[precision]
                if upload_weights:
                    core_path = artifacts_dir / f"weights_{precision}" / f"sdram_core_{sfx}.bin"
                    _say(f"Subindo pesos {precision} ({core_path.stat().st_size/1024:.0f} KB) para SDRAM... aguarde")
                    self._fpga_client.sdram_write_bytes(SDRAM_BASE_WORDS[precision], core_path.read_bytes(), chunk_words=2048)
                    if head_mode == "full":
                        fh_path = artifacts_dir / f"weights_{precision}" / f"sdram_full_head_{sfx}.bin"
                        _say(f"Subindo full_head {precision} ({fh_path.stat().st_size/(1024*1024):.1f} MB)... aguarde")
                        self._fpga_client.sdram_write_bytes(SDRAM_BASE_WORDS["full_head_slot"], fh_path.read_bytes(), chunk_words=2048)

                _say(f"Aquecendo KV-cache do prefixo na FPGA ({precision}/{head_mode})...")
                warm_prefix_kv_cache(
                    self._fpga_client,
                    precision=precision,
                    head_full=(head_mode == "full"),
                    use_batch=(info["proto_version"] >= 3),
                )
                self._prefix_ready = True
                self.backend_kind = backend_kind
                self.is_connected = True
                return f"DE10-Lite v3 conectada ({port}) | {precision} / {head_mode} | proto v{info['proto_version']}"

        elif backend_kind in ("pytorch_cpu", "pytorch_gpu"):
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            from quantization import apply_quantization
            from pruned_head import build_pruned_head

            dev = "cuda" if (backend_kind == "pytorch_gpu" and torch.cuda.is_available()) else "cpu"
            self._pt_device = dev
            ckpt = S2_DIR / "checkpoints" / "tiny_llm_robot_sft"
            _say(f"Carregando Tiny-LLM SFT em {dev.upper()} ({precision}/{head_mode})...")
            self._tokenizer = AutoTokenizer.from_pretrained(str(ckpt), local_files_only=True)
            model = AutoModelForCausalLM.from_pretrained(str(ckpt), local_files_only=True)
            model = apply_quantization(model, precision, track_clipping=False)
            model.eval()
            model.to(dev)
            self._pt_model = model
            self._pt_head = build_pruned_head(model, self._tokenizer).to(dev) if head_mode == "pruned" else None
            self.backend_kind = backend_kind
            self.is_connected = True
            return f"PyTorch {dev.upper()} pronto | {precision} / {head_mode}"

        raise ValueError(f"Backend desconhecido: {backend_kind}")

    def check_fpga_panic(self) -> bool:
        """Non-blocking PING check: skips immediately if serial port is busy uploading or inferring."""
        if (not self.is_connected) or self.backend_kind != "fpga_de10" or self._fpga_client is None:
            return False
        if not self._serial_lock.acquire(blocking=False):
            return False
        try:
            info = self._fpga_client.ping()
            return bool(info.get("panic", False))
        except Exception:
            return False
        finally:
            self._serial_lock.release()

    def infer(self, utterance: str) -> LLMInferenceResult:
        """Run Tiny-LLM inference on the selected backend & precision."""
        utterance = utterance.strip()
        if not utterance:
            empty_parsed = parse_robot_command("")
            return LLMInferenceResult(
                backend=self.backend_kind,
                precision=self.precision,
                head_mode=self.head_mode,
                utterance=utterance,
                raw_output="",
                parsed=empty_parsed,
                safe_command="STOP|0|0",
                hw_total_ms=0.0,
                hw_ttft_ms=0.0,
                wall_total_ms=0.0,
                hw_decode_tok_s=0.0,
                total_cycles=0,
                est_chip_energy_mj=0.0,
                error_message="Transcrição vazia",
            )

        if self.backend_kind == "fpga_de10":
            if (not self.is_connected) or self._fpga_client is None:
                raise RuntimeError("FPGA DE10-Lite não conectada.")
            with self._serial_lock:
                try:
                    out = run_fpga_command(
                        client=self._fpga_client,
                        tokenizer=self._tokenizer,
                        kept_ids=self._kept_ids,
                        eos_local_id=self._eos_local_id,
                        eos_vocab_id=self._eos_vocab_id,
                        embed_q4_12=self._embed_q4_12,
                        prefix_ids=self._prefix_ids,
                        suffix_ids=self._suffix_ids,
                        utterance=utterance,
                        precision=self.precision,
                        head_full=(self.head_mode == "full"),
                        use_frozen_prefix=self._prefix_ready,
                        use_sdram_embed=False,
                        use_batched_prefill=True,
                    )
                except HardwarePanicError as exc:
                    return LLMInferenceResult(
                        backend=self.backend_kind,
                        precision=self.precision,
                        head_mode=self.head_mode,
                        utterance=utterance,
                        raw_output="PANIC",
                        parsed=parse_robot_command("STOP|0|0"),
                        safe_command="STOP|0|0",
                        hw_total_ms=0.0,
                        hw_ttft_ms=0.0,
                        wall_total_ms=0.0,
                        hw_decode_tok_s=0.0,
                        total_cycles=0,
                        est_chip_energy_mj=0.0,
                        panic_triggered=True,
                        error_message=str(exc),
                    )

                parsed = out["parsed"]
                safe_cmd = out["parsed_command"] if (parsed.strict_valid and out["parsed_command"]) else "STOP|0|0"
                if not parsed.strict_valid:
                    try:
                        self._fpga_client.set_display("STOP")
                    except Exception:
                        pass
            energy_mj = round(FPGA_V3_CHIP_POWER_W * out["hw_total_ms"], 2)
            return LLMInferenceResult(
                backend=self.backend_kind,
                precision=self.precision,
                head_mode=self.head_mode,
                utterance=utterance,
                raw_output=out["raw_output"],
                parsed=parsed,
                safe_command=safe_cmd,
                hw_total_ms=out["hw_total_ms"],
                hw_ttft_ms=out["hw_ttft_ms"],
                wall_total_ms=out["wall_total_ms"],
                hw_decode_tok_s=out["hw_decode_tok_s"],
                total_cycles=out["total_cycles"],
                est_chip_energy_mj=energy_mj,
            )

        elif self.backend_kind in ("pytorch_cpu", "pytorch_gpu"):
            import torch

            prompt = f"IN: {utterance}\nOUT:"
            enc = self._tokenizer(prompt, return_tensors="pt").to(self._pt_device)
            input_ids = enc["input_ids"]
            eos_id = self._tokenizer.eos_token_id
            gen_ids = []

            t_start = time.perf_counter()
            ttft_ms = 0.0
            with torch.no_grad():
                past = None
                cur = input_ids
                for step in range(16):
                    out_m = self._pt_model.model(input_ids=cur, past_key_values=past, use_cache=True)
                    hidden = out_m.last_hidden_state[:, -1, :]
                    past = out_m.past_key_values
                    if self._pt_head is not None:
                        logits = self._pt_head(hidden)
                        local_idx = int(torch.argmax(logits, dim=-1).item())
                        next_tok = int(self._pt_head.kept_token_ids[local_idx])
                    else:
                        logits = self._pt_model.lm_head(hidden)
                        next_tok = int(torch.argmax(logits, dim=-1).item())
                    if step == 0:
                        if self._pt_device == "cuda":
                            torch.cuda.synchronize()
                        ttft_ms = (time.perf_counter() - t_start) * 1000.0
                    if next_tok == eos_id:
                        break
                    gen_ids.append(next_tok)
                    cur = torch.tensor([[next_tok]], dtype=torch.long, device=self._pt_device)
            if self._pt_device == "cuda":
                torch.cuda.synchronize()
            total_ms = (time.perf_counter() - t_start) * 1000.0
            dec_ms = max(total_ms - ttft_ms, 1e-3)
            raw_out = self._tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            parsed = parse_robot_command(raw_out)
            parsed_norm = parsed.normalized()
            safe_cmd = parsed_norm if (parsed.strict_valid and parsed_norm) else "STOP|0|0"
            return LLMInferenceResult(
                backend=self.backend_kind,
                precision=self.precision,
                head_mode=self.head_mode,
                utterance=utterance,
                raw_output=raw_out,
                parsed=parsed,
                safe_command=safe_cmd,
                hw_total_ms=round(total_ms, 2),
                hw_ttft_ms=round(ttft_ms, 2),
                wall_total_ms=round(total_ms, 2),
                hw_decode_tok_s=round(max(len(gen_ids), 1) / (dec_ms / 1000.0), 1),
                total_cycles=0,
                est_chip_energy_mj=0.0,
            )

        raise RuntimeError("Backend não inicializado.")
