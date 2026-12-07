"""Portable quantization and fixed-point representation module for Tiny-LLM.

Supports FP32, FP16, INT8 (per-channel symmetric), INT4 (group-wise symmetric,
bit-packed into uint8), and 16-bit signed Fixed-Point (aligned with Intel MAX 10
DE10-Lite 18x18 DSP multipliers). Works identically on ARM64 CPU (Grace),
Blackwell CUDA GPU, and x86 dev environments without x86-only dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

SUPPORTED_PRECISIONS = (
    "fp32",
    "fp16",
    "int8",
    "int4",
    "fixed_q4_12",
    "fixed_q8_8",
)


@dataclass
class QuantizationStats:
    precision: str
    total_params: int = 0
    transformer_params: int = 0
    total_weight_bytes: int = 0
    transformer_weight_bytes: int = 0
    quantized_linear_layers: int = 0
    quantized_embeddings: int = 0
    weight_clipped_count: int = 0
    weight_total_count: int = 0
    extra: Dict[str, object] = field(default_factory=dict)

    @property
    def total_weight_mb(self) -> float:
        return self.total_weight_bytes / (1024 * 1024)

    @property
    def transformer_weight_mb(self) -> float:
        return self.transformer_weight_bytes / (1024 * 1024)

    @property
    def weight_clip_rate_pct(self) -> float:
        if self.weight_total_count == 0:
            return 0.0
        return 100.0 * self.weight_clipped_count / self.weight_total_count

    def to_dict(self) -> Dict[str, object]:
        return {
            "precision": self.precision,
            "total_params": self.total_params,
            "transformer_params": self.transformer_params,
            "total_weight_bytes": self.total_weight_bytes,
            "total_weight_mb": round(self.total_weight_mb, 4),
            "transformer_weight_bytes": self.transformer_weight_bytes,
            "transformer_weight_mb": round(self.transformer_weight_mb, 4),
            "quantized_linear_layers": self.quantized_linear_layers,
            "quantized_embeddings": self.quantized_embeddings,
            "weight_clip_rate_pct": round(self.weight_clip_rate_pct, 6),
            "extra": self.extra,
        }


class Int8Linear(nn.Module):
    """Per-output-channel symmetric INT8 weight-quantized Linear layer."""

    def __init__(self, linear: nn.Linear, compute_dtype: torch.dtype = torch.float32):
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.compute_dtype = compute_dtype

        w = linear.weight.detach().float()
        max_abs = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
        scale = max_abs / 127.0
        q_weight = torch.clamp(torch.round(w / scale), -127, 127).to(torch.int8)

        self.register_buffer("q_weight", q_weight)
        self.register_buffer("scale", scale.to(torch.float16))
        if linear.bias is not None:
            self.register_buffer("bias", linear.bias.detach().to(compute_dtype))
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.q_weight.to(x.dtype) * self.scale.to(x.dtype)
        b = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, w, b)


class Int8Embedding(nn.Module):
    """Per-row symmetric INT8 quantized Embedding table."""

    def __init__(self, embedding: nn.Embedding):
        super().__init__()
        self.num_embeddings = embedding.num_embeddings
        self.embedding_dim = embedding.embedding_dim
        self.padding_idx = embedding.padding_idx

        w = embedding.weight.detach().float()
        max_abs = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
        scale = max_abs / 127.0
        q_weight = torch.clamp(torch.round(w / scale), -127, 127).to(torch.int8)

        self.register_buffer("q_weight", q_weight)
        self.register_buffer("scale", scale.to(torch.float16))

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        q_rows = F.embedding(input_ids, self.q_weight, padding_idx=self.padding_idx)
        s_rows = F.embedding(input_ids, self.scale, padding_idx=self.padding_idx)
        return q_rows.to(torch.float32) * s_rows.to(torch.float32)


def _pack_int4_symmetric(
    w: torch.Tensor, group_size: int = 32
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Pack a 2D weight matrix [out, in] into bit-packed uint8 INT4 + FP16 scales."""
    out_features, in_features = w.shape
    pad = (group_size - (in_features % group_size)) % group_size
    if pad > 0:
        w = F.pad(w, (0, pad))
    padded_in = w.shape[1]
    num_groups = padded_in // group_size

    w_groups = w.view(out_features, num_groups, group_size)
    max_abs = w_groups.abs().amax(dim=2, keepdim=True).clamp(min=1e-8)
    scale = max_abs / 7.0
    q = torch.clamp(torch.round(w_groups / scale), -7, 7).to(torch.int8)

    # Shift [-7, 7] -> [1, 15] into unsigned 4-bit nibbles and pack 2 per uint8 byte
    q_u = (q.view(out_features, padded_in) + 8).to(torch.uint8)
    lo = q_u[:, 0::2]
    hi = q_u[:, 1::2]
    packed = (hi << 4) | lo
    return packed.contiguous(), scale.squeeze(-1).to(torch.float16).contiguous(), padded_in


def _unpack_int4_symmetric(
    packed: torch.Tensor,
    scale: torch.Tensor,
    in_features: int,
    padded_in: int,
    group_size: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    out_features = packed.shape[0]
    lo = (packed & 0x0F).to(torch.int8) - 8
    hi = ((packed >> 4) & 0x0F).to(torch.int8) - 8
    unpacked = torch.empty((out_features, padded_in), dtype=torch.int8, device=packed.device)
    unpacked[:, 0::2] = lo
    unpacked[:, 1::2] = hi

    num_groups = padded_in // group_size
    w_groups = unpacked.view(out_features, num_groups, group_size).to(dtype)
    w_deq = (w_groups * scale.to(dtype).unsqueeze(-1)).view(out_features, padded_in)
    return w_deq[:, :in_features]


class Int4Linear(nn.Module):
    """Group-wise symmetric INT4 (packed uint8, 2 weights/byte) Linear layer."""

    def __init__(self, linear: nn.Linear, group_size: int = 32):
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.group_size = group_size

        packed, scale, padded_in = _pack_int4_symmetric(
            linear.weight.detach().float(), group_size=group_size
        )
        self.padded_in = padded_in
        self.register_buffer("packed_weight", packed)
        self.register_buffer("scale", scale)
        if linear.bias is not None:
            self.register_buffer("bias", linear.bias.detach().float())
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = _unpack_int4_symmetric(
            self.packed_weight,
            self.scale,
            self.in_features,
            self.padded_in,
            self.group_size,
            x.dtype,
        )
        b = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, w, b)


class Int4Embedding(nn.Module):
    """Group-wise symmetric INT4 (packed uint8) Embedding table."""

    def __init__(self, embedding: nn.Embedding, group_size: int = 32):
        super().__init__()
        self.num_embeddings = embedding.num_embeddings
        self.embedding_dim = embedding.embedding_dim
        self.padding_idx = embedding.padding_idx
        self.group_size = group_size

        packed, scale, padded_in = _pack_int4_symmetric(
            embedding.weight.detach().float(), group_size=group_size
        )
        self.padded_in = padded_in
        self.register_buffer("packed_weight", packed)
        self.register_buffer("scale", scale)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        flat_ids = input_ids.reshape(-1)
        p_rows = F.embedding(flat_ids, self.packed_weight)
        s_rows = F.embedding(flat_ids, self.scale)
        rows = _unpack_int4_symmetric(
            p_rows,
            s_rows,
            self.embedding_dim,
            self.padded_in,
            self.group_size,
            torch.float32,
        )
        return rows.view(*input_ids.shape, self.embedding_dim)


def _quantize_fixed_signed(
    tensor: torch.Tensor, frac_bits: int, total_bits: int = 16
) -> Tuple[torch.Tensor, int]:
    """Quantize tensor to signed fixed-point Q(total_bits - frac_bits).frac_bits."""
    scale = float(1 << frac_bits)
    q_min = -(1 << (total_bits - 1))
    q_max = (1 << (total_bits - 1)) - 1
    scaled = torch.round(tensor.float() * scale)
    clipped = int(((scaled < q_min) | (scaled > q_max)).sum().item())
    q = torch.clamp(scaled, q_min, q_max).to(torch.int16)
    return q, clipped


class FixedPointLinear(nn.Module):
    """16-bit signed Fixed-Point Linear layer aligned with DE10-Lite 18x18 DSPs.

    Weights are stored as int16 in Q(16-w_frac).w_frac.
    Activations are quantized on-the-fly to int16 in Q(16-a_frac).a_frac,
    modeling hardware saturation and fractional truncation faithfully.
    """

    def __init__(
        self,
        linear: nn.Linear,
        weight_frac_bits: int = 12,
        act_frac_bits: int = 8,
    ):
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.weight_frac_bits = weight_frac_bits
        self.act_frac_bits = act_frac_bits
        self.w_inv_scale = 1.0 / float(1 << weight_frac_bits)
        self.a_scale = float(1 << act_frac_bits)
        self.a_inv_scale = 1.0 / self.a_scale

        q_w, clipped = _quantize_fixed_signed(
            linear.weight.detach(), frac_bits=weight_frac_bits, total_bits=16
        )
        self.weight_clipped = clipped
        self.weight_total = linear.weight.numel()
        self.register_buffer("q_weight", q_w)

        if linear.bias is not None:
            q_b, _ = _quantize_fixed_signed(
                linear.bias.detach(), frac_bits=act_frac_bits, total_bits=16
            )
            self.register_buffer("q_bias", q_b)
        else:
            self.q_bias = None

        # Runtime activation clipping telemetry (disable during timed GPU runs to avoid .item() sync)
        self.track_clipping = True
        self.act_clipped_total = 0
        self.act_elements_total = 0

    def _quantize_act(self, x: torch.Tensor) -> torch.Tensor:
        scaled = torch.round(x.float() * self.a_scale)
        if self.track_clipping:
            self.act_clipped_total += int(((scaled < -32768) | (scaled > 32767)).sum().item())
            self.act_elements_total += x.numel()
        return torch.clamp(scaled, -32768, 32767) * self.a_inv_scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_q = self._quantize_act(x).to(x.dtype)
        w_q = self.q_weight.to(x.dtype) * self.w_inv_scale
        b_q = (
            self.q_bias.to(x.dtype) * self.a_inv_scale
            if self.q_bias is not None
            else None
        )
        out = F.linear(x_q, w_q, b_q)
        return self._quantize_act(out).to(x.dtype)


class FixedPointEmbedding(nn.Module):
    """16-bit signed Fixed-Point Embedding table."""

    def __init__(self, embedding: nn.Embedding, weight_frac_bits: int = 12):
        super().__init__()
        self.num_embeddings = embedding.num_embeddings
        self.embedding_dim = embedding.embedding_dim
        self.padding_idx = embedding.padding_idx
        self.weight_frac_bits = weight_frac_bits
        self.inv_scale = 1.0 / float(1 << weight_frac_bits)

        q_w, clipped = _quantize_fixed_signed(
            embedding.weight.detach(), frac_bits=weight_frac_bits, total_bits=16
        )
        self.weight_clipped = clipped
        self.weight_total = embedding.weight.numel()
        self.register_buffer("q_weight", q_w)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        q_rows = F.embedding(input_ids, self.q_weight, padding_idx=self.padding_idx)
        return q_rows.to(torch.float32) * self.inv_scale


def _count_model_storage(model: nn.Module) -> Tuple[int, int, int, int]:
    """Compute exact parameter counts and weight/buffer byte storage.

    Separates total model storage from Transformer-only storage
    (excluding embed_tokens and lm_head, which represent ~94.6% of Tiny-LLM).
    """
    total_params = 0
    transformer_params = 0
    total_bytes = 0
    transformer_bytes = 0

    for name, module in model.named_modules():
        is_vocab_layer = ("embed_tokens" in name) or ("lm_head" in name)
        # Leaf parameters
        for p in module.parameters(recurse=False):
            n = p.numel()
            b = n * p.element_size()
            total_params += n
            total_bytes += b
            if not is_vocab_layer:
                transformer_params += n
                transformer_bytes += b
        # Quantized weight buffers
        if isinstance(
            module,
            (
                Int8Linear,
                Int8Embedding,
                Int4Linear,
                Int4Embedding,
                FixedPointLinear,
                FixedPointEmbedding,
            ),
        ):
            if isinstance(module, (Int8Linear, Int4Linear, FixedPointLinear)):
                logical_params = module.in_features * module.out_features
                if getattr(module, "bias", None) is not None or getattr(module, "q_bias", None) is not None:
                    logical_params += module.out_features
            else:
                logical_params = module.num_embeddings * module.embedding_dim

            buf_bytes = sum(
                buf.numel() * buf.element_size()
                for buf in module.buffers(recurse=False)
                if buf is not None
            )
            total_params += logical_params
            total_bytes += buf_bytes
            if not is_vocab_layer:
                transformer_params += logical_params
                transformer_bytes += buf_bytes

    return total_params, transformer_params, total_bytes, transformer_bytes


def _replace_modules(
    model: nn.Module,
    precision: str,
    quantize_embeddings: bool,
    int4_group_size: int,
    stats: QuantizationStats,
) -> None:
    """Recursively replace nn.Linear (and optionally nn.Embedding) modules."""
    for name, child in list(model.named_children()):
        if isinstance(child, nn.Linear):
            if precision == "int8":
                new_mod = Int8Linear(child)
            elif precision == "int4":
                new_mod = Int4Linear(child, group_size=int4_group_size)
            elif precision == "fixed_q4_12":
                new_mod = FixedPointLinear(child, weight_frac_bits=12, act_frac_bits=8)
                stats.weight_clipped_count += new_mod.weight_clipped
                stats.weight_total_count += new_mod.weight_total
            elif precision == "fixed_q8_8":
                new_mod = FixedPointLinear(child, weight_frac_bits=8, act_frac_bits=8)
                stats.weight_clipped_count += new_mod.weight_clipped
                stats.weight_total_count += new_mod.weight_total
            else:
                continue
            setattr(model, name, new_mod)
            stats.quantized_linear_layers += 1
        elif isinstance(child, nn.Embedding) and quantize_embeddings:
            if precision == "int8":
                new_mod = Int8Embedding(child)
            elif precision == "int4":
                new_mod = Int4Embedding(child, group_size=int4_group_size)
            elif precision == "fixed_q4_12":
                new_mod = FixedPointEmbedding(child, weight_frac_bits=12)
                stats.weight_clipped_count += new_mod.weight_clipped
                stats.weight_total_count += new_mod.weight_total
            elif precision == "fixed_q8_8":
                new_mod = FixedPointEmbedding(child, weight_frac_bits=8)
                stats.weight_clipped_count += new_mod.weight_clipped
                stats.weight_total_count += new_mod.weight_total
            else:
                continue
            setattr(model, name, new_mod)
            stats.quantized_embeddings += 1
        else:
            _replace_modules(
                child,
                precision=precision,
                quantize_embeddings=quantize_embeddings,
                int4_group_size=int4_group_size,
                stats=stats,
            )


def apply_precision(
    model: nn.Module,
    precision: str,
    device: torch.device,
    quantize_embeddings: bool = True,
    int4_group_size: int = 32,
) -> Tuple[nn.Module, QuantizationStats]:
    """Convert/quantize model in-place to the requested numerical format and move to device."""
    if precision not in SUPPORTED_PRECISIONS:
        raise ValueError(
            f"Unsupported precision {precision!r}. Supported: {SUPPORTED_PRECISIONS}"
        )

    stats = QuantizationStats(precision=precision)

    if precision == "fp32":
        model = model.to(dtype=torch.float32)
        stats.extra["compute_dtype"] = "float32"
    elif precision == "fp16":
        model = model.to(dtype=torch.float16)
        stats.extra["compute_dtype"] = "float16"
    elif precision in ("int8", "int4", "fixed_q4_12", "fixed_q8_8"):
        # Keep non-quantized norms/RoPE in fp32 for cross-device consistency
        model = model.to(dtype=torch.float32)
        _replace_modules(
            model,
            precision=precision,
            quantize_embeddings=quantize_embeddings,
            int4_group_size=int4_group_size,
            stats=stats,
        )
        stats.extra["quantize_embeddings"] = quantize_embeddings
        if precision == "int4":
            stats.extra["group_size"] = int4_group_size
        elif precision == "fixed_q4_12":
            stats.extra["weight_format"] = "Q4.12 (int16)"
            stats.extra["activation_format"] = "Q8.8 (int16)"
        elif precision == "fixed_q8_8":
            stats.extra["weight_format"] = "Q8.8 (int16)"
            stats.extra["activation_format"] = "Q8.8 (int16)"

    model = model.to(device)
    model.eval()

    tp, trp, tb, trb = _count_model_storage(model)
    stats.total_params = tp
    stats.transformer_params = trp
    stats.total_weight_bytes = tb
    stats.transformer_weight_bytes = trb
    return model, stats


def collect_fixed_point_activation_stats(model: nn.Module) -> Dict[str, float]:
    """Collect runtime activation clipping rate across FixedPointLinear layers."""
    clipped = 0
    total = 0
    for module in model.modules():
        if isinstance(module, FixedPointLinear):
            clipped += module.act_clipped_total
            total += module.act_elements_total
    rate = (100.0 * clipped / total) if total > 0 else 0.0
    return {
        "act_clipped_count": clipped,
        "act_elements_total": total,
        "act_clip_rate_pct": round(rate, 6),
    }
