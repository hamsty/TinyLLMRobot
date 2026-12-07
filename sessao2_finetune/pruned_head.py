"""Output-head (lm_head) vocabulary pruning for robotic command generation on DE10-Lite.

Reduces Tiny-LLM's lm_head from [32000, 192] (~12.3 MB FP16) down to only the
~23 unique SentencePiece tokens needed to emit <ACTION>|<INTENSITY>|<TIME></s>
(< 10 KB in 16-bit fixed-point — fitting comfortably inside DE10-Lite's 204 KB M9K BRAM).
"""

from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn as nn

from generate_dataset import format_sft_prompt


def compute_robot_output_token_ids(tokenizer) -> List[int]:
    """Derive the exact sorted list of tokenizer IDs needed by the robotic grammar."""
    vocab_ids = set()
    if tokenizer.eos_token_id is not None:
        vocab_ids.add(int(tokenizer.eos_token_id))

    base_prompt = format_sft_prompt("Move forward.")
    prompt_ids = tokenizer.encode(base_prompt, add_special_tokens=True)

    # Probe every action + every digit 0..9 + decimal point + pipe separator
    probe_commands = [
        "FWD|0|0",
        "BWD|12|3",
        "LEFT|45|6",
        "RIGHT|78|9",
        "RUN|100|10",
        "STOP|0|0",
        "FWD|50|1.5",
        "BWD|25|2.5",
        "LEFT|90|0.5",
        "RIGHT|80|4.5",
    ]
    for cmd in probe_commands:
        full_ids = tokenizer.encode(f"{base_prompt} {cmd}", add_special_tokens=True)
        target_part = (
            full_ids[len(prompt_ids) :]
            if full_ids[: len(prompt_ids)] == prompt_ids
            else tokenizer.encode(f" {cmd}", add_special_tokens=False)
        )
        vocab_ids.update(int(i) for i in target_part)

    return sorted(vocab_ids)


def prune_model_lm_head(model: nn.Module, kept_token_ids: List[int]) -> List[int]:
    """Replace model.lm_head with a compact nn.Linear containing only kept_token_ids."""
    old_head = model.lm_head
    assert isinstance(old_head, nn.Linear), f"Expected nn.Linear lm_head, got {type(old_head)}"

    idx = torch.tensor(kept_token_ids, dtype=torch.long, device=old_head.weight.device)
    new_head = nn.Linear(
        old_head.in_features,
        len(kept_token_ids),
        bias=(old_head.bias is not None),
        device=old_head.weight.device,
        dtype=old_head.weight.dtype,
    )
    with torch.no_grad():
        new_head.weight.copy_(old_head.weight.index_select(0, idx))
        if old_head.bias is not None and new_head.bias is not None:
            new_head.bias.copy_(old_head.bias.index_select(0, idx))

    model.lm_head = new_head
    return kept_token_ids


def describe_pruned_vocab(tokenizer, kept_token_ids: List[int]) -> List[Dict[str, object]]:
    """Return human-readable mapping from local pruned index -> original vocab ID + text."""
    entries = []
    for local_idx, orig_id in enumerate(kept_token_ids):
        entries.append(
            {
                "local_id": local_idx,
                "vocab_id": int(orig_id),
                "token_piece": tokenizer.convert_ids_to_tokens(int(orig_id)),
                "decoded": tokenizer.decode([int(orig_id)], skip_special_tokens=False),
            }
        )
    return entries
