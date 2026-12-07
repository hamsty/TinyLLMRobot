"""Prompt templates for Session 1 (zero-shot and few-shot baseline without fine-tuning)."""

from __future__ import annotations

VALID_ACTIONS = ("FWD", "BWD", "LEFT", "RIGHT", "RUN", "STOP")

SYSTEM_INSTRUCTIONS = (
    "Translate the user's spoken instruction into a single robot command in the exact format:\n"
    "ACTION|INTENSITY|TIME\n"
    "Rules:\n"
    "- ACTION must be one of: FWD, BWD, LEFT, RIGHT, RUN, STOP.\n"
    "- INTENSITY is an integer from 0 to 100 (RUN=100, STOP=0, default=50, slow/slight=25, fast=80, sharp=90).\n"
    "- TIME is duration in seconds (STOP=0, brief=1, default=2, few=3, while=5).\n"
    "- Output ONLY the command and nothing else.\n"
)

# Disjoint from data/eval_commands.jsonl (no data leakage)
FEW_SHOT_EXAMPLES = [
    ("Walk forward at half speed for 2 seconds.", "FWD|50|2"),
    ("Step backward gently for 3 seconds.", "BWD|25|3"),
    ("Pivot left quickly for 1 second.", "LEFT|80|1"),
    ("Swing right at 40 percent for 4 seconds.", "RIGHT|40|4"),
    ("Run ahead for 3 seconds.", "RUN|100|3"),
    ("Stop moving.", "STOP|0|0"),
]


def build_prompt(utterance: str, mode: str = "few_shot") -> str:
    """Build a deterministic prompt for zero-shot or few-shot evaluation."""
    if mode == "zero_shot":
        return f"{SYSTEM_INSTRUCTIONS}\nInput: {utterance}\nOutput:"
    if mode == "few_shot":
        examples_block = "\n".join(
            f"Input: {inp}\nOutput: {out}" for inp, out in FEW_SHOT_EXAMPLES
        )
        return (
            f"{SYSTEM_INSTRUCTIONS}\n"
            f"{examples_block}\n"
            f"Input: {utterance}\n"
            f"Output:"
        )
    raise ValueError(f"Unsupported prompt mode: {mode!r}. Expected 'zero_shot' or 'few_shot'.")
