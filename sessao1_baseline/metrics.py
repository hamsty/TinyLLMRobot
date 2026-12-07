"""Command parsing, NLP evaluation metrics, and Session 1 -> Session 2 decision gate."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from prompts import VALID_ACTIONS

STRICT_CMD_RE = re.compile(
    r"^(FWD|BWD|LEFT|RIGHT|RUN|STOP)\|(\d{1,3})\|(\d+(?:\.\d+)?)$"
)
RELAXED_CMD_RE = re.compile(
    r"\b(FWD|BWD|LEFT|RIGHT|RUN|STOP)\s*\|\s*(\d{1,3})\s*\|\s*(\d+(?:\.\d+)?)\b",
    re.IGNORECASE,
)

# Thresholds for Session 1 -> Session 2 decision gate
DECISION_THRESHOLDS = {
    "min_valid_format_rate": 0.85,
    "min_action_accuracy": 0.85,
    "min_operational_match": 0.75,
}


@dataclass
class ParsedCommand:
    raw_text: str
    first_line: str
    strict_valid: bool
    relaxed_valid: bool
    action: Optional[str]
    intensity: Optional[int]
    duration: Optional[float]

    def normalized(self) -> Optional[str]:
        if self.action is None or self.intensity is None or self.duration is None:
            return None
        dur_str = (
            str(int(self.duration))
            if float(self.duration).is_integer()
            else f"{self.duration:g}"
        )
        return f"{self.action}|{self.intensity}|{dur_str}"


def parse_robot_command(raw_output: str) -> ParsedCommand:
    """Parse raw LLM output into <ACTION>|<INTENSITY>|<TIME>.

    Checks strict format on the first non-empty line, and also runs a relaxed
    regex search across the output to distinguish formatting failures from
    semantic failures.
    """
    lines = [ln.strip() for ln in raw_output.strip().splitlines() if ln.strip()]
    first_line = lines[0] if lines else ""

    m_strict = STRICT_CMD_RE.match(first_line)
    if m_strict:
        action = m_strict.group(1).upper()
        intensity = int(m_strict.group(2))
        duration = float(m_strict.group(3))
        if 0 <= intensity <= 100:
            return ParsedCommand(
                raw_text=raw_output,
                first_line=first_line,
                strict_valid=True,
                relaxed_valid=True,
                action=action,
                intensity=intensity,
                duration=duration,
            )

    m_relaxed = RELAXED_CMD_RE.search(raw_output)
    if m_relaxed:
        action = m_relaxed.group(1).upper()
        intensity = min(max(int(m_relaxed.group(2)), 0), 100)
        duration = float(m_relaxed.group(3))
        return ParsedCommand(
            raw_text=raw_output,
            first_line=first_line,
            strict_valid=False,
            relaxed_valid=True,
            action=action,
            intensity=intensity,
            duration=duration,
        )

    return ParsedCommand(
        raw_text=raw_output,
        first_line=first_line,
        strict_valid=False,
        relaxed_valid=False,
        action=None,
        intensity=None,
        duration=None,
    )


def evaluate_predictions(
    records: List[Dict[str, object]],
    intensity_tol: int = 15,
    duration_tol: float = 1.0,
) -> Dict[str, object]:
    """Compute granular robotic NLP metrics over evaluated sample records."""
    n = len(records)
    if n == 0:
        return {}

    strict_valid = 0
    relaxed_valid = 0
    action_correct = 0
    strict_exact = 0
    operational_match = 0

    intensity_errors: List[float] = []
    intensity_within_tol = 0
    duration_errors: List[float] = []
    duration_within_tol = 0

    # Move/Turn specific parameter accuracy (actions where intensity/time vary)
    move_turn_actions = {"FWD", "BWD", "LEFT", "RIGHT"}
    mt_intensity_errors: List[float] = []
    mt_duration_errors: List[float] = []

    per_class_total: Dict[str, int] = {a: 0 for a in VALID_ACTIONS}
    per_class_correct: Dict[str, int] = {a: 0 for a in VALID_ACTIONS}
    confusion: Dict[str, Dict[str, int]] = {
        a: {p: 0 for p in (*VALID_ACTIONS, "INVALID")} for a in VALID_ACTIONS
    }

    for rec in records:
        exp_action = str(rec["expected_action"])
        exp_int = int(rec["expected_intensity"])
        exp_dur = float(rec["expected_duration"])

        pred_action = rec.get("pred_action")
        pred_int = rec.get("pred_intensity")
        pred_dur = rec.get("pred_duration")

        if rec.get("strict_valid"):
            strict_valid += 1
        if rec.get("relaxed_valid"):
            relaxed_valid += 1

        per_class_total[exp_action] = per_class_total.get(exp_action, 0) + 1
        pred_label = pred_action if pred_action in VALID_ACTIONS else "INVALID"
        confusion[exp_action][pred_label] += 1

        act_ok = pred_action == exp_action
        if act_ok:
            action_correct += 1
            per_class_correct[exp_action] += 1

        if pred_int is not None and pred_dur is not None:
            i_err = abs(int(pred_int) - exp_int)
            d_err = abs(float(pred_dur) - exp_dur)
            intensity_errors.append(float(i_err))
            duration_errors.append(float(d_err))
            if i_err <= intensity_tol:
                intensity_within_tol += 1
            if d_err <= duration_tol:
                duration_within_tol += 1

            if exp_action in move_turn_actions:
                mt_intensity_errors.append(float(i_err))
                mt_duration_errors.append(float(d_err))

            if act_ok and i_err == 0 and d_err == 0.0 and rec.get("strict_valid"):
                strict_exact += 1
            if act_ok and i_err <= intensity_tol and d_err <= duration_tol:
                operational_match += 1

    per_class_acc = {
        a: round(per_class_correct[a] / per_class_total[a], 4)
        if per_class_total[a] > 0
        else 0.0
        for a in VALID_ACTIONS
    }

    return {
        "num_samples": n,
        "strict_valid_rate": round(strict_valid / n, 4),
        "relaxed_valid_rate": round(relaxed_valid / n, 4),
        "action_accuracy": round(action_correct / n, 4),
        "strict_exact_match": round(strict_exact / n, 4),
        "operational_match": round(operational_match / n, 4),
        "intensity_mae": round(sum(intensity_errors) / len(intensity_errors), 3)
        if intensity_errors
        else None,
        "intensity_tol_acc": round(intensity_within_tol / n, 4),
        "duration_mae": round(sum(duration_errors) / len(duration_errors), 3)
        if duration_errors
        else None,
        "duration_tol_acc": round(duration_within_tol / n, 4),
        "move_turn_intensity_mae": round(
            sum(mt_intensity_errors) / len(mt_intensity_errors), 3
        )
        if mt_intensity_errors
        else None,
        "move_turn_duration_mae": round(
            sum(mt_duration_errors) / len(mt_duration_errors), 3
        )
        if mt_duration_errors
        else None,
        "per_class_accuracy": per_class_acc,
        "confusion_matrix": confusion,
    }


def decide_next_session(
    best_metrics: Dict[str, object],
    thresholds: Optional[Dict[str, float]] = None,
) -> Tuple[str, List[str]]:
    """Decision gate between Session 2 (Fine-Tuning) and direct FPGA implementation."""
    th = thresholds or DECISION_THRESHOLDS
    reasons: List[str] = []

    valid_rate = float(best_metrics.get("strict_valid_rate", 0.0))
    act_acc = float(best_metrics.get("action_accuracy", 0.0))
    op_match = float(best_metrics.get("operational_match", 0.0))

    if valid_rate < th["min_valid_format_rate"]:
        reasons.append(
            f"strict_valid_rate={valid_rate:.1%} < {th['min_valid_format_rate']:.0%}"
        )
    if act_acc < th["min_action_accuracy"]:
        reasons.append(
            f"action_accuracy={act_acc:.1%} < {th['min_action_accuracy']:.0%}"
        )
    if op_match < th["min_operational_match"]:
        reasons.append(
            f"operational_match={op_match:.1%} < {th['min_operational_match']:.0%}"
        )

    if reasons:
        return "PROCEED_TO_SESSION_2_FINETUNING", reasons
    return "PROCEED_DIRECTLY_TO_FPGA", [
        f"All baseline thresholds met (valid={valid_rate:.1%}, action={act_acc:.1%}, operational={op_match:.1%})."
    ]
