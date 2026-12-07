"""Generate a balanced, zero-leakage English robotic command dataset for Session 2 SFT.

Produces train_commands.jsonl and val_commands.jsonl covering all 6 actions
(FWD, BWD, LEFT, RIGHT, RUN, STOP) with explicit, implicit, and conversational
phrasings while strictly excluding any utterance present in Session 1's held-out
eval_commands.jsonl.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Dict, List, Set, Tuple

PROMPT_TEMPLATE = "IN: {utterance}\nOUT:"


def format_sft_prompt(utterance: str) -> str:
    """Short, FPGA-friendly prompt format (~10-18 tokens) for the fine-tuned model."""
    return PROMPT_TEMPLATE.format(utterance=utterance.strip())


def _normalize_text(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    return re.sub(r"\s+", " ", text)


def _load_heldout_normalized(eval_path: Path) -> Set[str]:
    heldout: Set[str] = set()
    if not eval_path.exists():
        return heldout
    with open(eval_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            heldout.add(_normalize_text(str(item["utterance"])))
    return heldout


NUM_WORDS = {
    1: "one",
    2: "two",
    3: "three",
    4: "four",
    5: "five",
    6: "six",
    7: "seven",
    8: "eight",
    9: "nine",
    10: "ten",
}

EXPLICIT_INTENSITIES = [
    10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100
]

IMPLICIT_MOVE_INTENSITIES: List[Tuple[str, int]] = [
    ("very slowly", 20),
    ("gently", 25),
    ("slowly", 25),
    ("carefully", 25),
    ("softly", 25),
    ("at low speed", 25),
    ("moderately", 50),
    ("at medium speed", 50),
    ("at normal speed", 50),
    ("at half speed", 50),
    ("fast", 80),
    ("quickly", 80),
    ("rapidly", 80),
    ("at high speed", 80),
    ("briskly", 80),
    ("at full power", 100),
]

IMPLICIT_TURN_INTENSITIES: List[Tuple[str, int]] = [
    ("slightly", 25),
    ("gently", 25),
    ("slowly", 25),
    ("softly", 25),
    ("carefully", 25),
    ("moderately", 50),
    ("normally", 50),
    ("at medium intensity", 50),
    ("fast", 80),
    ("quickly", 80),
    ("strongly", 80),
    ("sharply", 90),
    ("hard", 90),
]

IMPLICIT_DURATIONS: List[Tuple[str, int]] = [
    ("for a brief moment", 1),
    ("for a short moment", 1),
    ("for a moment", 1),
    ("briefly", 1),
    ("for just a second", 1),
    ("for a couple of seconds", 2),
    ("for a few seconds", 3),
    ("for a while", 5),
]

CONV_PREFIXES = [
    "hey robot ",
    "robot ",
    "robot please ",
    "please ",
    "hey ",
    "can you ",
    "could you ",
    "ok robot ",
    "okay ",
    "go ahead and ",
]

CONV_SUFFIXES = [
    "",
    " please",
    " now",
    " right now",
]


def _format_duration_phrase(rng: random.Random, dur: int, conversational: bool) -> str:
    unit = "second" if dur == 1 else "seconds"
    use_word = rng.random() < (0.55 if conversational else 0.30)
    num_str = NUM_WORDS[dur] if (use_word and dur in NUM_WORDS) else str(dur)
    if conversational and rng.random() < 0.25:
        return f"for like {num_str} {unit}"
    if not conversational and rng.random() < 0.12:
        return f"for {dur}s"
    return f"for {num_str} {unit}"


def _format_explicit_intensity(rng: random.Random, val: int, is_turn: bool) -> str:
    noun_pool = (
        ["intensity", "power", ""]
        if is_turn
        else ["speed", "power", ""]
    )
    noun = rng.choice(noun_pool)
    pct = "%" if rng.random() < 0.2 else " percent"
    if noun:
        return f"at {val}{pct} {noun}"
    return f"at {val}{pct}"


def _sample_fwd(rng: random.Random) -> Tuple[str, int, int, str]:
    style = rng.choices(["explicit", "implicit", "conversational"], weights=[0.42, 0.33, 0.25])[0]
    verbs_full = [
        "move forward", "drive forward", "go forward", "go straight ahead",
        "go straight", "advance forward", "advance", "push forward",
        "proceed forward", "head forward", "roll forward", "move ahead",
        "walk forward", "travel forward",
    ]
    verb = rng.choice(verbs_full)

    if style == "explicit":
        intensity = rng.choice(EXPLICIT_INTENSITIES)
        dur = rng.randint(1, 10)
        int_p = _format_explicit_intensity(rng, intensity, is_turn=False)
        dur_p = _format_duration_phrase(rng, dur, conversational=False)
        utt = f"{verb.capitalize()} {int_p} {dur_p}."
        return utt, intensity, dur, style

    if style == "implicit":
        if rng.random() < 0.12:
            # Creep gently -> 20
            dur_p, dur = rng.choice(IMPLICIT_DURATIONS)
            utt = f"{rng.choice(['Creep forward', 'Inch forward'])} {rng.choice(['gently', 'slowly'])} {dur_p}."
            return utt, 20, dur, style
        int_p, intensity = rng.choice(IMPLICIT_MOVE_INTENSITIES)
        if rng.random() < 0.55:
            dur = rng.randint(1, 8)
            dur_p = _format_duration_phrase(rng, dur, conversational=False)
        else:
            dur_p, dur = rng.choice(IMPLICIT_DURATIONS)
        utt = f"{verb.capitalize()} {int_p} {dur_p}."
        return utt, intensity, dur, style

    # Conversational
    prefix = rng.choice(CONV_PREFIXES)
    suffix = rng.choice(CONV_SUFFIXES)
    variant = rng.choice(["default", "with_dur", "with_int_dur", "little_bit"])
    if variant == "default":
        utt = f"{prefix}{verb}{suffix}"
        return utt.strip(), 50, 2, style
    if variant == "little_bit":
        utt = f"{prefix}{verb} a little bit"
        return utt.strip(), 25, 1, style
    if variant == "with_dur":
        dur = rng.randint(1, 7)
        dur_p = _format_duration_phrase(rng, dur, conversational=True)
        utt = f"{prefix}{verb} {dur_p}"
        return utt.strip(), 50, dur, style
    int_p, intensity = rng.choice(IMPLICIT_MOVE_INTENSITIES)
    dur = rng.randint(1, 7)
    dur_p = _format_duration_phrase(rng, dur, conversational=True)
    utt = f"{prefix}{verb} {int_p} {dur_p}"
    return utt.strip(), intensity, dur, style


def _sample_bwd(rng: random.Random) -> Tuple[str, int, int, str]:
    style = rng.choices(["explicit", "implicit", "conversational"], weights=[0.42, 0.33, 0.25])[0]
    verbs_full = [
        "move backward", "move backwards", "go backward", "go backwards",
        "reverse", "back up", "pull back", "drive backward",
        "step backward", "roll backward", "retreat", "move back",
    ]
    verb = rng.choice(verbs_full)

    if style == "explicit":
        intensity = rng.choice(EXPLICIT_INTENSITIES)
        dur = rng.randint(1, 10)
        int_p = _format_explicit_intensity(rng, intensity, is_turn=False)
        dur_p = _format_duration_phrase(rng, dur, conversational=False)
        utt = f"{verb.capitalize()} {int_p} {dur_p}."
        return utt, intensity, dur, style

    if style == "implicit":
        int_p, intensity = rng.choice(IMPLICIT_MOVE_INTENSITIES)
        if rng.random() < 0.55:
            dur = rng.randint(1, 8)
            dur_p = _format_duration_phrase(rng, dur, conversational=False)
        else:
            dur_p, dur = rng.choice(IMPLICIT_DURATIONS)
        utt = f"{verb.capitalize()} {int_p} {dur_p}."
        return utt, intensity, dur, style

    prefix = rng.choice(CONV_PREFIXES)
    suffix = rng.choice(CONV_SUFFIXES)
    variant = rng.choice(["default", "with_dur", "with_int_dur", "little_bit"])
    if variant == "default":
        utt = f"{prefix}{verb}{suffix}"
        return utt.strip(), 50, 2, style
    if variant == "little_bit":
        utt = f"{prefix}{verb} a little bit"
        return utt.strip(), 25, 1, style
    if variant == "with_dur":
        dur = rng.randint(1, 7)
        dur_p = _format_duration_phrase(rng, dur, conversational=True)
        utt = f"{prefix}{verb}{rng.choice(['', ' now'])} {dur_p}"
        return utt.strip(), 50, dur, style
    int_p, intensity = rng.choice(IMPLICIT_MOVE_INTENSITIES)
    dur = rng.randint(1, 7)
    dur_p = _format_duration_phrase(rng, dur, conversational=True)
    utt = f"{prefix}{verb} {int_p} {dur_p}"
    return utt.strip(), intensity, dur, style


def _sample_turn(rng: random.Random, direction: str) -> Tuple[str, int, int, str]:
    style = rng.choices(["explicit", "implicit", "conversational"], weights=[0.42, 0.33, 0.25])[0]
    verbs = [
        f"turn {direction}",
        f"rotate {direction}",
        f"steer {direction}",
        f"turn to the {direction}",
        f"rotate to your {direction}",
        f"spin {direction}",
        f"pivot {direction}",
        f"veer to the {direction}",
        f"curve to the {direction}",
    ]
    verb = rng.choice(verbs)

    if style == "explicit":
        intensity = rng.choice(EXPLICIT_INTENSITIES)
        dur = rng.randint(1, 8)
        int_p = _format_explicit_intensity(rng, intensity, is_turn=True)
        dur_p = _format_duration_phrase(rng, dur, conversational=False)
        utt = f"{verb.capitalize()} {int_p} {dur_p}."
        return utt, intensity, dur, style

    if style == "implicit":
        if rng.random() < 0.25:
            adj, intensity = rng.choice(
                [("sharp", 90), ("hard", 90), ("tight", 90), ("gentle", 25), ("slight", 25), ("wide", 30)]
            )
            dur = rng.randint(1, 5)
            dur_p = _format_duration_phrase(rng, dur, conversational=False)
            utt = f"Make a {adj} {direction} turn {dur_p}."
            return utt, intensity, dur, style
        if rng.random() < 0.25:
            adv, intensity = rng.choice([("gently", 25), ("slightly", 25), ("sharply", 90), ("quickly", 80)])
            dur_p, dur = rng.choice(IMPLICIT_DURATIONS) if rng.random() < 0.5 else (
                _format_duration_phrase(rng, rng.randint(1, 5), False), 0
            )
            if dur == 0:
                dur = rng.randint(1, 5)
                dur_p = _format_duration_phrase(rng, dur, conversational=False)
            base_v = rng.choice(["Turn", "Veer", "Curve", "Rotate", "Steer"])
            prep = rng.choice([f"to the {direction}", direction])
            utt = f"{base_v} {adv} {prep} {dur_p}."
            return utt, intensity, dur, style

        int_p, intensity = rng.choice(IMPLICIT_TURN_INTENSITIES)
        if rng.random() < 0.55:
            dur = rng.randint(1, 6)
            dur_p = _format_duration_phrase(rng, dur, conversational=False)
        else:
            dur_p, dur = rng.choice(IMPLICIT_DURATIONS)
        utt = f"{verb.capitalize()} {int_p} {dur_p}."
        return utt, intensity, dur, style

    prefix = rng.choice(CONV_PREFIXES)
    suffix = rng.choice(CONV_SUFFIXES)
    variant = rng.choice(["default", "with_dur", "with_int_dur", "little_bit"])
    if variant == "default":
        utt = f"{prefix}{verb}{suffix}"
        return utt.strip(), 50, 2, style
    if variant == "little_bit":
        utt = f"{prefix}{verb} a little bit"
        return utt.strip(), 25, 1, style
    if variant == "with_dur":
        dur = rng.randint(1, 6)
        dur_p = _format_duration_phrase(rng, dur, conversational=True)
        utt = f"{prefix}{verb} {dur_p}"
        return utt.strip(), 50, dur, style
    int_p, intensity = rng.choice(IMPLICIT_TURN_INTENSITIES)
    dur = rng.randint(1, 6)
    dur_p = _format_duration_phrase(rng, dur, conversational=True)
    utt = f"{prefix}{verb} {int_p} {dur_p}"
    return utt.strip(), intensity, dur, style


def _sample_run(rng: random.Random) -> Tuple[str, int, int, str]:
    style = rng.choices(["explicit", "implicit", "conversational"], weights=[0.42, 0.33, 0.25])[0]
    verbs = [
        "run", "run forward", "run ahead", "sprint", "sprint ahead",
        "sprint forward", "dash", "dash forward", "dash ahead",
        "run at full speed", "go at maximum speed", "go at top speed",
        "full throttle ahead", "full speed ahead", "race forward",
        "charge forward",
    ]
    verb = rng.choice(verbs)

    if style == "explicit":
        dur = rng.randint(1, 10)
        dur_p = _format_duration_phrase(rng, dur, conversational=False)
        utt = f"{verb.capitalize()} {dur_p}."
        return utt, 100, dur, style

    if style == "implicit":
        dur_p, dur = rng.choice(IMPLICIT_DURATIONS)
        utt = f"{verb.capitalize()} {dur_p}."
        return utt, 100, dur, style

    prefix = rng.choice(CONV_PREFIXES + ["hurry up and ", "quick ", "come on "])
    if rng.random() < 0.45:
        punct = rng.choice(["", "!", " now"])
        utt = f"{prefix}{verb}{punct}"
        return utt.strip(), 100, 2, style
    dur = rng.randint(1, 8)
    dur_p = _format_duration_phrase(rng, dur, conversational=True)
    utt = f"{prefix}{verb} {dur_p}"
    return utt.strip(), 100, dur, style


def _sample_stop(rng: random.Random) -> Tuple[str, int, int, str]:
    style = rng.choices(["explicit", "implicit", "conversational"], weights=[0.40, 0.35, 0.25])[0]
    explicit_phrases = [
        "Stop.", "Stop now.", "Stop immediately.", "Full stop.",
        "Halt.", "Halt now.", "Halt all motion.", "Halt movement immediately.",
        "Emergency stop.", "Emergency halt.", "Stop right away.",
        "Cease movement.", "Cease all movement now.", "Stop the robot.",
        "Abort motion.", "Stop everything.",
    ]
    implicit_phrases = [
        "Freeze.", "Freeze right now.", "Freeze in place.", "Don't move.",
        "Do not move at all.", "Stand still.", "Brake now.", "Hit the brakes.",
        "Brake and stop.", "Hold your position.", "Stay right there.",
        "Stay put.", "Cancel current command.", "Cancel motion and wait.",
        "Kill the motors.", "Come to a complete halt.", "Hold still.",
    ]
    conv_cores = [
        "stop", "stop now", "stop right now", "stop moving",
        "stop moving please", "halt", "freeze", "hold on stop",
        "whoa stop", "wait stop moving", "brake please", "don't move",
        "stay still", "cancel movement", "stop it right now",
    ]

    if style == "explicit":
        base = rng.choice(explicit_phrases)
        if rng.random() < 0.35:
            base = rng.choice(["Robot, ", "Please ", "Immediately: "]) + base.lower()
            base = base[0].upper() + base[1:]
        return base, 0, 0, style

    if style == "implicit":
        base = rng.choice(implicit_phrases)
        if rng.random() < 0.35:
            base = rng.choice(["Please ", "Robot, ", "Hey, "]) + base.lower()
            base = base[0].upper() + base[1:]
        return base, 0, 0, style

    prefix = rng.choice(CONV_PREFIXES + ["whoa ", "wait ", "hold on ", ""])
    core = rng.choice(conv_cores)
    suffix = rng.choice(["", " please", " now", "!"])
    utt = f"{prefix}{core}{suffix}".strip()
    return re.sub(r"\s+", " ", utt), 0, 0, style


SAMPLERS = {
    "FWD": _sample_fwd,
    "BWD": _sample_bwd,
    "LEFT": lambda r: _sample_turn(r, "left"),
    "RIGHT": lambda r: _sample_turn(r, "right"),
    "RUN": _sample_run,
    "STOP": _sample_stop,
}


def generate_class_samples(
    action: str,
    count: int,
    rng: random.Random,
    forbidden_norm: Set[str],
) -> List[Dict[str, object]]:
    sampler = SAMPLERS[action]
    rows: List[Dict[str, object]] = []
    seen_local: Set[str] = set()
    attempts = 0
    max_attempts = count * 40

    while len(rows) < count and attempts < max_attempts:
        attempts += 1
        utt, intensity, dur, difficulty = sampler(rng)
        norm = _normalize_text(utt)
        if norm in forbidden_norm:
            continue
        # Allow controlled repetition only for STOP (which has fewer lexical degrees of freedom)
        if norm in seen_local and (action != "STOP" or attempts < count * 10):
            continue
        seen_local.add(norm)
        cmd = f"{action}|{intensity}|{dur}"
        rows.append(
            {
                "id": f"{action.lower()}_{len(rows)+1:04d}",
                "utterance": utt,
                "prompt": format_sft_prompt(utt),
                "expected_command": cmd,
                "action": action,
                "intensity": intensity,
                "duration": float(dur),
                "difficulty": difficulty,
            }
        )
    return rows


def main() -> int:
    script_dir = Path(__file__).resolve().parent
    default_eval = script_dir.parent / "sessao1_baseline" / "data" / "eval_commands.jsonl"
    default_out = script_dir / "data"

    parser = argparse.ArgumentParser(description="Generate zero-leakage SFT dataset for Session 2.")
    parser.add_argument("--eval-path", type=Path, default=default_eval)
    parser.add_argument("--output-dir", type=Path, default=default_out)
    parser.add_argument("--train-per-class", type=int, default=800)
    parser.add_argument("--val-per-class", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    heldout_norm = _load_heldout_normalized(args.eval_path)
    print(f"Loaded {len(heldout_norm)} held-out Session 1 test utterances to exclude.")

    train_rows: List[Dict[str, object]] = []
    val_rows: List[Dict[str, object]] = []

    for action in ("FWD", "BWD", "LEFT", "RIGHT", "RUN", "STOP"):
        total_needed = args.train_per_class + args.val_per_class
        cls_rows = generate_class_samples(
            action=action,
            count=total_needed,
            rng=rng,
            forbidden_norm=heldout_norm,
        )
        rng.shuffle(cls_rows)
        val_part = cls_rows[: args.val_per_class]
        train_part = cls_rows[args.val_per_class :]
        train_rows.extend(train_part)
        val_rows.extend(val_part)
        print(f"  {action:5s}: train={len(train_part)} | val={len(val_part)}")

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    # Verify zero leakage
    leak_train = sum(1 for r in train_rows if _normalize_text(str(r["utterance"])) in heldout_norm)
    leak_val = sum(1 for r in val_rows if _normalize_text(str(r["utterance"])) in heldout_norm)
    assert leak_train == 0 and leak_val == 0, f"Data leakage detected! train={leak_train}, val={leak_val}"

    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_file = args.output_dir / "train_commands.jsonl"
    val_file = args.output_dir / "val_commands.jsonl"

    for path, rows in ((train_file, train_rows), (val_file, val_rows)):
        with open(path, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Saved {len(train_rows)} train samples -> {train_file}")
    print(f"Saved {len(val_rows)} val samples   -> {val_file}")
    print("Leakage check against Session 1 eval_commands.jsonl: 0 overlaps (PASS).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
