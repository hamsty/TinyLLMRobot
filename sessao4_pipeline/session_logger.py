"""Persistent Session Logging, 3-Way Error Attribution (STT vs LLM), and Wildcard-X WAV Dataset Manager."""

from __future__ import annotations

import datetime as dt
import json
import re
import shutil
import statistics
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


S4_DIR = Path(__file__).resolve().parent
LOGS_ROOT = S4_DIR / "logs"
WAV_DATASET_DIR = S4_DIR / "wav_dataset"
WAV_CLIPS_DIR = WAV_DATASET_DIR / "clips"
WAV_MANIFEST_PATH = WAV_DATASET_DIR / "manifest.jsonl"

VALID_VERDICTS = ("correct", "error_llm", "error_stt", "unmarked")

_INTENSITY_HINT_RE = re.compile(
    r"(%|percent|por\s*cento|speed|power|intensity|slow|fast|quick|rapid|gentle|soft|hard|sharp|"
    r"slight|medium|moderate|full|max|half|little|devagar|lento|r[aá]pido|forte|leve|m[eé]di[oa])",
    re.IGNORECASE,
)
_TIME_HINT_RE = re.compile(
    r"(second|sec\b|moment|while|brief|short|segundo|instante|pouco|\b\d+\s*s\b|"
    r"\bfor\s+(?:a\s+|an\s+|one|two|three|four|five|six|seven|eight|nine|ten|\d+)\b|"
    r"\bpor\s+(?:um|uma|dois|duas|tr[eê]s|quatro|cinco|seis|sete|oito|nove|dez|\d+)\b)",
    re.IGNORECASE,
)


def now_iso() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


def format_expected_pattern(action: str, intensity: Any, duration: Any) -> str:
    """Format canonical expected pattern allowing 'X' wildcard in intensity and/or duration."""
    act = str(action).strip().upper()
    i_raw = str(intensity).strip().upper()
    d_raw = str(duration).strip().upper()

    if i_raw in ("X", "*", "ANY", ""):
        i_str = "X"
    else:
        i_str = str(max(0, min(100, int(float(i_raw)))))

    if d_raw in ("X", "*", "ANY", ""):
        d_str = "X"
    else:
        dv = max(0.0, float(d_raw))
        d_str = str(int(dv)) if dv.is_integer() else f"{dv:g}"

    return f"{act}|{i_str}|{d_str}"


def parse_expected_pattern(pattern: str) -> Optional[Tuple[str, str, str]]:
    """Parse '<ACTION>|<INT|X>|<TIME|X>' into normalized 3-tuple."""
    parts = [p.strip().upper() for p in str(pattern or "").split("|")]
    if len(parts) != 3 or parts[0] not in ("FWD", "BWD", "LEFT", "RIGHT", "RUN", "STOP"):
        return None
    return parts[0], parts[1], parts[2]


def match_command_with_wildcard(pred_canonical: Optional[str], expected_pattern: str) -> Tuple[bool, bool]:
    """
    Compare a predicted canonical command ('FWD|50|3') against an expected pattern
    that may contain 'X' wildcards ('FWD|X|3', 'LEFT|X|X', 'FWD|50|X').
    Returns (action_match, full_pattern_match).
    """
    exp = parse_expected_pattern(expected_pattern)
    if exp is None or not pred_canonical:
        return False, False
    p_parts = [p.strip().upper() for p in str(pred_canonical).split("|")]
    if len(p_parts) != 3:
        return False, False

    act_ok = (p_parts[0] == exp[0])
    if not act_ok:
        return False, False

    # Intensity check (X accepts any valid integer)
    if exp[1] == "X":
        int_ok = True
    else:
        try:
            int_ok = (int(float(p_parts[1])) == int(float(exp[1])))
        except ValueError:
            int_ok = False

    # Duration check (X accepts any valid duration)
    if exp[2] == "X":
        dur_ok = True
    else:
        try:
            dur_ok = abs(float(p_parts[2]) - float(exp[2])) < 1e-6
        except ValueError:
            dur_ok = False

    return True, (int_ok and dur_ok)


def suggest_wildcard_label(transcript: str, pred_canonical: Optional[str]) -> Tuple[str, str, str]:
    """
    Auto-suggest an expected label from a valid command + spoken transcript.
    Uses 'X' wildcard automatically when intensity or duration wasn't explicitly specified!
    """
    parsed = parse_expected_pattern(pred_canonical or "")
    if parsed is None:
        return "FWD", "X", "X"
    act, i_str, d_str = parsed
    if act == "STOP":
        return "STOP", "0", "0"

    txt = transcript or ""
    has_int = (act == "RUN") or bool(_INTENSITY_HINT_RE.search(txt))
    has_time = bool(_TIME_HINT_RE.search(txt))

    out_i = ("100" if act == "RUN" else i_str) if has_int else "X"
    out_d = d_str if has_time else "X"
    return act, out_i, out_d


class SessionLogger:
    """Stores every spoken/typed command, 3-way verdicts (correct/error_llm/error_stt), and mission outcomes."""

    def __init__(self, session_dir: Optional[Path] = None) -> None:
        if session_dir is None:
            stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
            session_dir = LOGS_ROOT / f"session_{stamp}"
        self.session_dir = session_dir
        self.audio_dir = self.session_dir / "recorded_audio"
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self.audio_dir.mkdir(parents=True, exist_ok=True)

        self.events_path = self.session_dir / "events.jsonl"
        self.missions_path = self.session_dir / "missions_summary.jsonl"
        self.report_path = self.session_dir / "session_report.md"

        self.events: List[Dict[str, Any]] = []
        self.missions: List[Dict[str, Any]] = []

    def next_audio_path(self, prefix: str = "cmd") -> Path:
        idx = len(self.events) + 1
        stamp = dt.datetime.now().strftime("%H%M%S")
        return self.audio_dir / f"{prefix}_{idx:04d}_{stamp}.wav"

    def log_event(self, record: Dict[str, Any]) -> int:
        event_id = len(self.events) + 1
        rec = {"event_id": event_id, "timestamp": now_iso(), **record}
        rec.setdefault("human_verdict", "unmarked")  # correct | error_llm | error_stt | unmarked
        self.events.append(rec)
        self._flush_events()
        self.write_summary_report()
        return event_id

    def get_event(self, event_id: int) -> Optional[Dict[str, Any]]:
        for ev in self.events:
            if ev["event_id"] == event_id:
                return ev
        return None

    def set_human_verdict(self, event_id: int, verdict: str) -> None:
        if verdict not in VALID_VERDICTS:
            verdict = "unmarked"
        for ev in self.events:
            if ev["event_id"] == event_id:
                ev["human_verdict"] = verdict
                break
        self._flush_events()
        self.write_summary_report()

    def update_event_fields(self, event_id: int, **kwargs: Any) -> None:
        for ev in self.events:
            if ev["event_id"] == event_id:
                ev.update(kwargs)
                break
        self._flush_events()
        self.write_summary_report()

    def log_mission_attempt(self, mission_record: Dict[str, Any]) -> None:
        rec = {"attempt_id": len(self.missions) + 1, "timestamp": now_iso(), **mission_record}
        self.missions.append(rec)
        self._flush_missions()
        self.write_summary_report()

    def _flush_events(self) -> None:
        lines = [json.dumps(e, ensure_ascii=False) for e in self.events]
        self.events_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    def _flush_missions(self) -> None:
        lines = [json.dumps(m, ensure_ascii=False) for m in self.missions]
        self.missions_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    def compute_live_stats(self) -> Dict[str, Any]:
        total = len(self.events)
        marked = [e for e in self.events if e.get("human_verdict") in ("correct", "error_llm", "error_stt")]
        correct = sum(1 for e in marked if e["human_verdict"] == "correct")
        err_llm = sum(1 for e in marked if e["human_verdict"] == "error_llm")
        err_stt = sum(1 for e in marked if e["human_verdict"] == "error_stt")
        llm_denom = correct + err_llm

        valid = sum(1 for e in self.events if e.get("strict_valid"))
        panics = sum(1 for e in self.events if e.get("panic_triggered"))
        stt_vals = [e["t_stt_ms"] for e in self.events if e.get("t_stt_ms", 0) > 0]
        hw_vals = [e["t_llm_hw_ms"] for e in self.events if e.get("t_llm_hw_ms", 0) > 0]
        react_vals = [e["t_reaction_total_ms"] for e in self.events if e.get("t_reaction_total_ms", 0) > 0]
        en_vals = [e["est_chip_energy_mj"] for e in self.events if e.get("est_chip_energy_mj", 0) > 0]
        goals_won = sum(1 for m in self.missions if m.get("goal_reached"))

        return {
            "total_commands": total,
            "strict_valid_rate": (valid / total) if total else 0.0,
            "marked_count": len(marked),
            "human_correct_count": correct,
            "error_llm_count": err_llm,
            "error_stt_count": err_stt,
            "human_accuracy": (correct / len(marked)) if marked else None,
            "llm_pure_accuracy": (correct / llm_denom) if llm_denom else None,
            "stt_error_rate": (err_stt / len(marked)) if marked else None,
            "llm_error_rate": (err_llm / len(marked)) if marked else None,
            "panic_count": panics,
            "avg_stt_ms": round(statistics.mean(stt_vals), 1) if stt_vals else 0.0,
            "avg_llm_hw_ms": round(statistics.mean(hw_vals), 1) if hw_vals else 0.0,
            "avg_reaction_ms": round(statistics.mean(react_vals), 1) if react_vals else 0.0,
            "total_energy_mj": round(sum(en_vals), 1),
            "missions_attempted": len(self.missions),
            "missions_won": goals_won,
        }

    def write_summary_report(self) -> None:
        st = self.compute_live_stats()
        ev_by_id = {e["event_id"]: e for e in self.events}

        # Dynamically refresh mission verdict counts if user marked verdicts after finishing a mission
        changed_missions = False
        for m in self.missions:
            eids = m.get("event_ids")
            if eids is not None:
                sub = [ev_by_id[eid] for eid in eids if eid in ev_by_id]
                m["human_correct"] = sum(1 for e in sub if e.get("human_verdict") == "correct")
                m["error_llm"] = sum(1 for e in sub if e.get("human_verdict") == "error_llm")
                m["error_stt"] = sum(1 for e in sub if e.get("human_verdict") == "error_stt")
                changed_missions = True
        if changed_missions:
            self._flush_missions()

        h_acc = f"{st['human_accuracy']:.1%} ({st['human_correct_count']}/{st['marked_count']})" if st["human_accuracy"] is not None else "N/A"
        llm_acc = f"{st['llm_pure_accuracy']:.1%} ({st['human_correct_count']}/{st['human_correct_count'] + st['error_llm_count']})" if st["llm_pure_accuracy"] is not None else "N/A"
        stt_err = f"{st['stt_error_rate']:.1%} ({st['error_stt_count']})" if st["stt_error_rate"] is not None else "N/A"
        llm_err = f"{st['llm_error_rate']:.1%} ({st['error_llm_count']})" if st["llm_error_rate"] is not None else "N/A"

        lines = [
            "# Sessão 4 — Relatório da Sessão Interativa (Capivara Robô)",
            "",
            f"- **Diretório:** `{self.session_dir}`",
            f"- **Total de comandos executados:** `{st['total_commands']}`",
            f"- **Taxa de sintaxe válida (`<ACTION>|<INT>|<TIME>`):** `{st['strict_valid_rate']:.1%}`",
            f"- **Acurácia Fim-a-Fim (Voz → Ação):** `{h_acc}`",
            f"- **Acurácia Pura da Tiny-LLM (descontando erros de STT):** **`{llm_acc}`**",
            f"- **Atribuição de Erros:** `Erro STT = {stt_err}` | `Erro LLM = {llm_err}`",
            f"- **Missões concluídas (objetivo atingido):** `{st['missions_won']} / {st['missions_attempted']}`",
            f"- **Latência média STT:** `{st['avg_stt_ms']:.1f} ms` | **LLM HW:** `{st['avg_llm_hw_ms']:.1f} ms` | **Reação total:** `{st['avg_reaction_ms']:.1f} ms`",
            f"- **Energia acumulada chip FPGA:** `{st['total_energy_mj']:.1f} mJ` | **Acionamentos de Pânico (`KEY[1]`):** `{st['panic_count']}`",
            "",
            "## Registro de Comandos",
            "",
            "| # | Missão | Modo | Backend/Prec | Texto Falado (STT) | Comando | Rótulo Esperado | Veredito | STT (ms) | LLM HW (ms) | Reação (ms) |",
            "|---:|---|---|---|---|---|---|---|---:|---:|---:|",
        ]
        for e in self.events:
            lines.append(
                f"| {e['event_id']} | `{e.get('mission_id','')}` | `{e.get('capture_mode','manual')}` | "
                f"`{e.get('backend','')}/{e.get('precision','')}` | {e.get('spoken_transcript','')} | "
                f"`{e.get('parsed_command') or e.get('raw_llm_output','')}` | `{e.get('expected_command') or '—'}` | "
                f"`{e.get('human_verdict','unmarked')}` | {e.get('t_stt_ms',0):.1f} | "
                f"{e.get('t_llm_hw_ms',0):.1f} | {e.get('t_reaction_total_ms',0):.1f} |"
            )

        if self.missions:
            lines += [
                "",
                "## Resumo das Missões",
                "",
                "| Tentativa | Missão | Objetivo? | Tempo (s) | Comandos | Colisões | Corretos | Erro LLM | Erro STT | Reação Média (ms) |",
                "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
            for m in self.missions:
                won = "SIM" if m.get("goal_reached") else "NÃO"
                lines.append(
                    f"| {m['attempt_id']} | `{m['mission_id']}` | **{won}** | {m.get('elapsed_s',0):.1f} | "
                    f"{m.get('total_commands',0)} | {m.get('collisions',0)} | {m.get('human_correct',0)} | "
                    f"{m.get('error_llm',0)} | {m.get('error_stt',0)} | {m.get('avg_reaction_ms',0):.1f} |"
                )

        self.report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


class WavDatasetManager:
    """Manages the curated labeled WAV dataset (supporting 'X' wildcards) for reproducible benchmarks."""

    def __init__(self, manifest_path: Path = WAV_MANIFEST_PATH) -> None:
        self.manifest_path = manifest_path
        self.clips_dir = manifest_path.parent / "clips"
        self.clips_dir.mkdir(parents=True, exist_ok=True)
        self.items: List[Dict[str, Any]] = []
        self.load()

    def load(self) -> List[Dict[str, Any]]:
        self.items = []
        if self.manifest_path.exists():
            for line in self.manifest_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line:
                    self.items.append(json.loads(line))
        return self.items

    def _save(self) -> None:
        lines = [json.dumps(it, ensure_ascii=False) for it in self.items]
        self.manifest_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    def next_clip_id(self, action: str) -> str:
        prefix = action.lower()
        existing = {str(it.get("id", "")) for it in self.items}
        idx = 1
        while f"{prefix}_{idx:03d}" in existing:
            idx += 1
        return f"{prefix}_{idx:03d}"

    def upsert_from_wav(
        self,
        source_wav: Path,
        expected_action: str,
        expected_intensity: Any,
        expected_duration: Any,
        language: str = "en",
        category: str = "clean",
        spoken_text_ref: str = "",
        duration_s: float = 0.0,
        existing_clip_id: Optional[str] = None,
        source_verdict: str = "correct",
    ) -> Dict[str, Any]:
        """Save a new labeled WAV clip or update an existing one (supports 'X' wildcard!)."""
        exp_cmd = format_expected_pattern(expected_action, expected_intensity, expected_duration)
        act, i_str, d_str = parse_expected_pattern(exp_cmd) or ("FWD", "X", "X")

        if existing_clip_id:
            for it in self.items:
                if it["id"] == existing_clip_id:
                    it["expected_action"] = act
                    it["expected_intensity"] = i_str
                    it["expected_duration"] = d_str
                    it["expected_command"] = exp_cmd
                    it["language"] = language
                    it["category"] = category
                    it["spoken_text_ref"] = spoken_text_ref.strip()
                    it["source_verdict"] = source_verdict
                    self._save()
                    return it

        clip_id = self.next_clip_id(act)
        dst = self.clips_dir / f"{clip_id}.wav"
        shutil.copy2(source_wav, dst)
        rel_wav = str(dst.relative_to(self.manifest_path.parent)).replace("\\", "/")
        item = {
            "id": clip_id,
            "wav_rel_path": rel_wav,
            "language": language,
            "category": category,
            "spoken_text_ref": spoken_text_ref.strip(),
            "expected_action": act,
            "expected_intensity": i_str,
            "expected_duration": d_str,
            "expected_command": exp_cmd,
            "duration_s": round(duration_s, 3),
            "source_verdict": source_verdict,
            "recorded_at": now_iso(),
        }
        self.items.append(item)
        self._save()
        return item

    def resolve_wav_path(self, item: Dict[str, Any]) -> Path:
        return self.manifest_path.parent / item["wav_rel_path"]
