"""
Capybara Robot Studio — Sessão 4 (INF791-PLN / UFV)
Interface unificada de tela única com:
  - Simulador 2D da Capivara Robô com 6 Missões + Fila de Comandos em Série + Pânico KEY[1]
  - Escuta Contínua com Auto-VAD (detecta fala + pausas automaticamente) OU gravação manual (F2)
  - Atribuição de Erros em 3 classes: Correto | Erro LLM | Erro STT
  - Auto-rotulagem inline na tela principal com suporte a Wildcard 'X' (ex.: FWD|X|3, LEFT|X|X)
  - Benchmark WAV reproduzível em 1 clique sobre todos os áudios rotulados
"""

from __future__ import annotations

import argparse
import datetime as dt
import math
import queue
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any, Dict, Optional

import numpy as np
from PIL import Image, ImageDraw, ImageTk

from llm_backends import LLMInferenceResult, UnifiedLLMBackend
from missions import ARENA_H, ARENA_W, MISSIONS, PX_PER_M, RobotSimState
from session_logger import (
    S4_DIR,
    SessionLogger,
    WavDatasetManager,
    format_expected_pattern,
    match_command_with_wildcard,
    parse_expected_pattern,
    suggest_wildcard_label,
)
from stt_engine import (
    AudioRecorder,
    ContinuousSpeechListener,
    FasterWhisperSTT,
    list_input_devices,
    play_wav_async,
    save_wav_int16,
)

ASSETS_DIR = S4_DIR / "assets"
SPRITE_PATH = ASSETS_DIR / "capybara_robot.png"

BG_DARK = "#12161F"
BG_PANEL = "#1B212E"
BG_CARD = "#232B3B"
FG_MAIN = "#E8EEF7"
FG_DIM = "#98A6BD"
ACCENT_CYAN = "#38BDF8"
ACCENT_GREEN = "#22C55E"
ACCENT_RED = "#EF4444"
ACCENT_ORANGE = "#F97316"
ACCENT_GOLD = "#F59E0B"
ACCENT_PURPLE = "#A855F7"


class CapybaraStudioApp:
    def __init__(self, root: tk.Tk, args: argparse.Namespace) -> None:
        self.root = root
        self.root.title("Capivara Robô Studio — Sessão 4 (Auto-VAD + STT + Tiny-LLM DE10-Lite v3)")
        self.root.geometry("1380x840")
        self.root.minsize(1260, 750)
        self.root.configure(bg=BG_DARK)

        self.args = args
        self.logger = SessionLogger()
        self.wav_mgr = WavDatasetManager()
        self.llm = UnifiedLLMBackend()
        self.stt = FasterWhisperSTT(model_size=args.whisper_model, device="cpu", compute_type="int8")

        self.recorder = AudioRecorder(level_callback=self._on_manual_mic_level)
        self.vad_listener = ContinuousSpeechListener(
            on_utterance=self._on_vad_utterance,
            level_callback=self._on_vad_mic_level,
            rms_threshold=0.022,
            pause_s=0.85,
        )

        # Sequential inference worker queue (enables serial hands-free command streaming!)
        self._infer_queue: "queue.Queue[Dict[str, Any]]" = queue.Queue()
        self._stop_worker = False
        self._worker_busy = False
        self._bench_running = False
        self._connecting = False

        self.sim = RobotSimState(MISSIONS[0])
        self.mission_event_ids: list[int] = []
        self.selected_event_id: Optional[int] = None

        self._last_frame_t = time.perf_counter()
        self._pulse_phase = 0.0
        self._last_panic_poll_t = 0.0

        self._sprite_base = self._load_capybara_sprite()
        self._sprite_cache: Dict[int, ImageTk.PhotoImage] = {}
        self._sprite_photo_ref: Optional[ImageTk.PhotoImage] = None

        self._setup_style()
        self._build_ui()
        self._refresh_mission_hud()
        self._refresh_wav_count_btn()

        self.root.bind("<F2>", lambda _e: self._toggle_manual_record())
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        # Start dedicated serial STT+LLM inference worker thread
        threading.Thread(target=self._inference_worker_loop, daemon=True).start()

        if args.autoconnect:
            self.root.after(300, self._connect_backend)

        self._tick_loop()

    def _load_capybara_sprite(self) -> Image.Image:
        if SPRITE_PATH.exists():
            return Image.open(SPRITE_PATH).convert("RGBA").resize((74, 74), Image.Resampling.LANCZOS)
        img = Image.new("RGBA", (74, 74), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        d.rounded_rectangle((12, 16, 62, 58), radius=16, fill="#9C6644", outline="#222", width=3)
        d.ellipse((46, 22, 56, 32), fill="#38BDF8")
        d.ellipse((46, 42, 56, 52), fill="#38BDF8")
        return img

    def _get_rotated_sprite(self, angle_deg: float) -> ImageTk.PhotoImage:
        key = int(round(angle_deg / 2.0) * 2) % 360
        if key not in self._sprite_cache:
            rot = self._sprite_base.rotate(-key, resample=Image.Resampling.BICUBIC, expand=True)
            self._sprite_cache[key] = ImageTk.PhotoImage(rot)
        return self._sprite_cache[key]

    def _setup_style(self) -> None:
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure("Treeview", background=BG_CARD, fieldbackground=BG_CARD, foreground=FG_MAIN, rowheight=23, font=("Consolas", 8))
        style.configure("Treeview.Heading", background=BG_PANEL, foreground=ACCENT_CYAN, font=("Segoe UI", 8, "bold"))
        style.map("Treeview", background=[("selected", "#2E3B52")])

    def _build_ui(self) -> None:
        # ---- Bar 1: Backend / Quantization / STT Language ----
        top = tk.Frame(self.root, bg=BG_PANEL, padx=10, pady=6)
        top.pack(fill=tk.X)

        tk.Label(top, text="Backend:", bg=BG_PANEL, fg=FG_DIM, font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT)
        self.var_backend = tk.StringVar(value=self.args.backend)
        ttk.Combobox(top, textvariable=self.var_backend, values=["fpga_de10", "pytorch_cpu", "pytorch_gpu"], width=11, state="readonly").pack(side=tk.LEFT, padx=(4, 8))

        tk.Label(top, text="Porta:", bg=BG_PANEL, fg=FG_DIM, font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT)
        self.var_port = tk.StringVar(value=self.args.port)
        tk.Entry(top, textvariable=self.var_port, width=6, bg=BG_CARD, fg=FG_MAIN, insertbackground=FG_MAIN, relief=tk.FLAT).pack(side=tk.LEFT, padx=(4, 8))

        tk.Label(top, text="Quantização:", bg=BG_PANEL, fg=FG_DIM, font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT)
        self.var_prec = tk.StringVar(value=self.args.precision)
        ttk.Combobox(top, textvariable=self.var_prec, values=["int8", "int4", "fixed_q4_12", "fixed_q8_8", "fp16", "fp32"], width=10, state="readonly").pack(side=tk.LEFT, padx=(4, 6))

        self.var_head = tk.StringVar(value=self.args.head_mode)
        ttk.Combobox(top, textvariable=self.var_head, values=["pruned", "full"], width=7, state="readonly").pack(side=tk.LEFT, padx=(0, 6))

        self.var_upload = tk.BooleanVar(value=self.args.upload_weights)
        tk.Checkbutton(top, text="Subir pesos", variable=self.var_upload, bg=BG_PANEL, fg=FG_MAIN, selectcolor=BG_CARD, activebackground=BG_PANEL, activeforeground=FG_MAIN).pack(side=tk.LEFT, padx=(0, 6))

        self.btn_connect = tk.Button(top, text="Conectar", command=self._connect_backend, bg=ACCENT_CYAN, fg="#0B1120", font=("Segoe UI", 9, "bold"), relief=tk.FLAT, padx=10, pady=2, cursor="hand2")
        self.btn_connect.pack(side=tk.LEFT, padx=(0, 12))

        tk.Label(top, text="Idioma:", bg=BG_PANEL, fg=FG_DIM, font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT)
        self.var_lang_mode = tk.StringVar(value="EN (Inglês)")
        ttk.Combobox(top, textvariable=self.var_lang_mode, values=["EN (Inglês)", "PT -> EN (Traduzir)", "PT (Direto OOD)", "Auto"], width=17, state="readonly").pack(side=tk.LEFT, padx=(4, 6))

        tk.Label(top, text="Whisper:", bg=BG_PANEL, fg=FG_DIM, font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT)
        self.var_whisper_model = tk.StringVar(value=self.args.whisper_model)
        ttk.Combobox(top, textvariable=self.var_whisper_model, values=["tiny", "base", "small"], width=6, state="readonly").pack(side=tk.LEFT, padx=(4, 8))

        self.lbl_conn_status = tk.Label(top, text="Desconectado", bg=BG_PANEL, fg=ACCENT_GOLD, font=("Segoe UI", 9, "bold"))
        self.lbl_conn_status.pack(side=tk.RIGHT, padx=4)

        # ---- Bar 2: Microphone Selector + WAV Benchmark Button ----
        mic_bar = tk.Frame(self.root, bg="#161C27", padx=10, pady=5)
        mic_bar.pack(fill=tk.X)

        tk.Label(mic_bar, text="Microfone:", bg="#161C27", fg=ACCENT_CYAN, font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT)
        self._mic_map: Dict[str, Optional[int]] = {}
        self.var_mic = tk.StringVar(value="")
        self.cb_mic = ttk.Combobox(mic_bar, textvariable=self.var_mic, width=50, state="readonly")
        self.cb_mic.pack(side=tk.LEFT, padx=(6, 6))
        self.cb_mic.bind("<<ComboboxSelected>>", self._on_mic_selected)

        tk.Button(mic_bar, text="Atualizar", command=self._refresh_mic_list, bg=BG_CARD, fg=FG_MAIN, font=("Segoe UI", 8), relief=tk.FLAT, padx=8, pady=2, cursor="hand2").pack(side=tk.LEFT, padx=(0, 10))

        self.btn_wav_bench = tk.Button(mic_bar, text="Rodar Benchmark WAV (0)", command=self._run_wav_dataset_benchmark, bg=ACCENT_PURPLE, fg="white", font=("Segoe UI", 8, "bold"), relief=tk.FLAT, padx=10, pady=2, cursor="hand2")
        self.btn_wav_bench.pack(side=tk.RIGHT, padx=(6, 0))
        self.lbl_bench_status = tk.Label(mic_bar, text="", bg="#161C27", fg=ACCENT_GOLD, font=("Consolas", 8))
        self.lbl_bench_status.pack(side=tk.RIGHT, padx=6)

        self._refresh_mic_list()

        # ---- Main Single-Page Workspace ----
        main = tk.Frame(self.root, bg=BG_DARK)
        main.pack(fill=tk.BOTH, expand=True, padx=8, pady=6)

        # LEFT COLUMN: 2D Capybara Arena + Missions
        left = tk.Frame(main, bg=BG_DARK)
        left.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 8))

        mbar = tk.Frame(left, bg=BG_PANEL, padx=10, pady=6)
        mbar.pack(fill=tk.X, pady=(0, 6))
        tk.Label(mbar, text="Missão:", bg=BG_PANEL, fg=FG_DIM, font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT)
        self.var_mission = tk.StringVar(value=MISSIONS[0].title)
        m_combo = ttk.Combobox(mbar, textvariable=self.var_mission, values=[m.title for m in MISSIONS], width=31, state="readonly")
        m_combo.pack(side=tk.LEFT, padx=(6, 8))
        m_combo.bind("<<ComboboxSelected>>", self._on_mission_selected)

        tk.Button(mbar, text="Reiniciar", command=self._reset_current_mission, bg=BG_CARD, fg=FG_MAIN, relief=tk.FLAT, padx=9, pady=2, cursor="hand2").pack(side=tk.LEFT, padx=3)
        tk.Button(mbar, text="Salvar Tentativa", command=self._save_mission_attempt_manual, bg="#2C3E50", fg=FG_MAIN, relief=tk.FLAT, padx=9, pady=2, cursor="hand2").pack(side=tk.LEFT, padx=3)
        tk.Button(mbar, text="STOP", command=self._emergency_stop_sim, bg=ACCENT_RED, fg="white", font=("Segoe UI", 9, "bold"), relief=tk.FLAT, padx=12, pady=2, cursor="hand2").pack(side=tk.RIGHT)

        self.canvas = tk.Canvas(left, width=int(ARENA_W), height=int(ARENA_H), bg="#18221A", highlightthickness=2, highlightbackground="#334155")
        self.canvas.pack()

        hud = tk.Frame(left, bg=BG_PANEL, padx=10, pady=7)
        hud.pack(fill=tk.X, pady=(6, 0))
        self.lbl_mission_desc = tk.Label(hud, text="", bg=BG_PANEL, fg=FG_MAIN, font=("Segoe UI", 9, "bold"), anchor="w")
        self.lbl_mission_desc.pack(fill=tk.X)
        self.lbl_mission_hint = tk.Label(hud, text="", bg=BG_PANEL, fg=FG_DIM, font=("Segoe UI", 8), anchor="w")
        self.lbl_mission_hint.pack(fill=tk.X, pady=(1, 3))
        self.lbl_hud_stats = tk.Label(hud, text="", bg=BG_PANEL, fg=ACCENT_CYAN, font=("Consolas", 9, "bold"), anchor="w")
        self.lbl_hud_stats.pack(fill=tk.X)

        # RIGHT COLUMN: Voice (Manual + Auto-VAD) + Verdict/Labeling + History
        right = tk.Frame(main, bg=BG_DARK)
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        # --- Card 1: Voice Capture (Manual + Continuous Auto-VAD) & Text ---
        c_in = tk.Frame(right, bg=BG_PANEL, padx=10, pady=8)
        c_in.pack(fill=tk.X, pady=(0, 6))

        hdr_v = tk.Frame(c_in, bg=BG_PANEL)
        hdr_v.pack(fill=tk.X)
        tk.Label(hdr_v, text="CAPTURA DE VOZ (Manual F2 ou Contínua Auto-VAD)", bg=BG_PANEL, fg=ACCENT_CYAN, font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT)
        self.lbl_vad_state = tk.Label(hdr_v, text="Manual", bg=BG_PANEL, fg=FG_DIM, font=("Consolas", 8, "bold"))
        self.lbl_vad_state.pack(side=tk.RIGHT)

        vrow = tk.Frame(c_in, bg=BG_PANEL)
        vrow.pack(fill=tk.X, pady=(5, 4))
        self.btn_rec_manual = tk.Button(vrow, text="Gravar 1 Comando (F2)", command=self._toggle_manual_record, bg=ACCENT_GREEN, fg="#052E16", font=("Segoe UI", 9, "bold"), relief=tk.FLAT, pady=7, cursor="hand2")
        self.btn_rec_manual.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 5))

        self.btn_vad = tk.Button(vrow, text="Escuta Contínua (Auto-VAD)", command=self._toggle_vad_mode, bg=ACCENT_CYAN, fg="#0B1120", font=("Segoe UI", 9, "bold"), relief=tk.FLAT, pady=7, cursor="hand2")
        self.btn_vad.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 5))

        tk.Button(vrow, text="WAV...", command=self._run_wav_file_on_sim, bg=BG_CARD, fg=FG_MAIN, font=("Segoe UI", 9), relief=tk.FLAT, padx=8, pady=7, cursor="hand2").pack(side=tk.RIGHT)

        # Mic volume bar + VAD sliders (threshold & pause duration)
        self.pb_mic = ttk.Progressbar(c_in, orient=tk.HORIZONTAL, mode="determinate", maximum=100)
        self.pb_mic.pack(fill=tk.X, pady=(1, 4))

        vad_cfg = tk.Frame(c_in, bg=BG_PANEL)
        vad_cfg.pack(fill=tk.X, pady=(0, 5))
        tk.Label(vad_cfg, text="Limiar Voz:", bg=BG_PANEL, fg=FG_DIM, font=("Segoe UI", 8)).pack(side=tk.LEFT)
        self.var_vad_thr = tk.DoubleVar(value=0.022)
        tk.Scale(vad_cfg, variable=self.var_vad_thr, from_=0.005, to=0.100, resolution=0.003, orient=tk.HORIZONTAL, length=110, showvalue=True, bg=BG_PANEL, fg=FG_MAIN, highlightthickness=0, troughcolor=BG_CARD, command=lambda _v: self._apply_vad_params()).pack(side=tk.LEFT, padx=(2, 10))

        tk.Label(vad_cfg, text="Pausa (s):", bg=BG_PANEL, fg=FG_DIM, font=("Segoe UI", 8)).pack(side=tk.LEFT)
        self.var_vad_pause = tk.DoubleVar(value=0.85)
        tk.Scale(vad_cfg, variable=self.var_vad_pause, from_=0.45, to=2.0, resolution=0.05, orient=tk.HORIZONTAL, length=100, showvalue=True, bg=BG_PANEL, fg=FG_MAIN, highlightthickness=0, troughcolor=BG_CARD, command=lambda _v: self._apply_vad_params()).pack(side=tk.LEFT, padx=(2, 8))

        self.var_queue_motion = tk.BooleanVar(value=True)
        tk.Checkbutton(vad_cfg, text="Enfileirar série", variable=self.var_queue_motion, bg=BG_PANEL, fg=FG_MAIN, selectcolor=BG_CARD, activebackground=BG_PANEL, activeforeground=FG_MAIN, font=("Segoe UI", 8)).pack(side=tk.RIGHT)

        trow = tk.Frame(c_in, bg=BG_PANEL)
        trow.pack(fill=tk.X)
        self.var_text_cmd = tk.StringVar()
        ent = tk.Entry(trow, textvariable=self.var_text_cmd, bg=BG_CARD, fg=FG_MAIN, insertbackground=FG_MAIN, font=("Segoe UI", 9), relief=tk.FLAT)
        ent.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=4, padx=(0, 6))
        ent.bind("<Return>", lambda _e: self._send_text_command())
        tk.Button(trow, text="Enviar Texto", command=self._send_text_command, bg=BG_CARD, fg=ACCENT_CYAN, font=("Segoe UI", 8, "bold"), relief=tk.FLAT, padx=10, pady=4, cursor="hand2").pack(side=tk.RIGHT)

        # --- Card 2: Telemetry + 3-Way Verdict + Inline Wildcard-X Labeler ---
        c_tel = tk.Frame(right, bg=BG_PANEL, padx=10, pady=8)
        c_tel.pack(fill=tk.X, pady=(0, 6))

        tk.Label(c_tel, text="AVALIAÇÃO DO COMANDO & ROTULAGEM INLINE (Wildcard X)", bg=BG_PANEL, fg=ACCENT_CYAN, font=("Segoe UI", 9, "bold")).pack(anchor="w")

        self.lbl_tel_spoken = tk.Label(c_tel, text="Falado (STT): —", bg=BG_PANEL, fg=FG_MAIN, font=("Segoe UI", 9), anchor="w", wraplength=500, justify=tk.LEFT)
        self.lbl_tel_spoken.pack(fill=tk.X, pady=(3, 1))
        self.lbl_tel_cmd = tk.Label(c_tel, text="Comando Resultante: —", bg=BG_PANEL, fg=ACCENT_GOLD, font=("Consolas", 10, "bold"), anchor="w")
        self.lbl_tel_cmd.pack(fill=tk.X, pady=(0, 2))
        self.lbl_tel_times = tk.Label(c_tel, text="STT: 0 ms | LLM HW: 0 ms | Reação: 0 ms | Energia: 0 mJ", bg=BG_PANEL, fg=FG_DIM, font=("Consolas", 8), anchor="w")
        self.lbl_tel_times.pack(fill=tk.X, pady=(0, 6))

        # 3-Way Verdict Row
        vbtn_row = tk.Frame(c_tel, bg=BG_PANEL)
        vbtn_row.pack(fill=tk.X, pady=(0, 6))
        tk.Button(vbtn_row, text="Correto", command=lambda: self._mark_verdict("correct"), bg=ACCENT_GREEN, fg="#052E16", font=("Segoe UI", 9, "bold"), relief=tk.FLAT, padx=12, pady=4, cursor="hand2").pack(side=tk.LEFT, padx=(0, 5))
        tk.Button(vbtn_row, text="Erro LLM", command=lambda: self._mark_verdict("error_llm"), bg=ACCENT_RED, fg="white", font=("Segoe UI", 9, "bold"), relief=tk.FLAT, padx=12, pady=4, cursor="hand2").pack(side=tk.LEFT, padx=(0, 5))
        tk.Button(vbtn_row, text="Erro STT", command=lambda: self._mark_verdict("error_stt"), bg=ACCENT_ORANGE, fg="#1C0F00", font=("Segoe UI", 9, "bold"), relief=tk.FLAT, padx=12, pady=4, cursor="hand2").pack(side=tk.LEFT, padx=(0, 6))

        tk.Button(vbtn_row, text="Ouvir", command=self._play_selected_event_audio, bg=BG_CARD, fg=FG_MAIN, font=("Segoe UI", 8, "bold"), relief=tk.FLAT, padx=8, pady=4, cursor="hand2").pack(side=tk.RIGHT)

        # Inline Expected Label Builder (supports 'X' in Intensity & Time!)
        lbl_row = tk.Frame(c_tel, bg=BG_CARD, padx=8, pady=6)
        lbl_row.pack(fill=tk.X)

        tk.Label(lbl_row, text="Rótulo:", bg=BG_CARD, fg=ACCENT_GOLD, font=("Segoe UI", 8, "bold")).pack(side=tk.LEFT)
        self.var_lbl_act = tk.StringVar(value="FWD")
        ttk.Combobox(lbl_row, textvariable=self.var_lbl_act, values=["FWD", "BWD", "LEFT", "RIGHT", "RUN", "STOP"], width=6, state="readonly").pack(side=tk.LEFT, padx=(4, 4))

        tk.Label(lbl_row, text="Int:", bg=BG_CARD, fg=FG_DIM, font=("Segoe UI", 8)).pack(side=tk.LEFT)
        self.var_lbl_int = tk.StringVar(value="X")
        tk.Entry(lbl_row, textvariable=self.var_lbl_int, width=4, bg=BG_PANEL, fg=FG_MAIN, insertbackground=FG_MAIN, font=("Consolas", 9, "bold"), relief=tk.FLAT, justify=tk.CENTER).pack(side=tk.LEFT, padx=2)
        tk.Button(lbl_row, text="X", command=lambda: self.var_lbl_int.set("X"), bg="#334155", fg=ACCENT_GOLD, font=("Consolas", 8, "bold"), relief=tk.FLAT, padx=4, cursor="hand2").pack(side=tk.LEFT, padx=(0, 5))

        tk.Label(lbl_row, text="Tempo:", bg=BG_CARD, fg=FG_DIM, font=("Segoe UI", 8)).pack(side=tk.LEFT)
        self.var_lbl_dur = tk.StringVar(value="X")
        tk.Entry(lbl_row, textvariable=self.var_lbl_dur, width=4, bg=BG_PANEL, fg=FG_MAIN, insertbackground=FG_MAIN, font=("Consolas", 9, "bold"), relief=tk.FLAT, justify=tk.CENTER).pack(side=tk.LEFT, padx=2)
        tk.Button(lbl_row, text="X", command=lambda: self.var_lbl_dur.set("X"), bg="#334155", fg=ACCENT_GOLD, font=("Consolas", 8, "bold"), relief=tk.FLAT, padx=4, cursor="hand2").pack(side=tk.LEFT, padx=(0, 6))

        self.var_lbl_cat = tk.StringVar(value="clean")
        ttk.Combobox(lbl_row, textvariable=self.var_lbl_cat, values=["clean", "paraphrase", "noisy", "ood", "pt"], width=9, state="readonly").pack(side=tk.LEFT, padx=(0, 6))

        tk.Button(lbl_row, text="Salvar WAV", command=self._save_selected_event_wav_label, bg=ACCENT_PURPLE, fg="white", font=("Segoe UI", 8, "bold"), relief=tk.FLAT, padx=8, pady=2, cursor="hand2").pack(side=tk.RIGHT)

        opt_row = tk.Frame(c_tel, bg=BG_PANEL)
        opt_row.pack(fill=tk.X, pady=(4, 0))
        self.var_autosave_wav = tk.BooleanVar(value=True)
        tk.Checkbutton(opt_row, text="Auto-rotular e salvar WAV ao clicar 'Correto' (usa X se sem int/tempo)", variable=self.var_autosave_wav, bg=BG_PANEL, fg=FG_DIM, selectcolor=BG_CARD, activebackground=BG_PANEL, activeforeground=FG_MAIN, font=("Segoe UI", 8)).pack(side=tk.LEFT)

        # --- Card 3: Live Session History + Separate Accuracy Stats ---
        c_log = tk.Frame(right, bg=BG_PANEL, padx=10, pady=7)
        c_log.pack(fill=tk.BOTH, expand=True)

        self.lbl_session_stats = tk.Label(c_log, text="Acurácia: — | LLM Pura: — | Erro STT: 0 | Erro LLM: 0", bg=BG_PANEL, fg=ACCENT_GREEN, font=("Consolas", 8, "bold"), anchor="w")
        self.lbl_session_stats.pack(fill=tk.X, pady=(0, 4))

        cols = ("id", "spoken", "cmd", "exp", "verdict", "stt", "llm")
        self.tree_events = ttk.Treeview(c_log, columns=cols, show="headings", height=11)
        for cid, txt, w in [
            ("id", "#", 28),
            ("spoken", "Texto Falado (STT)", 155),
            ("cmd", "Obtido", 78),
            ("exp", "Rótulo", 74),
            ("verdict", "Veredito", 66),
            ("stt", "STT", 44),
            ("llm", "LLM", 42),
        ]:
            self.tree_events.heading(cid, text=txt)
            self.tree_events.column(cid, width=w, anchor="center" if cid != "spoken" else "w")
        sb = ttk.Scrollbar(c_log, orient=tk.VERTICAL, command=self.tree_events.yview)
        self.tree_events.configure(yscrollcommand=sb.set)
        self.tree_events.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb.pack(side=tk.RIGHT, fill=tk.Y)
        self.tree_events.bind("<<TreeviewSelect>>", self._on_event_row_select)

        tk.Label(right, text=f"Logs: {self.logger.session_dir}", bg=BG_DARK, fg=FG_DIM, font=("Consolas", 7), anchor="w").pack(fill=tk.X, pady=(3, 0))

    # =========================================================================
    # MICROPHONE & BACKEND CONNECTION
    # =========================================================================
    def _refresh_mic_list(self) -> None:
        devs = list_input_devices()
        self._mic_map = {"Padrão do Sistema (Auto)": None}
        labels = ["Padrão do Sistema (Auto)"]
        default_pick = labels[0]
        for dev_id, label, _sr in devs:
            self._mic_map[label] = dev_id
            labels.append(label)
            if " *" in label and default_pick == labels[0]:
                default_pick = label
        self.cb_mic.configure(values=labels)
        cur = self.var_mic.get()
        self.var_mic.set(cur if cur in self._mic_map else default_pick)
        self._on_mic_selected()

    def _on_mic_selected(self, _evt=None) -> None:
        dev_id = self._mic_map.get(self.var_mic.get(), None)
        was_vad = self.vad_listener.is_running
        if was_vad:
            self.vad_listener.stop()
        self.recorder.set_device(dev_id)
        self.vad_listener.set_device(dev_id)
        if was_vad:
            try:
                self.vad_listener.start()
            except Exception as exc:
                self._stop_vad_ui()
                messagebox.showerror("Erro Microfone", str(exc))

    def _apply_vad_params(self) -> None:
        self.vad_listener.update_params(
            rms_threshold=self.var_vad_thr.get(),
            pause_s=self.var_vad_pause.get(),
        )

    def _get_stt_lang_task(self) -> tuple[str, str]:
        mode = self.var_lang_mode.get()
        if mode.startswith("EN"):
            return "en", "transcribe"
        if "Traduzir" in mode:
            return "pt", "translate"
        if "Direto" in mode:
            return "pt", "transcribe"
        return "auto", "transcribe"

    def _connect_backend(self) -> None:
        self._connecting = True
        self.btn_connect.configure(state=tk.DISABLED, text="Conectando...")
        self.lbl_conn_status.configure(text="Inicializando...", fg=ACCENT_GOLD)

        backend = self.var_backend.get()
        prec = self.var_prec.get()
        head = self.var_head.get()
        port = self.var_port.get().strip()
        upload = self.var_upload.get()

        def _worker():
            try:
                msg = self.llm.connect(
                    backend_kind=backend,
                    precision=prec,
                    head_mode=head,
                    port=port,
                    baud=2000000,
                    upload_weights=upload,
                    status_cb=lambda s: self.root.after(0, lambda m=s: self.lbl_conn_status.configure(text=m, fg=ACCENT_GOLD)),
                )
                self.root.after(0, lambda: self._on_connect_done(True, msg))
            except Exception as exc:
                self.root.after(0, lambda e=str(exc): self._on_connect_done(False, e))

        threading.Thread(target=_worker, daemon=True).start()

    def _on_connect_done(self, ok: bool, msg: str) -> None:
        self._connecting = False
        self.btn_connect.configure(state=tk.NORMAL, text="Reconectar" if ok else "Conectar")
        if ok:
            self.lbl_conn_status.configure(text=msg, fg=ACCENT_GREEN)
        else:
            self.lbl_conn_status.configure(text=f"Erro: {msg[:48]}", fg=ACCENT_RED)
            messagebox.showerror("Erro de Conexão", msg)

    # =========================================================================
    # VOICE CAPTURE: MANUAL (F2) + CONTINUOUS AUTO-VAD (SERIAL STREAM)
    # =========================================================================
    def _on_manual_mic_level(self, lvl: float) -> None:
        self.root.after(0, lambda v=int(lvl * 100): self.pb_mic.configure(value=v))

    def _on_vad_mic_level(self, lvl: float, speaking: bool) -> None:
        qsize = self._infer_queue.qsize()
        def _upd():
            self.pb_mic.configure(value=int(lvl * 100))
            if speaking:
                self.lbl_vad_state.configure(text=f"CAPTANDO FALA... (fila:{qsize})", fg=ACCENT_GREEN)
            elif self._worker_busy or qsize > 0:
                self.lbl_vad_state.configure(text=f"EXECUTANDO (fila:{qsize})", fg=ACCENT_GOLD)
            else:
                self.lbl_vad_state.configure(text="OUVINDO (aguardando voz)", fg=ACCENT_CYAN)
        self.root.after(0, _upd)

    def _toggle_manual_record(self) -> None:
        if self.vad_listener.is_running:
            self._toggle_vad_mode()
        if not self.recorder.is_recording:
            try:
                self.recorder.start()
                self.btn_rec_manual.configure(text="PARAR & EXECUTAR (F2)", bg=ACCENT_RED, fg="white")
                self.lbl_vad_state.configure(text="GRAVANDO (Manual)", fg=ACCENT_RED)
            except Exception as exc:
                messagebox.showerror("Microfone indisponível", str(exc))
        else:
            audio, dur_s = self.recorder.stop()
            self.pb_mic.configure(value=0)
            self.btn_rec_manual.configure(text="Gravar 1 Comando (F2)", bg=ACCENT_GREEN, fg="#052E16")
            self.lbl_vad_state.configure(text="Manual", fg=FG_DIM)
            if dur_s < 0.15:
                self.lbl_tel_spoken.configure(text="Falado (STT): Áudio muito curto (<0.15s).")
                return
            wav_path = self.logger.next_audio_path("voice")
            save_wav_int16(wav_path, audio)
            self._enqueue_job(wav_path=wav_path, typed_text=None, capture_mode="manual", audio_dur_s=dur_s)

    def _toggle_vad_mode(self) -> None:
        if self.recorder.is_recording:
            self.recorder.stop()
            self.btn_rec_manual.configure(text="Gravar 1 Comando (F2)", bg=ACCENT_GREEN, fg="#052E16")

        if not self.vad_listener.is_running:
            if not self.llm.is_connected:
                messagebox.showwarning("Backend não conectado", "Conecte a DE10-Lite (ou CPU/GPU) antes de ativar a Escuta Contínua.")
                return
            self._apply_vad_params()
            try:
                self.vad_listener.start()
                self.btn_vad.configure(text="PARAR Escuta Contínua", bg=ACCENT_RED, fg="white")
                self.lbl_vad_state.configure(text="OUVINDO (Auto-VAD)", fg=ACCENT_CYAN)
            except Exception as exc:
                messagebox.showerror("Erro Auto-VAD", str(exc))
        else:
            self.vad_listener.stop()
            self._stop_vad_ui()

    def _stop_vad_ui(self) -> None:
        self.pb_mic.configure(value=0)
        self.btn_vad.configure(text="Escuta Contínua (Auto-VAD)", bg=ACCENT_CYAN, fg="#0B1120")
        self.lbl_vad_state.configure(text="Manual", fg=FG_DIM)

    def _on_vad_utterance(self, audio_16k: np.ndarray, dur_s: float) -> None:
        """Called from ContinuousSpeechListener whenever a spoken phrase ends with a pause."""
        if not self.llm.is_connected or self._bench_running:
            return
        wav_path = self.logger.next_audio_path("vad")
        save_wav_int16(wav_path, audio_16k)
        self._enqueue_job(wav_path=wav_path, typed_text=None, capture_mode="auto_vad", audio_dur_s=dur_s)

    def _send_text_command(self) -> None:
        txt = self.var_text_cmd.get().strip()
        if not txt:
            return
        self.var_text_cmd.set("")
        self._enqueue_job(wav_path=None, typed_text=txt, capture_mode="text", audio_dur_s=0.0)

    def _run_wav_file_on_sim(self) -> None:
        p = filedialog.askopenfilename(title="Selecionar áudio WAV", filetypes=[("WAV Audio", "*.wav")])
        if p:
            self._enqueue_job(wav_path=Path(p), typed_text=None, capture_mode="wav_file", audio_dur_s=0.0)

    def _enqueue_job(
        self,
        wav_path: Optional[Path],
        typed_text: Optional[str],
        capture_mode: str,
        audio_dur_s: float = 0.0,
    ) -> None:
        if not self.llm.is_connected:
            self.root.after(0, lambda: messagebox.showwarning("Backend não conectado", "Clique em 'Conectar' no topo antes de enviar comandos."))
            return
        lang_req, task = self._get_stt_lang_task()
        self._infer_queue.put({
            "wav_path": wav_path,
            "typed_text": typed_text,
            "capture_mode": capture_mode,
            "audio_dur_s": audio_dur_s,
            "lang_req": lang_req,
            "task": task,
            "whisper_model": self.var_whisper_model.get(),
        })

    def _inference_worker_loop(self) -> None:
        """Dedicated background worker that executes queued voice/text commands strictly in series."""
        while not self._stop_worker:
            try:
                job = self._infer_queue.get(timeout=0.15)
            except queue.Empty:
                continue

            self._worker_busy = True
            t_pipe0 = time.perf_counter()
            wav_path: Optional[Path] = job["wav_path"]
            lang_req: str = job["lang_req"]
            task: str = job["task"]
            transcript = job["typed_text"] or ""
            stt_ms = 0.0
            audio_dur = job["audio_dur_s"]
            lang_det = lang_req
            pose_before = self.sim.pose_dict()

            try:
                if wav_path is not None:
                    self.root.after(0, lambda: self.lbl_tel_spoken.configure(text="Transcrevendo (faster-whisper)..."))
                    self.stt.reload(job["whisper_model"], device="cpu", compute_type="int8")
                    stt_res = self.stt.transcribe_wav(wav_path, language=lang_req, task=task)
                    transcript = stt_res.text
                    stt_ms = stt_res.stt_ms
                    audio_dur = stt_res.audio_duration_s
                    lang_det = stt_res.language_detected

                # Ignore pure empty noise bursts in Auto-VAD mode
                if job["capture_mode"] == "auto_vad" and not transcript.strip():
                    self._worker_busy = False
                    continue

                llm_res = self.llm.infer(transcript)
                t_total_ms = round((time.perf_counter() - t_pipe0) * 1000.0, 2)
                self.root.after(
                    0,
                    lambda r=llm_res, tr=transcript, sm=stt_ms, ad=audio_dur, ld=lang_det, tt=t_total_ms, pb=pose_before, jb=job:
                        self._on_job_done(jb, tr, sm, ad, ld, r, tt, pb),
                )
            except Exception as exc:
                self.root.after(0, lambda e=str(exc): self.lbl_tel_spoken.configure(text=f"Erro: {e}"))
            finally:
                self._worker_busy = False

    def _on_job_done(
        self,
        job: Dict[str, Any],
        transcript: str,
        stt_ms: float,
        audio_dur: float,
        lang_det: str,
        llm_res: LLMInferenceResult,
        t_reaction_total_ms: float,
        pose_before: dict,
    ) -> None:
        if llm_res.panic_triggered:
            self.sim.trigger_panic()
            self.lbl_tel_cmd.configure(text="PÂNICO DE HARDWARE (KEY[1]) -> STOP|0|0", fg=ACCENT_RED)
            messagebox.showwarning("Botão de Pânico KEY[1]", llm_res.error_message)
        else:
            p = llm_res.parsed
            if p.strict_valid and p.action:
                self.sim.apply_command(
                    p.action,
                    p.intensity or 0,
                    p.duration or 0.0,
                    queue_if_busy=self.var_queue_motion.get(),
                )
                self.lbl_tel_cmd.configure(text=f"Comando Resultante: {llm_res.safe_command}", fg=ACCENT_GREEN)
            else:
                self.sim.apply_command("STOP", 0, 0.0, queue_if_busy=False)
                self.lbl_tel_cmd.configure(text=f"Inválido ('{llm_res.raw_output}') -> STOP|0|0", fg=ACCENT_RED)

        parsed_norm = llm_res.parsed.normalized()
        s_act, s_int, s_dur = suggest_wildcard_label(transcript, parsed_norm)

        self.lbl_tel_spoken.configure(text=f"Falado ({lang_det}/{job['task']}): \"{transcript}\"")
        self.lbl_tel_times.configure(
            text=(
                f"STT: {stt_ms:.0f} ms | LLM HW: {llm_res.hw_total_ms:.1f} ms (TTFT {llm_res.hw_ttft_ms:.1f} ms) | "
                f"Reação: {t_reaction_total_ms:.0f} ms | Energia: {llm_res.est_chip_energy_mj:.1f} mJ"
            )
        )

        ev_id = self.logger.log_event({
            "mission_id": self.sim.mission.mission_id,
            "capture_mode": job["capture_mode"],
            "backend": llm_res.backend,
            "precision": llm_res.precision,
            "head_mode": llm_res.head_mode,
            "language": job["lang_req"],
            "language_detected": lang_det,
            "whisper_task": job["task"],
            "audio_wav_path": str(job["wav_path"]) if job["wav_path"] else None,
            "audio_duration_s": audio_dur,
            "spoken_transcript": transcript,
            "raw_llm_output": llm_res.raw_output,
            "parsed_command": parsed_norm,
            "safe_command_applied": llm_res.safe_command,
            "strict_valid": llm_res.parsed.strict_valid,
            "expected_command": None,
            "wav_dataset_clip_id": None,
            "human_verdict": "unmarked",
            "t_stt_ms": stt_ms,
            "t_llm_hw_ms": llm_res.hw_total_ms,
            "t_llm_ttft_ms": llm_res.hw_ttft_ms,
            "t_llm_wall_ms": llm_res.wall_total_ms,
            "t_reaction_total_ms": t_reaction_total_ms,
            "hw_decode_tok_s": llm_res.hw_decode_tok_s,
            "total_cycles": llm_res.total_cycles,
            "est_chip_energy_mj": llm_res.est_chip_energy_mj,
            "panic_triggered": llm_res.panic_triggered,
            "robot_pose_before": pose_before,
            "robot_pose_after": self.sim.pose_dict(),
            "dist_to_goal_after_m": round(self.sim.dist_to_goal_m(), 3),
            "goal_reached_on_step": self.sim.goal_reached,
        })
        self.mission_event_ids.append(ev_id)
        self.selected_event_id = ev_id

        # Populate inline labeler with smart wildcard X suggestion
        self.var_lbl_act.set(s_act)
        self.var_lbl_int.set(s_int)
        self.var_lbl_dur.set(s_dur)
        if job["lang_req"] == "pt":
            self.var_lbl_cat.set("pt")
        elif self.var_lbl_cat.get() == "pt":
            self.var_lbl_cat.set("clean")

        self._refresh_event_table(select_id=ev_id)

    # =========================================================================
    # 3-WAY VERDICT MARKING & INLINE WILDCARD-X WAV LABELING
    # =========================================================================
    def _on_event_row_select(self, _evt=None) -> None:
        sel = self.tree_events.selection()
        if not sel:
            return
        eid = int(sel[0])
        self.selected_event_id = eid
        ev = self.logger.get_event(eid)
        if not ev:
            return
        self.lbl_tel_spoken.configure(text=f"#{eid} Falado ({ev.get('language_detected','')}/{ev.get('whisper_task','')}): \"{ev.get('spoken_transcript','')}\"")
        self.lbl_tel_cmd.configure(
            text=f"Comando: {ev.get('parsed_command') or ev.get('raw_llm_output','')}  |  Rótulo: {ev.get('expected_command') or '—'}",
            fg=ACCENT_GREEN if ev.get("strict_valid") else ACCENT_RED,
        )
        self.lbl_tel_times.configure(
            text=f"STT: {ev.get('t_stt_ms',0):.0f} ms | LLM HW: {ev.get('t_llm_hw_ms',0):.1f} ms | Reação: {ev.get('t_reaction_total_ms',0):.0f} ms | Energia: {ev.get('est_chip_energy_mj',0):.1f} mJ"
        )
        exp = ev.get("expected_command")
        if exp:
            parsed = parse_expected_pattern(exp)
            if parsed:
                self.var_lbl_act.set(parsed[0])
                self.var_lbl_int.set(parsed[1])
                self.var_lbl_dur.set(parsed[2])
        else:
            s_act, s_int, s_dur = suggest_wildcard_label(ev.get("spoken_transcript", ""), ev.get("parsed_command"))
            self.var_lbl_act.set(s_act)
            self.var_lbl_int.set(s_int)
            self.var_lbl_dur.set(s_dur)

    def _mark_verdict(self, verdict: str) -> None:
        eid = self.selected_event_id
        if eid is None:
            return
        ev = self.logger.get_event(eid)
        if ev is None:
            return
        self.logger.set_human_verdict(eid, verdict)

        # Auto-label & auto-save WAV when marked 'correct'!
        if verdict == "correct":
            if not ev.get("expected_command"):
                s_act, s_int, s_dur = suggest_wildcard_label(ev.get("spoken_transcript", ""), ev.get("parsed_command"))
                self.var_lbl_act.set(s_act)
                self.var_lbl_int.set(s_int)
                self.var_lbl_dur.set(s_dur)
                exp_pat = format_expected_pattern(s_act, s_int, s_dur)
                self.logger.update_event_fields(eid, expected_command=exp_pat)
            if self.var_autosave_wav.get() and ev.get("audio_wav_path"):
                self._save_event_to_wav_dataset(ev, silent=True)

        self._refresh_event_table(select_id=eid)

    def _save_selected_event_wav_label(self) -> None:
        eid = self.selected_event_id
        if eid is None:
            messagebox.showinfo("Selecione um comando", "Execute ou clique em um comando no histórico primeiro.")
            return
        ev = self.logger.get_event(eid)
        if ev is None:
            return
        try:
            exp_pat = format_expected_pattern(self.var_lbl_act.get(), self.var_lbl_int.get(), self.var_lbl_dur.get())
        except ValueError:
            messagebox.showerror("Rótulo inválido", "Use números (0..100 / 0..15) ou 'X' como curinga.")
            return

        self.logger.update_event_fields(eid, expected_command=exp_pat)
        if ev.get("audio_wav_path") and Path(ev["audio_wav_path"]).exists():
            self._save_event_to_wav_dataset(ev, silent=False)
        else:
            self.lbl_bench_status.configure(text=f"Rótulo {exp_pat} salvo no evento #{eid} (sem WAV)", fg=ACCENT_GOLD)
        self._refresh_event_table(select_id=eid)

    def _save_event_to_wav_dataset(self, ev: Dict[str, Any], silent: bool = False) -> None:
        wav_p = Path(ev["audio_wav_path"])
        if not wav_p.exists():
            return
        try:
            exp_pat = format_expected_pattern(self.var_lbl_act.get(), self.var_lbl_int.get(), self.var_lbl_dur.get())
            act, i_str, d_str = parse_expected_pattern(exp_pat) or ("FWD", "X", "X")
        except ValueError:
            return
        item = self.wav_mgr.upsert_from_wav(
            source_wav=wav_p,
            expected_action=act,
            expected_intensity=i_str,
            expected_duration=d_str,
            language="pt" if ev.get("language") == "pt" else "en",
            category=self.var_lbl_cat.get(),
            spoken_text_ref=ev.get("spoken_transcript", ""),
            duration_s=float(ev.get("audio_duration_s", 0.0)),
            existing_clip_id=ev.get("wav_dataset_clip_id"),
            source_verdict=ev.get("human_verdict", "unmarked"),
        )
        self.logger.update_event_fields(ev["event_id"], expected_command=item["expected_command"], wav_dataset_clip_id=item["id"])
        self._refresh_wav_count_btn()
        if not silent:
            self.lbl_bench_status.configure(text=f"Salvo {item['id']} = {item['expected_command']}", fg=ACCENT_GREEN)

    def _play_selected_event_audio(self) -> None:
        if self.selected_event_id is None:
            return
        ev = self.logger.get_event(self.selected_event_id)
        if ev and ev.get("audio_wav_path") and Path(ev["audio_wav_path"]).exists():
            play_wav_async(Path(ev["audio_wav_path"]))

    def _refresh_wav_count_btn(self) -> None:
        n = len(self.wav_mgr.load())
        self.btn_wav_bench.configure(text=f"Rodar Benchmark WAV ({n})")

    def _refresh_event_table(self, select_id: Optional[int] = None) -> None:
        self.tree_events.delete(*self.tree_events.get_children())
        badge = {
            "correct": "OK",
            "error_llm": "ERR-LLM",
            "error_stt": "ERR-STT",
            "unmarked": "—",
        }
        for ev in self.logger.events:
            iid = str(ev["event_id"])
            self.tree_events.insert(
                "",
                0,
                iid=iid,
                values=(
                    ev["event_id"],
                    ev.get("spoken_transcript", "")[:30],
                    ev.get("parsed_command") or ev.get("raw_llm_output", ""),
                    ev.get("expected_command") or "—",
                    badge.get(ev.get("human_verdict", "unmarked"), "—"),
                    f"{ev.get('t_stt_ms', 0):.0f}",
                    f"{ev.get('t_llm_hw_ms', 0):.0f}",
                ),
            )
        if select_id is not None and self.tree_events.exists(str(select_id)):
            self.tree_events.selection_set(str(select_id))

        st = self.logger.compute_live_stats()
        acc_s = f"{st['human_accuracy']:.1%}" if st["human_accuracy"] is not None else "—"
        llm_s = f"{st['llm_pure_accuracy']:.1%}" if st["llm_pure_accuracy"] is not None else "—"
        self.lbl_session_stats.configure(
            text=f"Fim-a-Fim: {acc_s} ({st['human_correct_count']}/{st['marked_count']}) | LLM Pura: {llm_s} | Erro LLM: {st['error_llm_count']} | Erro STT: {st['error_stt_count']}"
        )

    def _run_wav_dataset_benchmark(self) -> None:
        if not self.llm.is_connected:
            messagebox.showwarning("Backend não conectado", "Conecte o backend no topo antes de rodar o benchmark WAV.")
            return
        if not self.wav_mgr.load():
            messagebox.showwarning("Dataset WAV vazio", "Grave comandos e marque 'Correto' ou clique em 'Salvar WAV' primeiro.")
            return
        if self.vad_listener.is_running:
            self.vad_listener.stop()
            self._stop_vad_ui()

        from run_wav_benchmark import run_wav_benchmark_with_backend

        self._bench_running = True
        self.btn_wav_bench.configure(state=tk.DISABLED, text="Executando Benchmark...")
        _lang, task = self._get_stt_lang_task()
        w_model = self.var_whisper_model.get()

        def _worker():
            try:
                self.stt.reload(w_model, device="cpu", compute_type="int8")
                out_dir = S4_DIR / "results_wav_benchmark" / f"run_{self.llm.backend_kind}_{self.llm.precision}_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}"
                summary = run_wav_benchmark_with_backend(
                    wav_mgr=self.wav_mgr,
                    stt=self.stt,
                    llm=self.llm,
                    output_dir=out_dir,
                    whisper_task=task,
                    progress_cb=lambda msg: self.root.after(0, lambda m=msg: self.lbl_bench_status.configure(text=m, fg=ACCENT_GOLD)),
                )
                msg = (
                    f"Benchmark WAV concluído ({summary['num_clips']} clipes)!\n"
                    f"Match (c/ X): {summary['strict_exact_match']:.1%} | Ação: {summary['action_accuracy']:.1%}\n"
                    f"STT: {summary['avg_stt_ms']:.0f} ms | LLM HW: {summary['avg_llm_hw_ms']:.1f} ms | Reação: {summary['avg_reaction_ms']:.0f} ms\n"
                    f"Salvo em: {out_dir}"
                )
                self.root.after(0, lambda: (
                    setattr(self, "_bench_running", False),
                    self.btn_wav_bench.configure(state=tk.NORMAL),
                    self._refresh_wav_count_btn(),
                    self.lbl_bench_status.configure(text=f"Exato={summary['strict_exact_match']:.1%} | Reação={summary['avg_reaction_ms']:.0f}ms", fg=ACCENT_GREEN),
                    messagebox.showinfo("Benchmark WAV Concluído", msg),
                ))
            except Exception as exc:
                self.root.after(0, lambda e=str(exc): (
                    setattr(self, "_bench_running", False),
                    self.btn_wav_bench.configure(state=tk.NORMAL),
                    self._refresh_wav_count_btn(),
                    self.lbl_bench_status.configure(text=f"Erro: {e[:40]}", fg=ACCENT_RED),
                    messagebox.showerror("Erro Benchmark WAV", e),
                ))

        threading.Thread(target=_worker, daemon=True).start()

    # =========================================================================
    # MISSIONS & 60 FPS RENDER LOOP
    # =========================================================================
    def _on_mission_selected(self, _evt=None) -> None:
        title = self.var_mission.get()
        for m in MISSIONS:
            if m.title == title:
                self._finalize_mission_if_active()
                self.sim.reset(m)
                self.mission_event_ids = []
                self._refresh_mission_hud()
                break

    def _reset_current_mission(self) -> None:
        self._finalize_mission_if_active()
        self.sim.reset()
        self.mission_event_ids = []
        self._refresh_mission_hud()

    def _emergency_stop_sim(self) -> None:
        self.sim.apply_command("STOP", 0, 0.0, queue_if_busy=False)

    def _finalize_mission_if_active(self, force: bool = False) -> None:
        if not self.mission_event_ids and not force:
            return
        if not self.mission_event_ids:
            return  # Never log empty 0-command duplicate rows
        ev_by_id = {e["event_id"]: e for e in self.logger.events}
        slice_ev = [ev_by_id[eid] for eid in self.mission_event_ids if eid in ev_by_id]
        react = [e["t_reaction_total_ms"] for e in slice_ev if e.get("t_reaction_total_ms", 0) > 0]
        stt_l = [e["t_stt_ms"] for e in slice_ev if e.get("t_stt_ms", 0) > 0]
        hw_l = [e["t_llm_hw_ms"] for e in slice_ev if e.get("t_llm_hw_ms", 0) > 0]

        self.logger.log_mission_attempt({
            "mission_id": self.sim.mission.mission_id,
            "mission_name": self.sim.mission.title,
            "event_ids": list(self.mission_event_ids),
            "backend": self.llm.backend_kind,
            "precision": self.llm.precision,
            "head_mode": self.llm.head_mode,
            "goal_reached": self.sim.goal_reached,
            "elapsed_s": round(self.sim.goal_reached_time_s or self.sim.elapsed_s, 2),
            "total_commands": len(slice_ev),
            "valid_commands": sum(1 for e in slice_ev if e.get("strict_valid")),
            "human_correct": sum(1 for e in slice_ev if e.get("human_verdict") == "correct"),
            "error_llm": sum(1 for e in slice_ev if e.get("human_verdict") == "error_llm"),
            "error_stt": sum(1 for e in slice_ev if e.get("human_verdict") == "error_stt"),
            "collisions": self.sim.collisions,
            "distance_traveled_m": round(self.sim.distance_traveled_px / PX_PER_M, 2),
            "final_dist_to_goal_m": round(self.sim.dist_to_goal_m(), 2),
            "avg_stt_ms": round(float(np.mean(stt_l)), 1) if stt_l else 0.0,
            "avg_llm_hw_ms": round(float(np.mean(hw_l)), 1) if hw_l else 0.0,
            "avg_reaction_ms": round(float(np.mean(react)), 1) if react else 0.0,
            "total_energy_mj": round(sum(e.get("est_chip_energy_mj", 0.0) for e in slice_ev), 1),
            "panic_count": sum(1 for e in slice_ev if e.get("panic_triggered")),
        })
        self.mission_event_ids = []

    def _save_mission_attempt_manual(self) -> None:
        self._finalize_mission_if_active(force=True)
        messagebox.showinfo("Tentativa Salva", f"Resumo gravado em:\n{self.logger.report_path}")

    def _refresh_mission_hud(self) -> None:
        m = self.sim.mission
        self.lbl_mission_desc.configure(text=f"{m.title}: {m.description}")
        self.lbl_mission_hint.configure(text=m.hint)

    def _tick_loop(self) -> None:
        now = time.perf_counter()
        dt_s = min(0.05, max(0.001, now - self._last_frame_t))
        self._last_frame_t = now
        self._pulse_phase += dt_s * 4.0

        # Non-intrusive hardware KEY[1] panic check only when completely idle
        if (not self._connecting) and (not self._worker_busy) and (not self._bench_running) and (not self.sim.panic_halted) and self.llm.is_connected and (self.llm.backend_kind == "fpga_de10"):
            if (now - self._last_panic_poll_t) > 0.8:
                self._last_panic_poll_t = now
                if self.llm.check_fpga_panic():
                    self.sim.trigger_panic()
                    self.lbl_tel_cmd.configure(text="PÂNICO FÍSICO KEY[1] DETECTADO NA DE10-LITE!", fg=ACCENT_RED)

        just_won = self.sim.step(dt_s)
        if just_won:
            if self.selected_event_id is not None:
                self.logger.update_event_fields(
                    self.selected_event_id,
                    robot_pose_after=self.sim.pose_dict(),
                    dist_to_goal_after_m=round(self.sim.dist_to_goal_m(), 3),
                    goal_reached_on_step=True,
                )
            self._finalize_mission_if_active(force=True)

        self._render_arena()
        self._update_hud_line()
        self.root.after(16, self._tick_loop)

    def _update_hud_line(self) -> None:
        qlen = len(self.sim.motion_queue)
        qtag = f" (+{qlen} fila)" if qlen > 0 else ""
        if self.sim.panic_halted:
            motion_txt = "PANIC HALT (KEY[1])"
        elif self.sim.goal_reached:
            motion_txt = f"OBJETIVO ATINGIDO em {self.sim.goal_reached_time_s:.1f}s!"
        elif self.sim.active_motion is not None:
            am = self.sim.active_motion
            motion_txt = f"{am.action}|{am.intensity}|{am.remaining_s:.1f}s{qtag}"
        else:
            motion_txt = "PARADA"

        self.lbl_hud_stats.configure(
            text=(
                f"Pos: ({self.sim.x/PX_PER_M:.2f}m, {self.sim.y/PX_PER_M:.2f}m) | "
                f"Ângulo: {self.sim.angle_deg%360:.0f}° | Alvo: {self.sim.dist_to_goal_m():.2f}m | "
                f"Tempo: {self.sim.elapsed_s:.1f}s | Cmds: {self.sim.commands_executed} | "
                f"Colisões: {self.sim.collisions} | {motion_txt}"
            )
        )

    def _render_arena(self) -> None:
        c = self.canvas
        c.delete("all")

        for gx in range(0, int(ARENA_W) + 1, int(PX_PER_M)):
            c.create_line(gx, 0, gx, ARENA_H, fill="#243328", width=1)
        for gy in range(0, int(ARENA_H) + 1, int(PX_PER_M)):
            c.create_line(0, gy, ARENA_W, gy, fill="#243328", width=1)

        gx, gy, gr = self.sim.mission.goal_x, self.sim.mission.goal_y, self.sim.mission.goal_radius
        pulse = 4.0 * math.sin(self._pulse_phase)
        c.create_oval(gx - gr - pulse, gy - gr - pulse, gx + gr + pulse, gy + gr + pulse, outline=ACCENT_GOLD, width=3, dash=(6, 4))
        c.create_oval(gx - gr + 8, gy - gr + 8, gx + gr - 8, gy + gr - 8, fill="#3D2B0D", outline="#FBBF24", width=2)
        c.create_oval(gx - 12, gy - 11, gx + 12, gy + 13, fill="#F97316", outline="#FDE047", width=2)
        c.create_oval(gx - 2, gy - 16, gx + 7, gy - 9, fill="#22C55E", outline="")
        c.create_text(gx, gy + gr + 14, text="ALVO (RECARGA)", fill="#FDE68A", font=("Segoe UI", 8, "bold"))

        for obs in self.sim.mission.obstacles:
            c.create_rectangle(obs.x1, obs.y1, obs.x2, obs.y2, fill=obs.color, outline="#94A3B8", width=2)
            if obs.label:
                c.create_text((obs.x1 + obs.x2) / 2, (obs.y1 + obs.y2) / 2, text=obs.label, fill="#F1F5F9", font=("Segoe UI", 9, "bold"))

        if len(self.sim.trail) >= 2:
            flat = [coord for pt in self.sim.trail for coord in pt]
            c.create_line(*flat, fill="#38BDF8", width=3, smooth=True)

        rad = math.radians(self.sim.angle_deg)
        c.create_line(self.sim.x, self.sim.y, self.sim.x + math.cos(rad) * 44, self.sim.y + math.sin(rad) * 44, fill="#22D3EE", width=2, arrow=tk.LAST)

        photo = self._get_rotated_sprite(self.sim.angle_deg)
        self._sprite_photo_ref = photo
        c.create_image(self.sim.x, self.sim.y, image=photo)

        if self.sim.active_motion is not None:
            am = self.sim.active_motion
            frac = max(0.0, min(1.0, am.remaining_s / max(am.duration_s, 1e-3)))
            bx1, by1 = self.sim.x - 28, self.sim.y - 46
            c.create_rectangle(bx1, by1, bx1 + 56, by1 + 8, fill="#0F172A", outline="#64748B")
            bar_col = ACCENT_GOLD if am.action == "RUN" else ACCENT_CYAN
            c.create_rectangle(bx1 + 1, by1 + 1, bx1 + 1 + 54 * frac, by1 + 7, fill=bar_col, outline="")

        if self.sim.panic_halted:
            c.create_rectangle(140, 200, 660, 320, fill="#7F1D1D", outline=ACCENT_RED, width=4)
            c.create_text(400, 245, text="PARADA DE EMERGÊNCIA (BOTÃO KEY[1])", fill="white", font=("Segoe UI", 16, "bold"))
            c.create_text(400, 285, text="Pressione KEY[0] na DE10-Lite e clique em 'Reconectar' + 'Reiniciar'", fill="#FECACA", font=("Segoe UI", 10))
        elif self.sim.goal_reached:
            c.create_rectangle(180, 195, 620, 315, fill="#064E3B", outline=ACCENT_GREEN, width=4)
            c.create_text(400, 238, text="MISSÃO CONCLUÍDA! CAPIVARA NO ALVO!", fill="#ECFDF5", font=("Segoe UI", 15, "bold"))
            c.create_text(
                400,
                278,
                text=f"Tempo: {self.sim.goal_reached_time_s:.1f}s | Comandos: {self.sim.commands_executed} | Colisões: {self.sim.collisions}",
                fill="#A7F3D0",
                font=("Consolas", 11, "bold"),
            )

    def _on_close(self) -> None:
        self._stop_worker = True
        self.vad_listener.stop()
        if self.recorder.is_recording:
            self.recorder.stop()
        self._finalize_mission_if_active()
        self.llm.close()
        self.root.destroy()


def main() -> int:
    parser = argparse.ArgumentParser(description="Capivara Robô Studio — Sessão 4 (Auto-VAD + STT + Tiny-LLM 2D Sim)")
    parser.add_argument("--backend", type=str, default="fpga_de10", choices=["fpga_de10", "pytorch_cpu", "pytorch_gpu"])
    parser.add_argument("--port", type=str, default="COM4")
    parser.add_argument("--precision", type=str, default="int8", choices=["fp32", "fp16", "int8", "int4", "fixed_q4_12", "fixed_q8_8"])
    parser.add_argument("--head-mode", type=str, default="pruned", choices=["pruned", "full"])
    parser.add_argument("--whisper-model", type=str, default="base", choices=["tiny", "base", "small"])
    parser.add_argument("--upload-weights", action="store_true")
    parser.add_argument("--autoconnect", action="store_true")
    args = parser.parse_args()

    root = tk.Tk()
    CapybaraStudioApp(root, args)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
