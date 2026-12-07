"""Local Speech-to-Text (faster-whisper) + Microphone WAV Recorder/Player for Session 4."""

from __future__ import annotations

import threading
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional

import numpy as np

try:
    import sounddevice as sd
except ImportError:
    sd = None

try:
    from faster_whisper import WhisperModel
except ImportError:
    WhisperModel = None


SAMPLE_RATE = 16000
CHANNELS = 1


@dataclass
class STTResult:
    text: str
    language_requested: str
    language_detected: str
    language_prob: float
    task: str
    stt_ms: float
    audio_duration_s: float


def save_wav_int16(path: Path, samples_f32: np.ndarray, sample_rate: int = SAMPLE_RATE) -> float:
    """Save mono float32 [-1, 1] numpy array as 16-bit PCM WAV and return duration in seconds."""
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(samples_f32.astype(np.float32), -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return float(len(pcm16)) / float(sample_rate)


def load_wav_float32(path: Path) -> tuple[np.ndarray, int]:
    """Load PCM WAV file as mono float32 [-1, 1] and sample rate."""
    with wave.open(str(path), "rb") as wf:
        n_ch = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    if sampwidth == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sampwidth == 4:
        data = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    if n_ch > 1:
        data = data.reshape(-1, n_ch).mean(axis=1)
    return data, sr


def play_wav_async(path: Path) -> None:
    """Play a WAV file asynchronously via sounddevice (or winsound fallback on Windows)."""
    if sd is not None:
        data, sr = load_wav_float32(path)
        sd.stop()
        sd.play(data, sr)
        return
    try:
        import winsound
        winsound.PlaySound(str(path), winsound.SND_FILENAME | winsound.SND_ASYNC)
    except Exception:
        pass


def list_input_devices() -> List[tuple[int, str, int]]:
    """Return list of (device_id, display_label, default_samplerate) for all audio input devices."""
    if sd is None:
        return []
    devices = sd.query_devices()
    hostapis = sd.query_hostapis()
    default_in = None
    try:
        default_in = sd.default.device[0]
    except Exception:
        pass
    out: List[tuple[int, str, int]] = []
    for idx, d in enumerate(devices):
        if int(d.get("max_input_channels", 0)) > 0:
            api_idx = int(d.get("hostapi", 0))
            api_name = hostapis[api_idx]["name"] if 0 <= api_idx < len(hostapis) else ""
            # Shorten Windows API names for clean UI dropdown
            api_short = api_name.replace("Windows ", "")
            star = " *" if idx == default_in else ""
            sr = int(round(float(d.get("default_samplerate", SAMPLE_RATE))))
            label = f"[{idx}]{star} {d['name']} ({api_short})"
            out.append((idx, label, sr))
    return out


def resample_to_16k(audio: np.ndarray, orig_sr: int, target_sr: int = SAMPLE_RATE) -> np.ndarray:
    """Resample mono float32 audio cleanly to 16 kHz for Whisper."""
    if orig_sr == target_sr or len(audio) == 0:
        return audio.astype(np.float32)
    n_out = max(1, int(round(len(audio) * float(target_sr) / float(orig_sr))))
    x_old = np.linspace(0.0, 1.0, num=len(audio), endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=n_out, endpoint=False)
    return np.interp(x_new, x_old, audio).astype(np.float32)


class AudioRecorder:
    """Thread-safe push-to-record microphone recorder with device selector & auto-resample to 16 kHz."""

    def __init__(
        self,
        sample_rate: int = SAMPLE_RATE,
        level_callback: Optional[Callable[[float], None]] = None,
    ) -> None:
        self.sample_rate = sample_rate
        self.active_sr = sample_rate
        self.device_id: Optional[int] = None
        self.level_callback = level_callback
        self._lock = threading.Lock()
        self._frames: List[np.ndarray] = []
        self._stream = None
        self.is_recording = False
        self._start_t = 0.0

    @staticmethod
    def is_available() -> bool:
        return sd is not None

    def set_device(self, device_id: Optional[int]) -> None:
        self.device_id = device_id

    def start(self) -> None:
        if sd is None:
            raise RuntimeError(
                "Pacote 'sounddevice' não instalado. Instale com: pip install sounddevice"
            )
        with self._lock:
            self._frames = []
            self.is_recording = True
            self._start_t = time.perf_counter()

        def _cb(indata, frames, time_info, status):
            chunk = indata[:, 0].copy()
            with self._lock:
                if self.is_recording:
                    self._frames.append(chunk)
            if self.level_callback is not None:
                rms = float(np.sqrt(np.mean(chunk * chunk)) + 1e-9)
                self.level_callback(min(1.0, rms * 8.0))

        # Prefer device native sample rate on Windows (avoids muted/unsupported 16kHz on USB/BT/WASAPI mics)
        sr_candidates = []
        if self.device_id is not None:
            try:
                dev_info = sd.query_devices(self.device_id, "input")
                native_sr = int(round(float(dev_info.get("default_samplerate", SAMPLE_RATE))))
                sr_candidates.append(native_sr)
            except Exception:
                pass
        for cand in (SAMPLE_RATE, 44100, 48000):
            if cand not in sr_candidates:
                sr_candidates.append(cand)

        last_err = None
        for sr_try in sr_candidates:
            try:
                self._stream = sd.InputStream(
                    device=self.device_id,
                    samplerate=sr_try,
                    channels=CHANNELS,
                    dtype="float32",
                    blocksize=1024,
                    callback=_cb,
                )
                self._stream.start()
                self.active_sr = sr_try
                return
            except Exception as exc:
                last_err = exc
                self._stream = None

        with self._lock:
            self.is_recording = False
        raise RuntimeError(f"Falha ao abrir microfone (device={self.device_id}): {last_err}")

    def stop(self) -> tuple[np.ndarray, float]:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            finally:
                self._stream = None
        with self._lock:
            self.is_recording = False
            if not self._frames:
                return np.zeros(0, dtype=np.float32), 0.0
            audio = np.concatenate(self._frames, axis=0)
            self._frames = []
        audio_16k = resample_to_16k(audio, self.active_sr, self.sample_rate)
        duration_s = float(len(audio_16k)) / float(self.sample_rate)
        return audio_16k, duration_s


class ContinuousSpeechListener:
    """
    Hands-free Energy-based Voice Activity Detector (Auto-VAD).
    Continuously monitors the selected microphone, captures utterances with a 0.4s
    pre-roll buffer, segments on silence pauses, and fires on_utterance(audio_16k, dur_s)
    so multiple spoken commands can be queued and executed in series!
    """

    def __init__(
        self,
        on_utterance: Callable[[np.ndarray, float], None],
        level_callback: Optional[Callable[[float, bool], None]] = None,
        sample_rate: int = SAMPLE_RATE,
        rms_threshold: float = 0.022,
        pause_s: float = 0.85,
        min_speech_s: float = 0.25,
        max_speech_s: float = 8.0,
        pre_roll_s: float = 0.40,
    ) -> None:
        self.on_utterance = on_utterance
        self.level_callback = level_callback
        self.sample_rate = sample_rate
        self.active_sr = sample_rate
        self.device_id: Optional[int] = None

        self.rms_threshold = rms_threshold
        self.pause_s = pause_s
        self.min_speech_s = min_speech_s
        self.max_speech_s = max_speech_s
        self.pre_roll_s = pre_roll_s

        self._stream = None
        self.is_running = False
        self._lock = threading.Lock()

        # Internal VAD state
        self._speaking = False
        self._speech_frames: List[np.ndarray] = []
        self._pre_roll: List[np.ndarray] = []
        self._pre_roll_samples = 0
        self._speech_samples = 0
        self._silence_samples = 0
        self._above_blocks = 0

    def set_device(self, device_id: Optional[int]) -> None:
        self.device_id = device_id

    def update_params(self, rms_threshold: Optional[float] = None, pause_s: Optional[float] = None) -> None:
        if rms_threshold is not None:
            self.rms_threshold = max(0.003, float(rms_threshold))
        if pause_s is not None:
            self.pause_s = max(0.35, float(pause_s))

    def start(self) -> None:
        if sd is None:
            raise RuntimeError("Pacote 'sounddevice' não instalado.")
        if self.is_running:
            return

        with self._lock:
            self._speaking = False
            self._speech_frames = []
            self._pre_roll = []
            self._pre_roll_samples = 0
            self._speech_samples = 0
            self._silence_samples = 0
            self._above_blocks = 0
            self.is_running = True

        sr_candidates = []
        if self.device_id is not None:
            try:
                dev_info = sd.query_devices(self.device_id, "input")
                sr_candidates.append(int(round(float(dev_info.get("default_samplerate", SAMPLE_RATE)))))
            except Exception:
                pass
        for cand in (SAMPLE_RATE, 44100, 48000):
            if cand not in sr_candidates:
                sr_candidates.append(cand)

        def _cb(indata, frames, time_info, status):
            if not self.is_running:
                return
            chunk = indata[:, 0].copy()
            rms = float(np.sqrt(np.mean(chunk * chunk)) + 1e-9)
            sr = self.active_sr
            thr_on = self.rms_threshold
            thr_off = self.rms_threshold * 0.72
            emit_audio = None

            with self._lock:
                if not self._speaking:
                    # Keep rolling pre-roll buffer
                    self._pre_roll.append(chunk)
                    self._pre_roll_samples += len(chunk)
                    max_pre = int(self.pre_roll_s * sr)
                    while self._pre_roll and (self._pre_roll_samples - len(self._pre_roll[0])) >= max_pre:
                        self._pre_roll_samples -= len(self._pre_roll.pop(0))

                    if rms >= thr_on:
                        self._above_blocks += 1
                        if self._above_blocks >= 2:
                            self._speaking = True
                            self._speech_frames = list(self._pre_roll)
                            self._speech_samples = self._pre_roll_samples
                            self._silence_samples = 0
                            self._pre_roll = []
                            self._pre_roll_samples = 0
                    else:
                        self._above_blocks = 0
                else:
                    self._speech_frames.append(chunk)
                    self._speech_samples += len(chunk)
                    if rms < thr_off:
                        self._silence_samples += len(chunk)
                    else:
                        self._silence_samples = 0

                    pause_samples = int(self.pause_s * sr)
                    max_samples = int(self.max_speech_s * sr)
                    if self._silence_samples >= pause_samples or self._speech_samples >= max_samples:
                        # Trim trailing excess silence (keep ~0.2s tail)
                        tail_keep = int(0.20 * sr)
                        full = np.concatenate(self._speech_frames, axis=0)
                        trim = max(0, self._silence_samples - tail_keep)
                        if trim > 0 and len(full) > trim:
                            full = full[:-trim]
                        net_speech_s = float(len(full)) / float(sr)
                        if net_speech_s >= self.min_speech_s:
                            emit_audio = full
                        self._speaking = False
                        self._speech_frames = []
                        self._speech_samples = 0
                        self._silence_samples = 0
                        self._above_blocks = 0

                speaking_now = self._speaking

            if self.level_callback is not None:
                self.level_callback(min(1.0, rms * 8.0), speaking_now)

            if emit_audio is not None:
                audio_16k = resample_to_16k(emit_audio, sr, self.sample_rate)
                dur_s = float(len(audio_16k)) / float(self.sample_rate)
                threading.Thread(
                    target=self.on_utterance,
                    args=(audio_16k, dur_s),
                    daemon=True,
                ).start()

        last_err = None
        for sr_try in sr_candidates:
            try:
                self.active_sr = sr_try
                blocksize = max(512, int(round(sr_try * 0.04)))  # 40 ms frames
                self._stream = sd.InputStream(
                    device=self.device_id,
                    samplerate=sr_try,
                    channels=CHANNELS,
                    dtype="float32",
                    blocksize=blocksize,
                    callback=_cb,
                )
                self._stream.start()
                return
            except Exception as exc:
                last_err = exc
                self._stream = None

        self.is_running = False
        raise RuntimeError(f"Falha ao iniciar Escuta Contínua (device={self.device_id}): {last_err}")

    def stop(self) -> None:
        self.is_running = False
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            finally:
                self._stream = None
        with self._lock:
            self._speaking = False
            self._speech_frames = []
            self._pre_roll = []
            self._pre_roll_samples = 0


class FasterWhisperSTT:
    """Lazy-loaded local faster-whisper wrapper supporting EN, PT (translate or OOD) & auto."""

    def __init__(
        self,
        model_size: str = "base",
        device: str = "cpu",
        compute_type: str = "int8",
    ) -> None:
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self._model = None
        self._lock = threading.Lock()

    @staticmethod
    def is_available() -> bool:
        return WhisperModel is not None

    def ensure_loaded(self) -> None:
        if self._model is not None:
            return
        if WhisperModel is None:
            raise RuntimeError(
                "Pacote 'faster-whisper' não instalado. Instale com: pip install faster-whisper"
            )
        with self._lock:
            if self._model is None:
                self._model = WhisperModel(
                    self.model_size,
                    device=self.device,
                    compute_type=self.compute_type,
                )

    def reload(self, model_size: str, device: str = "cpu", compute_type: str = "int8") -> None:
        with self._lock:
            if (model_size, device, compute_type) == (self.model_size, self.device, self.compute_type) and self._model is not None:
                return
            self.model_size = model_size
            self.device = device
            self.compute_type = compute_type
            self._model = None
        self.ensure_loaded()

    def transcribe_wav(
        self,
        wav_path: Path,
        language: str = "en",
        task: str = "transcribe",
    ) -> STTResult:
        """
        Transcribe a WAV file locally.
        - language: "en", "pt", or "auto" (None)
        - task: "transcribe" (keep spoken language) or "translate" (PT -> EN for English SFT LLM!)
        """
        self.ensure_loaded()
        audio, sr = load_wav_float32(wav_path)
        audio_dur = float(len(audio)) / float(max(sr, 1))
        lang_arg = None if language in ("auto", "", None) else language

        t0 = time.perf_counter()
        segments, info = self._model.transcribe(
            str(wav_path),
            language=lang_arg,
            task=task,
            beam_size=1,
            vad_filter=False,
            condition_on_previous_text=False,
        )
        text = " ".join(seg.text.strip() for seg in segments).strip()
        stt_ms = (time.perf_counter() - t0) * 1000.0

        return STTResult(
            text=text,
            language_requested=language,
            language_detected=getattr(info, "language", language or "en"),
            language_prob=float(getattr(info, "language_probability", 1.0)),
            task=task,
            stt_ms=round(stt_ms, 2),
            audio_duration_s=round(audio_dur, 3),
        )
