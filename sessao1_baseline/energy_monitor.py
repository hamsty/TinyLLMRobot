"""Portable power and energy monitor designed for NVIDIA GB10 (Grace CPU + Blackwell GPU).

Automatically discovers the best available power telemetry backend:
- CUDA mode: pynvml -> nvidia-smi -> Linux hwmon power sensors
- CPU mode:  Linux powercap (RAPL/ARM energy_uj) -> Linux hwmon power sensors
- Safe graceful fallback ("unavailable") on platforms without readable power sensors.
"""

from __future__ import annotations

import glob
import os
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


@dataclass
class EnergyReport:
    power_source: str
    duration_s: float
    samples: int
    avg_power_w: Optional[float]
    peak_power_w: Optional[float]
    total_energy_j: Optional[float]

    def to_dict(self, num_inferences: int = 0, total_tokens: int = 0) -> Dict[str, object]:
        energy_per_inf_mj = None
        tokens_per_j = None
        if self.total_energy_j is not None and self.total_energy_j > 0:
            if num_inferences > 0:
                energy_per_inf_mj = round(
                    (self.total_energy_j * 1000.0) / num_inferences, 4
                )
            if total_tokens > 0:
                tokens_per_j = round(total_tokens / self.total_energy_j, 3)

        return {
            "power_source": self.power_source,
            "monitor_duration_s": round(self.duration_s, 4),
            "power_samples": self.samples,
            "avg_power_w": round(self.avg_power_w, 4)
            if self.avg_power_w is not None
            else None,
            "peak_power_w": round(self.peak_power_w, 4)
            if self.peak_power_w is not None
            else None,
            "total_energy_j": round(self.total_energy_j, 4)
            if self.total_energy_j is not None
            else None,
            "energy_per_inference_mj": energy_per_inf_mj,
            "tokens_per_joule": tokens_per_j,
        }


def _find_powercap_energy_files() -> List[str]:
    """Find readable Linux powercap energy_uj counters (top-level package domains)."""
    candidates = sorted(glob.glob("/sys/class/powercap/*:*/energy_uj"))
    readable = []
    for path in candidates:
        # Prefer package-level domains over nested sub-domains to avoid double-counting
        rel = os.path.basename(os.path.dirname(path))
        if rel.count(":") > 1:
            continue
        try:
            with open(path, "r", encoding="utf-8") as f:
                int(f.read().strip())
            readable.append(path)
        except OSError:
            continue
    return readable


def _find_hwmon_power_files() -> List[Tuple[str, str]]:
    """Find readable Linux hwmon power*_input (microwatts) sensors (useful on Grace/GB10)."""
    sensors: List[Tuple[str, str]] = []
    for path in sorted(glob.glob("/sys/class/hwmon/hwmon*/power*_input")):
        try:
            with open(path, "r", encoding="utf-8") as f:
                val = int(f.read().strip())
            if val < 0:
                continue
            hwmon_dir = os.path.dirname(path)
            name_file = os.path.join(hwmon_dir, "name")
            name = "hwmon"
            if os.path.exists(name_file):
                with open(name_file, "r", encoding="utf-8") as nf:
                    name = nf.read().strip()
            sensors.append((name, path))
        except (OSError, ValueError):
            continue
    return sensors


def _find_hwmon_vi_rails() -> List[Tuple[str, str, str]]:
    """Find INA3221-style voltage (mV) + current (mA) rail pairs under /sys/class/hwmon."""
    rails: List[Tuple[str, str, str]] = []
    for hwdir in sorted(glob.glob("/sys/class/hwmon/hwmon*")):
        name_file = os.path.join(hwdir, "name")
        name = "hwmon"
        if os.path.exists(name_file):
            try:
                with open(name_file, "r", encoding="utf-8") as nf:
                    name = nf.read().strip()
            except OSError:
                pass
        for in_path in sorted(glob.glob(os.path.join(hwdir, "in*_input"))):
            idx = os.path.basename(in_path)[2:-6]
            curr_path = os.path.join(hwdir, f"curr{idx}_input")
            if not os.path.exists(curr_path):
                continue
            try:
                with open(in_path, "r", encoding="utf-8") as vf:
                    int(vf.read().strip())
                with open(curr_path, "r", encoding="utf-8") as cf:
                    int(cf.read().strip())
                rails.append((name, in_path, curr_path))
            except (OSError, ValueError):
                continue
    return rails


class _NvmlReader:
    def __init__(self, gpu_index: int = 0):
        import pynvml  # type: ignore

        self.pynvml = pynvml
        self.pynvml.nvmlInit()
        self.handle = self.pynvml.nvmlDeviceGetHandleByIndex(gpu_index)
        # Validate power reading works on this GPU/SoC
        _ = self.read_watts()

    def read_watts(self) -> float:
        mw = self.pynvml.nvmlDeviceGetPowerUsage(self.handle)
        return float(mw) / 1000.0

    def close(self) -> None:
        try:
            self.pynvml.nvmlShutdown()
        except Exception:
            pass


def _read_nvidia_smi_watts(gpu_index: int = 0) -> Optional[float]:
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                f"--id={gpu_index}",
                "--query-gpu=power.draw",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=1.0,
        ).strip()
        if not out or "N/A" in out or "[Not Supported]" in out:
            return None
        return float(out.splitlines()[0].strip())
    except Exception:
        return None


class EnergyMonitor:
    """Context manager that samples power/energy over a benchmark block."""

    def __init__(
        self,
        device_type: str = "cpu",
        gpu_index: int = 0,
        poll_interval_s: float = 0.05,
    ):
        self.device_type = device_type.lower()
        self.gpu_index = gpu_index
        self.poll_interval_s = poll_interval_s

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._samples: List[Tuple[float, float]] = []  # (timestamp_s, watts)

        self._nvml: Optional[_NvmlReader] = None
        self._powercap_files: List[str] = []
        self._powercap_start_uj: List[int] = []
        self._hwmon_sensors: List[Tuple[str, str]] = []
        self._hwmon_vi_rails: List[Tuple[str, str, str]] = []
        self._source = "unavailable"

        self._t_start = 0.0
        self._t_end = 0.0
        self.report: Optional[EnergyReport] = None

    def _select_backend(self) -> None:
        if self.device_type == "cuda":
            try:
                self._nvml = _NvmlReader(self.gpu_index)
                self._source = "nvml"
                return
            except Exception:
                self._nvml = None

            if _read_nvidia_smi_watts(self.gpu_index) is not None:
                self._source = "nvidia-smi"
                return

        # CPU mode or integrated SoC fallback (e.g., NVIDIA GB10 hwmon / powercap)
        self._powercap_files = _find_powercap_energy_files()
        if self._powercap_files:
            self._source = "linux_powercap"
            return

        self._hwmon_sensors = _find_hwmon_power_files()
        if self._hwmon_sensors:
            names = sorted({n for n, _ in self._hwmon_sensors})
            self._source = f"linux_hwmon({','.join(names)})"
            return

        self._hwmon_vi_rails = _find_hwmon_vi_rails()
        if self._hwmon_vi_rails:
            names = sorted({n for n, _, _ in self._hwmon_vi_rails})
            self._source = f"linux_hwmon_vi({','.join(names)})"
            return

        self._source = "unavailable"

    def _read_instant_watts(self) -> Optional[float]:
        if self._source == "nvml" and self._nvml is not None:
            try:
                return self._nvml.read_watts()
            except Exception:
                return None
        if self._source == "nvidia-smi":
            return _read_nvidia_smi_watts(self.gpu_index)
        if self._source.startswith("linux_hwmon(") and self._hwmon_sensors:
            total_uw = 0
            count = 0
            for _, path in self._hwmon_sensors:
                try:
                    with open(path, "r", encoding="utf-8") as f:
                        total_uw += int(f.read().strip())
                    count += 1
                except (OSError, ValueError):
                    continue
            return (total_uw / 1_000_000.0) if count > 0 else None
        if self._source.startswith("linux_hwmon_vi(") and self._hwmon_vi_rails:
            total_w = 0.0
            count = 0
            for _, v_path, c_path in self._hwmon_vi_rails:
                try:
                    with open(v_path, "r", encoding="utf-8") as vf:
                        mv = int(vf.read().strip())
                    with open(c_path, "r", encoding="utf-8") as cf:
                        ma = int(cf.read().strip())
                    total_w += (mv * ma) / 1_000_000.0
                    count += 1
                except (OSError, ValueError):
                    continue
            return total_w if count > 0 else None
        return None

    def _poll_loop(self) -> None:
        while not self._stop_event.is_set():
            w = self._read_instant_watts()
            if w is not None:
                self._samples.append((time.perf_counter(), w))
            self._stop_event.wait(self.poll_interval_s)

    def __enter__(self) -> "EnergyMonitor":
        self._select_backend()
        self._t_start = time.perf_counter()

        if self._source == "linux_powercap":
            self._powercap_start_uj = []
            for path in self._powercap_files:
                try:
                    with open(path, "r", encoding="utf-8") as f:
                        self._powercap_start_uj.append(int(f.read().strip()))
                except OSError:
                    self._powercap_start_uj.append(0)
        elif self._source != "unavailable":
            # Take an immediate initial sample before starting the polling thread
            w0 = self._read_instant_watts()
            if w0 is not None:
                self._samples.append((self._t_start, w0))
            self._thread = threading.Thread(target=self._poll_loop, daemon=True)
            self._thread.start()

        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self._t_end = time.perf_counter()
        duration = max(self._t_end - self._t_start, 1e-9)

        if self._thread is not None:
            self._stop_event.set()
            self._thread.join(timeout=1.0)
            w_end = self._read_instant_watts()
            if w_end is not None:
                self._samples.append((self._t_end, w_end))

        if self._source == "linux_powercap":
            total_delta_uj = 0
            for idx, path in enumerate(self._powercap_files):
                try:
                    with open(path, "r", encoding="utf-8") as f:
                        end_uj = int(f.read().strip())
                    delta = end_uj - self._powercap_start_uj[idx]
                    if delta >= 0:
                        total_delta_uj += delta
                except OSError:
                    continue
            total_j = total_delta_uj / 1_000_000.0
            avg_w = total_j / duration
            self.report = EnergyReport(
                power_source=self._source,
                duration_s=duration,
                samples=2,
                avg_power_w=avg_w,
                peak_power_w=avg_w,
                total_energy_j=total_j,
            )
        elif self._samples:
            watts = [w for _, w in self._samples]
            avg_w = sum(watts) / len(watts)
            peak_w = max(watts)
            if len(self._samples) >= 2:
                energy_j = 0.0
                for i in range(1, len(self._samples)):
                    t0, w0 = self._samples[i - 1]
                    t1, w1 = self._samples[i]
                    energy_j += 0.5 * (w0 + w1) * max(t1 - t0, 0.0)
            else:
                energy_j = avg_w * duration
            self.report = EnergyReport(
                power_source=self._source,
                duration_s=duration,
                samples=len(self._samples),
                avg_power_w=avg_w,
                peak_power_w=peak_w,
                total_energy_j=energy_j,
            )
        else:
            self.report = EnergyReport(
                power_source=self._source,
                duration_s=duration,
                samples=0,
                avg_power_w=None,
                peak_power_w=None,
                total_energy_j=None,
            )

        if self._nvml is not None:
            self._nvml.close()
            self._nvml = None
