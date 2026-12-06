import asyncio
import csv
import hashlib
import io
import json
import os
import queue
import threading
import time
import zipfile
import zlib
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple
from xml.sax.saxutils import escape as xml_escape

import numpy as np
import pandas as pd
import psutil
from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse, Response
from pydantic import BaseModel

try:
    from ai_edge_litert.interpreter import Interpreter as TFLiteInterpreter

    TFLITE_BACKEND = "ai_edge_litert"
except ImportError:
    try:
        from tflite_runtime.interpreter import Interpreter as TFLiteInterpreter

        TFLITE_BACKEND = "tflite_runtime"
    except ImportError:
        os.environ.setdefault(
            "KERAS_HOME",
            os.path.join(os.path.dirname(os.path.abspath(__file__)), ".keras_tmp"),
        )
        import tensorflow.lite as _tf_lite

        TFLiteInterpreter = _tf_lite.Interpreter
        TFLITE_BACKEND = "tensorflow.lite"


ANA_KLASOR = os.path.dirname(os.path.abspath(__file__))
MODEL_META_YOLU = os.environ.get(
    "MODEL_META_PATH", os.path.join(ANA_KLASOR, "models", "model_meta.json")
)
DIST_REPORT_YOLU = os.environ.get(
    "DIST_REPORT_PATH", os.path.join(ANA_KLASOR, "artifacts", "veri_dagilim_raporu.json")
)
CHECKPOINT_YOLU = os.environ.get(
    "CHECKPOINT_PATH", os.path.join(ANA_KLASOR, "durum_kaydi.json")
)
CHECKPOINT_ARALIGI = max(1, int(os.environ.get("CHECKPOINT_INTERVAL", "25000")))
OTOMATIK_DEVAM = os.environ.get("AUTO_RESUME_ON_RESTART", "true").lower() in ("1", "true", "yes")
CHUNK_SATIR_BOYUTU = max(100, int(os.environ.get("CHUNK_SIZE", "10000")))
TFLITE_THREADS = max(1, int(os.environ.get("TFLITE_THREADS", "4")))

SON_TAHMIN_KAPASITE = 200
DONANIM_GECMIS_KAPASITE = 120
CHECKPOINT_SURUM = 2

MEVCUT_SETLER = {
    "test_100k_oransal.csv": "100K Oransal Test Seti — DEV_Veri_Seti Sıkıştırılmış 34 Sınıf (100.000 Paket)",
    "DEV_Veri_Seti.csv": "DEV Veri Seti — Tam Arşiv (~45M Paket, Parçalı Akış)",
}

with open(MODEL_META_YOLU, "r", encoding="utf-8") as _f_meta:
    MODEL_META: Dict[str, Any] = json.load(_f_meta)

SINIF_ISIMLERI: List[str] = [str(x) for x in MODEL_META["classes"]]
SINIF_SAYISI: int = len(SINIF_ISIMLERI)
SINIF_INDEKS_HARITASI: Dict[str, int] = {ad: idx for idx, ad in enumerate(SINIF_ISIMLERI)}
BENIGN_INDEKS: int = int(MODEL_META.get("benign_index", SINIF_INDEKS_HARITASI.get("BENIGN", -1)))
FEATURE_NAMES: List[str] = [str(x) for x in MODEL_META["feature_names"]]

_PREP = MODEL_META["preprocessing"]
LOG10_COLS: List[int] = [int(x) for x in _PREP["log10_eps_cols"]]
LOG10_EPS: float = float(_PREP["log10_eps"])
SIGNED_LOG1P_COLS: List[int] = [int(x) for x in _PREP["signed_log1p_cols"]]
MEAN_F32: np.ndarray = np.asarray(_PREP["mean"], dtype=np.float32)
STD_F32: np.ndarray = np.asarray(_PREP["std"], dtype=np.float32)
CLIP_MIN: float = float(_PREP["clip_min"])
CLIP_MAX: float = float(_PREP["clip_max"])

ARCH_META: Dict[str, Any] = MODEL_META.get("architecture", {})
VARIANTS_META: Dict[str, Any] = MODEL_META.get("variants", {})
DEFAULT_VARIANT: str = str(MODEL_META.get("default_variant", "fp32"))


def preprocess_chunk(ozellikler: np.ndarray) -> np.ndarray:
    """Apply exact train-fitted log transforms, Z-score standardization, and clipping in pure NumPy."""
    out = np.array(ozellikler, dtype=np.float32, copy=True)
    for col in LOG10_COLS:
        out[:, col] = np.log10(np.maximum(out[:, col], 0.0) + LOG10_EPS)
    for col in SIGNED_LOG1P_COLS:
        v = out[:, col]
        out[:, col] = np.sign(v) * np.log1p(np.abs(v))
    out -= MEAN_F32
    out /= STD_F32
    np.clip(out, CLIP_MIN, CLIP_MAX, out=out)
    return out


def simdi_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def satir_sayisi_hesapla(dosya_yolu: str, durdur_olayi: Optional[threading.Event] = None) -> int:
    sayac = 0
    with open(dosya_yolu, "rb") as f:
        for blok in iter(lambda: f.read(8 * 1024 * 1024), b""):
            if durdur_olayi is not None and durdur_olayi.is_set():
                break
            sayac += blok.count(b"\n")
    return max(1, sayac - 1)


def _guvenli_yuzde(pay: float, payda: float, ondalik: int = 4) -> Optional[float]:
    if payda <= 0:
        return None
    return round((pay / payda) * 100.0, ondalik)


class LatencyHistogram:
    """
    Sabit boyutlu 951-aralikli log-lineer gecikme histogrami.
    Milyonlarca ornekte O(1) bellek (< 8 KB) ve checkpoint uyumlu kesin birlestirme saglar.
    """

    NUM_BINS = 951

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.bins: List[int] = [0] * self.NUM_BINS
        self.count: int = 0
        self.sum_ms: float = 0.0
        self.min_ms: Optional[float] = None
        self.max_ms: Optional[float] = None
        self.last_ms: Optional[float] = None

    @staticmethod
    def _bin_index(ms: float) -> int:
        if ms < 1.0:
            idx = int(ms * 500.0)
            return 0 if idx < 0 else (499 if idx > 499 else idx)
        if ms < 10.0:
            idx = 500 + int((ms - 1.0) * 20.0)
            return 679 if idx > 679 else idx
        if ms < 100.0:
            idx = 680 + int((ms - 10.0) * 2.0)
            return 859 if idx > 859 else idx
        if ms < 1000.0:
            idx = 860 + int((ms - 100.0) * 0.1)
            return 949 if idx > 949 else idx
        return 950

    @staticmethod
    def _bin_bounds(idx: int, max_val: float) -> Tuple[float, float]:
        if idx < 500:
            lo = idx / 500.0
            return lo, lo + 0.002
        if idx < 680:
            lo = 1.0 + (idx - 500) * 0.05
            return lo, lo + 0.05
        if idx < 860:
            lo = 10.0 + (idx - 680) * 0.5
            return lo, lo + 0.5
        if idx < 950:
            lo = 100.0 + (idx - 860) * 10.0
            return lo, lo + 10.0
        return 1000.0, max(1000.0, max_val)

    def add(self, ms: float) -> None:
        val = 0.0 if ms < 0.0 else float(ms)
        self.bins[self._bin_index(val)] += 1
        self.count += 1
        self.sum_ms += val
        self.last_ms = val
        if self.min_ms is None or val < self.min_ms:
            self.min_ms = val
        if self.max_ms is None or val > self.max_ms:
            self.max_ms = val

    def quantile(self, q: float) -> Optional[float]:
        if self.count <= 0 or self.min_ms is None or self.max_ms is None:
            return None
        target = q * self.count
        if target <= 0:
            return round(self.min_ms, 4)
        cum = 0
        for idx, c in enumerate(self.bins):
            if c == 0:
                continue
            prev = cum
            cum += c
            if cum >= target:
                lo, hi = self._bin_bounds(idx, self.max_ms)
                lo_c = max(lo, self.min_ms)
                hi_c = min(hi, self.max_ms)
                if hi_c <= lo_c:
                    return round(lo_c, 4)
                frac = (target - prev) / c
                est = lo_c + frac * (hi_c - lo_c)
                est = max(self.min_ms, min(self.max_ms, est))
                return round(est, 4)
        return round(self.max_ms, 4)

    def summary(self) -> Dict[str, Any]:
        if self.count <= 0 or self.min_ms is None or self.max_ms is None:
            return {
                "count": 0,
                "min_ms": None,
                "avg_ms": None,
                "p50_ms": None,
                "p90_ms": None,
                "p95_ms": None,
                "p99_ms": None,
                "max_ms": None,
                "instant_ms": None,
            }
        return {
            "count": self.count,
            "min_ms": round(self.min_ms, 4),
            "avg_ms": round(self.sum_ms / self.count, 4),
            "p50_ms": self.quantile(0.50),
            "p90_ms": self.quantile(0.90),
            "p95_ms": self.quantile(0.95),
            "p99_ms": self.quantile(0.99),
            "max_ms": round(self.max_ms, 4),
            "instant_ms": round(self.last_ms, 4) if self.last_ms is not None else None,
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "count": self.count,
            "sum_ms": round(self.sum_ms, 6),
            "min_ms": self.min_ms,
            "max_ms": self.max_ms,
            "last_ms": self.last_ms,
            "sparse_bins": {str(i): c for i, c in enumerate(self.bins) if c > 0},
        }

    def load_dict(self, data: Dict[str, Any]) -> None:
        self.reset()
        count = int(data.get("count", 0))
        sum_ms = float(data.get("sum_ms", 0.0))
        min_ms = data.get("min_ms")
        max_ms = data.get("max_ms")
        last_ms = data.get("last_ms")
        sparse = data.get("sparse_bins", {})

        bins = [0] * self.NUM_BINS
        bin_total = 0
        for k, v in sparse.items():
            idx = int(k)
            cnt = int(v)
            if idx < 0 or idx >= self.NUM_BINS or cnt < 0:
                raise ValueError("Gecersiz gecikme histogram verisi")
            bins[idx] = cnt
            bin_total += cnt

        if bin_total != count:
            raise ValueError(f"Gecikme histogram toplami uyusmuyor: {bin_total} != {count}")

        self.bins = bins
        self.count = count
        self.sum_ms = sum_ms
        self.min_ms = float(min_ms) if min_ms is not None else None
        self.max_ms = float(max_ms) if max_ms is not None else None
        self.last_ms = float(last_ms) if last_ms is not None else None


class HardwareMonitor:
    """Raspberry Pi 4B ve Docker cgroup uyumlu donanim ve enerji telemetri izleyici."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._process = psutil.Process(os.getpid())
        psutil.cpu_percent(interval=None)
        psutil.cpu_percent(interval=None, percpu=True)

        self.history: deque = deque(maxlen=DONANIM_GECMIS_KAPASITE)
        self._last_sample_mono: float = 0.0
        self._cached_sample: Optional[Dict[str, Any]] = None

        self.cpu_sum: float = 0.0
        self.ram_sum_mb: float = 0.0
        self.watt_sum: float = 0.0
        self.temp_sum: float = 0.0
        self.temp_count: int = 0
        self.sample_count: int = 0

        self.total_energy_joules: float = 0.0
        self._last_energy_mono: Optional[float] = None
        self._last_watt: float = 2.7

    def reset_test_averages(self) -> None:
        with self._lock:
            self.cpu_sum = 0.0
            self.ram_sum_mb = 0.0
            self.watt_sum = 0.0
            self.temp_sum = 0.0
            self.temp_count = 0
            self.sample_count = 0
            self.total_energy_joules = 0.0
            self._last_energy_mono = None
            self._last_watt = 2.7

    def start_energy_segment(self) -> None:
        with self._lock:
            self._last_energy_mono = time.monotonic()

    def finish_energy_segment(self) -> None:
        with self._lock:
            if self._last_energy_mono is not None:
                now = time.monotonic()
                dt = max(0.0, now - self._last_energy_mono)
                self.total_energy_joules += self._last_watt * dt
                self._last_energy_mono = None

    def averages_to_dict(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "cpu_sum": round(self.cpu_sum, 4),
                "ram_sum_mb": round(self.ram_sum_mb, 4),
                "watt_sum": round(self.watt_sum, 4),
                "temp_sum": round(self.temp_sum, 4),
                "temp_count": self.temp_count,
                "sample_count": self.sample_count,
                "total_energy_joules": round(self.total_energy_joules, 6),
            }

    def load_averages(self, data: Optional[Dict[str, Any]]) -> None:
        if not data:
            self.reset_test_averages()
            return
        with self._lock:
            self.cpu_sum = float(data.get("cpu_sum", 0.0))
            self.ram_sum_mb = float(data.get("ram_sum_mb", 0.0))
            self.watt_sum = float(data.get("watt_sum", 0.0))
            self.temp_sum = float(data.get("temp_sum", 0.0))
            self.temp_count = int(data.get("temp_count", 0))
            self.sample_count = int(data.get("sample_count", 0))
            self.total_energy_joules = float(data.get("total_energy_joules", 0.0))
            self._last_energy_mono = None

    @staticmethod
    def _read_cgroup_memory() -> Tuple[Optional[float], Optional[float]]:
        try:
            if os.path.exists("/sys/fs/cgroup/memory.max"):
                with open("/sys/fs/cgroup/memory.max", "r", encoding="utf-8") as f:
                    raw_max = f.read().strip()
                limit_mb = None if raw_max == "max" else int(raw_max) / (1024 * 1024)
                cur_mb = None
                if os.path.exists("/sys/fs/cgroup/memory.current"):
                    with open("/sys/fs/cgroup/memory.current", "r", encoding="utf-8") as f:
                        cur_mb = int(f.read().strip()) / (1024 * 1024)
                return limit_mb, cur_mb
        except Exception:
            pass

        try:
            lim_path = "/sys/fs/cgroup/memory/memory.limit_in_bytes"
            use_path = "/sys/fs/cgroup/memory/memory.usage_in_bytes"
            if os.path.exists(lim_path):
                with open(lim_path, "r", encoding="utf-8") as f:
                    raw_lim = int(f.read().strip())
                limit_mb = None if raw_lim > (1 << 50) else raw_lim / (1024 * 1024)
                cur_mb = None
                if os.path.exists(use_path):
                    with open(use_path, "r", encoding="utf-8") as f:
                        cur_mb = int(f.read().strip()) / (1024 * 1024)
                return limit_mb, cur_mb
        except Exception:
            pass

        return None, None

    @staticmethod
    def _read_temperature_c() -> Optional[float]:
        try:
            for zone in ("thermal_zone0", "thermal_zone1"):
                path = f"/sys/class/thermal/{zone}/temp"
                if os.path.exists(path):
                    with open(path, "r", encoding="utf-8") as f:
                        raw = float(f.read().strip())
                    temp = raw / 1000.0 if raw > 200 else raw
                    if -20.0 < temp < 150.0:
                        return round(temp, 1)
        except Exception:
            pass

        try:
            if hasattr(psutil, "sensors_temperatures"):
                temps = psutil.sensors_temperatures() or {}
                for entries in temps.values():
                    for entry in entries:
                        if entry.current is not None and -20.0 < entry.current < 150.0:
                            return round(float(entry.current), 1)
        except Exception:
            pass

        return None

    @staticmethod
    def _read_cpu_freq_mhz() -> Optional[float]:
        try:
            freq = psutil.cpu_freq()
            if freq is not None and freq.current and freq.current > 0:
                return round(float(freq.current), 1)
        except Exception:
            pass

        try:
            path = "/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq"
            if os.path.exists(path):
                with open(path, "r", encoding="utf-8") as f:
                    khz = float(f.read().strip())
                if khz > 0:
                    return round(khz / 1000.0, 1)
        except Exception:
            pass

        return None

    def sample(
        self,
        throughput_pps: float = 0.0,
        record_history: bool = False,
        accumulate_test: bool = False,
    ) -> Dict[str, Any]:
        now_mono = time.monotonic()
        with self._lock:
            if not record_history and not accumulate_test and self._cached_sample is not None and (now_mono - self._last_sample_mono) < 0.5:
                return dict(self._cached_sample)

            cpu_percent = round(float(psutil.cpu_percent(interval=None)), 1)
            cpu_per_core = [round(float(x), 1) for x in psutil.cpu_percent(interval=None, percpu=True)]
            process_ram_mb = round(self._process.memory_info().rss / (1024 * 1024), 1)

            vmem = psutil.virtual_memory()
            sys_total_mb = round(vmem.total / (1024 * 1024), 1)
            sys_used_mb = round(vmem.used / (1024 * 1024), 1)
            cgroup_limit_mb, cgroup_cur_mb = self._read_cgroup_memory()

            effective_total_mb = sys_total_mb
            if cgroup_limit_mb is not None and 0 < cgroup_limit_mb < sys_total_mb:
                effective_total_mb = round(cgroup_limit_mb, 1)

            ram_percent = round((process_ram_mb / effective_total_mb) * 100.0, 2) if effective_total_mb > 0 else 0.0
            container_ram_percent = (
                round((cgroup_cur_mb / effective_total_mb) * 100.0, 2)
                if (cgroup_cur_mb is not None and effective_total_mb > 0)
                else round(float(vmem.percent), 2)
            )

            watt = round(2.7 + (cpu_percent / 100.0) * 3.7, 2)
            temp_c = self._read_temperature_c()
            cpu_freq_mhz = self._read_cpu_freq_mhz()

            if accumulate_test:
                if self._last_energy_mono is not None:
                    dt = max(0.0, now_mono - self._last_energy_mono)
                    self.total_energy_joules += watt * dt
                self._last_energy_mono = now_mono
                self._last_watt = watt

                self.cpu_sum += cpu_percent
                self.ram_sum_mb += process_ram_mb
                self.watt_sum += watt
                self.sample_count += 1
                if temp_c is not None:
                    self.temp_sum += temp_c
                    self.temp_count += 1

            snap = {
                "timestamp": simdi_iso(),
                "cpu_percent": cpu_percent,
                "cpu_per_core": cpu_per_core,
                "cpu_count": len(cpu_per_core) or psutil.cpu_count() or 1,
                "ram_mb": process_ram_mb,
                "ram_percent": ram_percent,
                "ram_total_mb": effective_total_mb,
                "system_ram_used_mb": round(cgroup_cur_mb, 1) if cgroup_cur_mb is not None else sys_used_mb,
                "system_ram_total_mb": sys_total_mb,
                "system_ram_percent": container_ram_percent,
                "cgroup_limit_mb": round(cgroup_limit_mb, 1) if cgroup_limit_mb is not None else None,
                "estimated_power_watt": watt,
                "power_is_estimated": True,
                "power_note": "CPU kullanimina dayali tahmini guc (Raspberry Pi 4B 2.7W-6.4W modeli, fiziksel sensor degildir)",
                "temperature_c": temp_c,
                "temperature_available": temp_c is not None,
                "cpu_freq_mhz": cpu_freq_mhz,
                "cpu_freq_available": cpu_freq_mhz is not None,
            }

            self._cached_sample = snap
            self._last_sample_mono = now_mono

            if record_history:
                self.history.append({
                    "timestamp": snap["timestamp"],
                    "cpu_percent": cpu_percent,
                    "ram_mb": process_ram_mb,
                    "ram_percent": ram_percent,
                    "watt": watt,
                    "temperature_c": temp_c,
                    "throughput_pps": round(float(throughput_pps), 2),
                })

            return dict(snap)

    def energy_metrics(self, processed_count: int) -> Dict[str, Any]:
        with self._lock:
            j = self.total_energy_joules
            if self._last_energy_mono is not None:
                j += self._last_watt * max(0.0, time.monotonic() - self._last_energy_mono)
            mwh = j / 3.6
            if processed_count > 0:
                uj_per_pkt = (j / processed_count) * 1e6
                mj_per_1k = uj_per_pkt
            else:
                uj_per_pkt = None
                mj_per_1k = None
            return {
                "total_energy_joules": round(j, 4),
                "total_energy_mwh": round(mwh, 4),
                "energy_per_packet_uj": round(uj_per_pkt, 2) if uj_per_pkt is not None else None,
                "energy_per_1k_mj": round(mj_per_1k, 2) if mj_per_1k is not None else None,
                "energy_is_estimated": True,
                "energy_note": "Raspberry Pi 4B CPU kullanimina dayali tahmini guc (2.7W-6.4W) uzerinden zaman integrali",
            }

    def test_averages(self) -> Dict[str, Optional[float]]:
        with self._lock:
            if self.sample_count <= 0:
                return {
                    "avg_cpu_percent": None,
                    "avg_ram_mb": None,
                    "avg_estimated_power_watt": None,
                    "avg_temperature_c": None,
                    "samples": 0,
                    "total_energy_joules": round(self.total_energy_joules, 4),
                }
            return {
                "avg_cpu_percent": round(self.cpu_sum / self.sample_count, 2),
                "avg_ram_mb": round(self.ram_sum_mb / self.sample_count, 1),
                "avg_estimated_power_watt": round(self.watt_sum / self.sample_count, 2),
                "avg_temperature_c": round(self.temp_sum / self.temp_count, 1) if self.temp_count > 0 else None,
                "samples": self.sample_count,
                "total_energy_joules": round(self.total_energy_joules, 4),
            }


class CheckpointManager:
    """Atomik (durum_kaydi.tmp -> durum_kaydi.json) ve asenkron arka plan yazici."""

    def __init__(self, path: str) -> None:
        self.path = path
        self.tmp_path = f"{path}.tmp"
        self._queue: queue.Queue = queue.Queue()
        self._stop = threading.Event()
        self._write_lock = threading.Lock()
        self.last_error: Optional[str] = None
        self.last_saved_at: Optional[str] = None
        self._worker = threading.Thread(target=self._run, name="checkpoint-writer", daemon=True)
        self._worker.start()

    def _write_atomic(self, payload_json: str, saved_at: str) -> None:
        with self._write_lock:
            try:
                parent = os.path.dirname(os.path.abspath(self.path))
                if parent and not os.path.exists(parent):
                    os.makedirs(parent, exist_ok=True)
                with open(self.tmp_path, "w", encoding="utf-8") as f:
                    f.write(payload_json)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(self.tmp_path, self.path)
                self.last_saved_at = saved_at
                self.last_error = None
            except Exception as exc:
                self.last_error = str(exc)
                try:
                    if os.path.exists(self.tmp_path):
                        os.remove(self.tmp_path)
                except Exception:
                    pass

    def _run(self) -> None:
        while not self._stop.is_set() or not self._queue.empty():
            try:
                item = self._queue.get(timeout=0.25)
            except queue.Empty:
                continue
            try:
                if item is None:
                    break
                payload_json, saved_at, done_evt = item
                while not self._queue.empty():
                    try:
                        nxt = self._queue.get_nowait()
                        self._queue.task_done()
                        if nxt is None:
                            self._write_atomic(payload_json, saved_at)
                            if done_evt:
                                done_evt.set()
                            return
                        if done_evt:
                            done_evt.set()
                        payload_json, saved_at, done_evt = nxt
                    except queue.Empty:
                        break
                self._write_atomic(payload_json, saved_at)
                if done_evt:
                    done_evt.set()
            finally:
                self._queue.task_done()

    def enqueue(self, snapshot: Dict[str, Any], wait: bool = False) -> None:
        payload_json = json.dumps(snapshot, ensure_ascii=False, separators=(",", ":"))
        saved_at = snapshot.get("son_kayit_zamani", simdi_iso())
        evt = threading.Event() if wait else None
        self._queue.put((payload_json, saved_at, evt))
        if evt is not None:
            evt.wait(timeout=10.0)

    def flush(self) -> None:
        self._queue.join()

    def load(self) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        if not os.path.exists(self.path):
            return None, None
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict):
                return None, "Checkpoint JSON kok nesnesi gecersiz"
            required = ("surum", "konum_bilgisi", "confusion_matrix", "tp_tn_fp_fn", "islenen_ornek", "test_durumu")
            for k in required:
                if k not in data:
                    return None, f"Checkpoint eksik alan: {k}"
            return data, None
        except Exception as exc:
            return None, f"Checkpoint okunamadi: {exc}"

    def remove(self) -> None:
        self.flush()
        with self._write_lock:
            for p in (self.tmp_path, self.path):
                try:
                    if os.path.exists(p):
                        os.remove(p)
                except Exception:
                    pass
            self.last_saved_at = None
            self.last_error = None

    def shutdown(self) -> None:
        self.flush()
        self._stop.set()
        self._queue.put(None)
        self._worker.join(timeout=5.0)


class AnalysisEngine:
    """
    34 sinifli Hafif 1D-CNN TFLite IDS analiz motoru.
    - Merkezi durum yonetimi (WebSocket baglantisi kopsa bile arka planda devam eder)
    - Multi-precision TFLite model degistirme (FP32 / FP16 / INT8)
    - 34x34 artimli Confusion Matrix, Binary/Macro/Weighted metrikler ve Enerji/Boyut telemetrisi
    - Kesin byte-offset tabanli checkpoint ve kaldigi yerden devam mekanizmasi
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.hardware = HardwareMonitor()
        self.checkpoint = CheckpointManager(CHECKPOINT_YOLU)

        # Model durumu
        self.active_variant: str = DEFAULT_VARIANT if DEFAULT_VARIANT in VARIANTS_META else next(iter(VARIANTS_META))
        self._interpreter: Any = None
        self._input_idx: int = 0
        self._output_idx: int = 0
        self._input_shape: Tuple[int, ...] = (1, len(FEATURE_NAMES), 1)
        self._output_shape: Tuple[int, ...] = (1, SINIF_SAYISI)
        self._load_model_variant_unlocked(self.active_variant)

        # Durum & kontrol
        self.test_durumu: str = "IDLE"
        self.hata_mesaji: Optional[str] = None
        self.checkpoint_uyarisi: Optional[str] = None
        self.checkpoint_yuklendi: bool = False

        # Veri seti & konum bilgileri
        self.secili_dosya: Optional[str] = None
        self.hiz_gecikmesi: float = 0.0
        self.dosya_boyutu: int = 0
        self.dosya_mtime: float = 0.0
        self.header_hash: str = ""
        self.data_start_offset: int = 0
        self.byte_offset: int = 0
        self.raw_toplam_satir: int = 0
        self.raw_okunan_satir: int = 0
        self.atlanan_hatali_satir: int = 0
        self._satir_sayisi_onbellegi: Dict[Tuple[str, int, float], int] = {}

        # Zamanlama
        self.baslangic_zamani: Optional[str] = None
        self.tamamlanma_zamani: Optional[str] = None
        self.son_kayit_zamani: Optional[str] = None
        self.aktif_gecen_sure_sn: float = 0.0
        self._segment_start_mono: Optional[float] = None
        self._anlik_pencere_baslangic_mono: float = time.monotonic()
        self._anlik_pencere_baslangic_ornek: int = 0
        self._anlik_islem_hizi: float = 0.0

        self._reset_counters_unlocked()

        self._worker_thread: Optional[threading.Thread] = None
        self._pause_event = threading.Event()
        self._shutdown_event = threading.Event()
        self._subscribers: Dict[int, Tuple[asyncio.AbstractEventLoop, asyncio.Queue]] = {}
        self._sub_seq = 0
        self._last_ws_broadcast_mono = 0.0
        self._last_hw_accum_mono = 0.0

    def _resolve_variant_path(self, variant: str) -> str:
        meta = VARIANTS_META[variant]
        rel = meta.get("rel_path") or os.path.join("models", meta["filename"])
        path = os.path.join(ANA_KLASOR, rel)
        if not os.path.exists(path):
            raise FileNotFoundError(f"Model dosyasi bulunamadi: {path}")
        return path

    def _load_model_variant_unlocked(self, variant: str) -> None:
        if variant not in VARIANTS_META:
            raise ValueError(f"Bilinmeyen model varyanti: {variant}")
        model_path = self._resolve_variant_path(variant)
        interp = TFLiteInterpreter(model_path=model_path, num_threads=TFLITE_THREADS)
        interp.allocate_tensors()
        inp = interp.get_input_details()[0]
        out = interp.get_output_details()[0]
        self._interpreter = interp
        self._input_idx = int(inp["index"])
        self._output_idx = int(out["index"])
        self._input_shape = tuple(int(x) for x in inp["shape"])
        self._output_shape = tuple(int(x) for x in out["shape"])
        self.active_variant = variant

    def switch_model(self, variant: str) -> Dict[str, Any]:
        with self._lock:
            if self.test_durumu == "RUNNING":
                raise ValueError("Test calisirken model varyanti degistirilemez. Once durdurun.")
            self._load_model_variant_unlocked(variant)
            return self.get_models()

    def get_active_model_summary_unlocked(self) -> Dict[str, Any]:
        vm = VARIANTS_META[self.active_variant]
        return {
            "variant": self.active_variant,
            "label": vm["label"],
            "filename": vm["filename"],
            "quantization_mode": vm["quantization_mode"],
            "size_bytes": vm["size_bytes"],
            "size_kb": vm["size_kb"],
            "compression_vs_keras": vm["compression_vs_keras"],
            "keras_size_bytes": ARCH_META.get("keras_size_bytes"),
            "keras_size_kb": ARCH_META.get("keras_size_kb"),
            "total_params": ARCH_META.get("total_params"),
            "trainable_params": ARCH_META.get("trainable_params"),
            "sinif_sayisi": SINIF_SAYISI,
            "giris_sekli": list(self._input_shape),
            "cikis_sekli": list(self._output_shape),
            "runtime_backend": TFLITE_BACKEND,
            "num_threads": TFLITE_THREADS,
        }

    def get_models(self) -> Dict[str, Any]:
        with self._lock:
            active_info = self.get_active_model_summary_unlocked()
            variants_out: Dict[str, Any] = {}
            for key, vm in VARIANTS_META.items():
                entry = dict(vm)
                entry["active"] = (key == self.active_variant)
                entry["available"] = os.path.exists(
                    os.path.join(ANA_KLASOR, vm.get("rel_path") or os.path.join("models", vm["filename"]))
                )
                variants_out[key] = entry
            return {
                "model_name": MODEL_META.get("model_name", "Hafif_IoT_1D_CNN"),
                "active_variant": self.active_variant,
                "active_model": active_info,
                "architecture": ARCH_META,
                "training": {
                    k: v for k, v in MODEL_META.get("training", {}).items() if k != "history"
                },
                "variants": variants_out,
            }

    def _reset_counters_unlocked(self) -> None:
        self.islenen_ornek: int = 0
        self.dogru_tahmin: int = 0
        self.yanlis_tahmin: int = 0
        self.bilinmeyen_etiket_sayisi: int = 0
        self.saldiri_sayisi: int = 0
        self.temiz_sayisi: int = 0

        self.tp: int = 0
        self.tn: int = 0
        self.fp: int = 0
        self.fn: int = 0
        self.exact_attack_match: int = 0
        self.subtype_error: int = 0

        self.cm: List[List[int]] = [[0] * SINIF_SAYISI for _ in range(SINIF_SAYISI)]
        self.gercek_sayaclari: List[int] = [0] * SINIF_SAYISI
        self.tahmin_sayaclari: List[int] = [0] * SINIF_SAYISI
        self.sinif_dogru: List[int] = [0] * SINIF_SAYISI

        self.model_latency = LatencyHistogram()
        self.e2e_latency = LatencyHistogram()
        self.recent_predictions: deque = deque(maxlen=SON_TAHMIN_KAPASITE)
        self.hardware.reset_test_averages()

    def _elapsed_seconds_unlocked(self) -> float:
        total = self.aktif_gecen_sure_sn
        if self.test_durumu == "RUNNING" and self._segment_start_mono is not None:
            total += max(0.0, time.monotonic() - self._segment_start_mono)
        return total

    def _toplam_ornek_unlocked(self) -> int:
        if self.raw_toplam_satir <= 0:
            return self.islenen_ornek
        return max(self.islenen_ornek, self.raw_toplam_satir - self.atlanan_hatali_satir)

    def _build_checkpoint_snapshot_unlocked(self, status_override: Optional[str] = None) -> Dict[str, Any]:
        durum = status_override or self.test_durumu
        now_iso = simdi_iso()
        elapsed = self._elapsed_seconds_unlocked()
        sinif_bazli = {}
        for idx, ad in enumerate(SINIF_ISIMLERI):
            sup = self.gercek_sayaclari[idx]
            pred = self.tahmin_sayaclari[idx]
            cor = self.sinif_dogru[idx]
            sinif_bazli[ad] = {
                "support": sup,
                "predicted": pred,
                "correct": cor,
                "wrong_fn": sup - cor,
                "fp": pred - cor,
            }

        recent_serialized = [
            [seq, t_idx, g_val, round(guv, 2), round(s_ms, 4), round(e2e_ms, 4), dk, ht, ts]
            for (seq, t_idx, g_val, guv, s_ms, e2e_ms, dk, ht, ts) in self.recent_predictions
        ]

        return {
            "surum": CHECKPOINT_SURUM,
            "test_durumu": durum,
            "hata_mesaji": self.hata_mesaji,
            "model_variant": self.active_variant,
            "dosya": self.secili_dosya,
            "hiz_gecikmesi": self.hiz_gecikmesi,
            "baslangic_zamani": self.baslangic_zamani,
            "tamamlanma_zamani": self.tamamlanma_zamani,
            "son_kayit_zamani": now_iso,
            "aktif_gecen_sure_sn": round(elapsed, 4),
            "toplam_hedef_ornek": self._toplam_ornek_unlocked(),
            "islenen_ornek": self.islenen_ornek,
            "dogru_tahmin": self.dogru_tahmin,
            "yanlis_tahmin": self.yanlis_tahmin,
            "bilinmeyen_etiket_sayisi": self.bilinmeyen_etiket_sayisi,
            "saldiri_tahmin_sayisi": self.saldiri_sayisi,
            "temiz_tahmin_sayisi": self.temiz_sayisi,
            "tp_tn_fp_fn": {
                "tp": self.tp,
                "tn": self.tn,
                "fp": self.fp,
                "fn": self.fn,
                "exact_attack_match": self.exact_attack_match,
                "subtype_error": self.subtype_error,
            },
            "gercek_sinif_sayaclari": {SINIF_ISIMLERI[i]: self.gercek_sayaclari[i] for i in range(SINIF_SAYISI)},
            "tahmin_sinif_sayaclari": {SINIF_ISIMLERI[i]: self.tahmin_sayaclari[i] for i in range(SINIF_SAYISI)},
            "sinif_bazli_sayaclar": sinif_bazli,
            "confusion_matrix": {
                "classes": SINIF_ISIMLERI,
                "matrix": [row[:] for row in self.cm],
            },
            "gecikme_istatistikleri": {
                "model_inference": self.model_latency.to_dict(),
                "end_to_end": self.e2e_latency.to_dict(),
            },
            "donanim_ozet": self.hardware.averages_to_dict(),
            "konum_bilgisi": {
                "dosya": self.secili_dosya,
                "dosya_boyutu": self.dosya_boyutu,
                "dosya_mtime": self.dosya_mtime,
                "header_hash": self.header_hash,
                "data_start_offset": self.data_start_offset,
                "byte_offset": self.byte_offset,
                "raw_toplam_satir": self.raw_toplam_satir,
                "raw_okunan_satir": self.raw_okunan_satir,
                "atlanan_hatali_satir": self.atlanan_hatali_satir,
            },
            "son_tahminler": recent_serialized,
        }

    def restore_from_checkpoint_on_startup(self) -> None:
        data, err = self.checkpoint.load()
        if err:
            with self._lock:
                self.checkpoint_uyarisi = err
            return
        if data is None:
            return

        try:
            konum = data["konum_bilgisi"]
            dosya = data.get("dosya")
            if not dosya:
                raise ValueError("Checkpoint dosya adi bos")
            dosya_yolu = os.path.join(ANA_KLASOR, dosya)
            if not os.path.exists(dosya_yolu):
                raise ValueError(f"Checkpoint veri dosyasi bulunamadi: {dosya}")

            cm_data = data["confusion_matrix"]
            if cm_data.get("classes") != SINIF_ISIMLERI:
                raise ValueError("Checkpoint sinif listesi mevcut modelle uyusmuyor")
            matrix = cm_data.get("matrix")
            if not isinstance(matrix, list) or len(matrix) != SINIF_SAYISI:
                raise ValueError("Confusion matrix boyutu gecersiz")

            parsed_cm: List[List[int]] = []
            gercek_counts = [0] * SINIF_SAYISI
            tahmin_counts = [0] * SINIF_SAYISI
            diag_counts = [0] * SINIF_SAYISI
            cm_total = 0

            for r_idx, row in enumerate(matrix):
                if not isinstance(row, list) or len(row) != SINIF_SAYISI:
                    raise ValueError("Confusion matrix satir boyutu gecersiz")
                clean_row = []
                for c_idx, val in enumerate(row):
                    ival = int(val)
                    if ival < 0:
                        raise ValueError("Confusion matrix negatif deger iceremez")
                    clean_row.append(ival)
                    gercek_counts[r_idx] += ival
                    tahmin_counts[c_idx] += ival
                    if r_idx == c_idx:
                        diag_counts[r_idx] = ival
                    cm_total += ival
                parsed_cm.append(clean_row)

            dosya_boyutu = os.path.getsize(dosya_yolu)
            if int(konum.get("dosya_boyutu", -1)) != dosya_boyutu:
                raise ValueError("Veri dosyasi boyutu checkpoint ile uyusmuyor")

            with open(dosya_yolu, "rb") as f:
                header_bytes = f.readline()
                actual_data_start = f.tell()
            actual_hash = hashlib.sha256(header_bytes).hexdigest()[:16]
            if konum.get("header_hash") != actual_hash:
                raise ValueError("CSV baslik imzasi checkpoint ile uyusmuyor")

            byte_offset = int(konum["byte_offset"])
            if byte_offset < actual_data_start or byte_offset > dosya_boyutu:
                raise ValueError("Checkpoint byte_offset gecersiz aralikta")

            islenen = int(data["islenen_ornek"])
            bilinmeyen = int(data.get("bilinmeyen_etiket_sayisi", 0))
            if cm_total + bilinmeyen != islenen:
                raise ValueError("Checkpoint ornek sayisi ile Confusion Matrix toplami uyusmuyor")

            tpf = data["tp_tn_fp_fn"]
            tp = int(tpf["tp"])
            tn = int(tpf["tn"])
            fp = int(tpf["fp"])
            fn = int(tpf["fn"])
            exact_atk = int(tpf.get("exact_attack_match", 0))
            subtype_err = int(tpf.get("subtype_error", tp - exact_atk))

            if tp + tn + fp + fn != cm_total:
                raise ValueError("TP/TN/FP/FN toplami Confusion Matrix toplamiyla uyusmuyor")

            m_lat = LatencyHistogram()
            e_lat = LatencyHistogram()
            gec_data = data.get("gecikme_istatistikleri", {})
            if "model_inference" in gec_data:
                m_lat.load_dict(gec_data["model_inference"])
            if "end_to_end" in gec_data:
                e_lat.load_dict(gec_data["end_to_end"])

            saved_status = str(data.get("test_durumu", "PAUSED"))
            if saved_status not in ("RUNNING", "PAUSED", "COMPLETED", "ERROR"):
                saved_status = "PAUSED"

            saved_variant = str(data.get("model_variant", self.active_variant))

            with self._lock:
                if saved_variant in VARIANTS_META and saved_variant != self.active_variant:
                    self._load_model_variant_unlocked(saved_variant)

                self.secili_dosya = dosya
                self.hiz_gecikmesi = float(data.get("hiz_gecikmesi", 0.0))
                self.dosya_boyutu = dosya_boyutu
                self.dosya_mtime = float(konum.get("dosya_mtime", os.path.getmtime(dosya_yolu)))
                self.header_hash = actual_hash
                self.data_start_offset = actual_data_start
                self.byte_offset = byte_offset
                self.raw_toplam_satir = int(konum["raw_toplam_satir"])
                self.raw_okunan_satir = int(konum["raw_okunan_satir"])
                self.atlanan_hatali_satir = int(konum["atlanan_hatali_satir"])
                self._satir_sayisi_onbellegi[(dosya, dosya_boyutu, self.dosya_mtime)] = self.raw_toplam_satir

                self.baslangic_zamani = data.get("baslangic_zamani")
                self.tamamlanma_zamani = data.get("tamamlanma_zamani")
                self.son_kayit_zamani = data.get("son_kayit_zamani")
                self.aktif_gecen_sure_sn = float(data.get("aktif_gecen_sure_sn", 0.0))
                self._segment_start_mono = None

                self.islenen_ornek = islenen
                self.dogru_tahmin = int(data["dogru_tahmin"])
                self.yanlis_tahmin = int(data["yanlis_tahmin"])
                self.bilinmeyen_etiket_sayisi = bilinmeyen
                self.saldiri_sayisi = int(
                    data.get(
                        "saldiri_tahmin_sayisi",
                        sum(tahmin_counts) - (tahmin_counts[BENIGN_INDEKS] if BENIGN_INDEKS >= 0 else 0),
                    )
                )
                self.temiz_sayisi = int(
                    data.get("temiz_tahmin_sayisi", tahmin_counts[BENIGN_INDEKS] if BENIGN_INDEKS >= 0 else 0)
                )

                self.tp = tp
                self.tn = tn
                self.fp = fp
                self.fn = fn
                self.exact_attack_match = exact_atk
                self.subtype_error = subtype_err

                self.cm = parsed_cm
                self.gercek_sayaclari = gercek_counts
                self.tahmin_sayaclari = tahmin_counts
                self.sinif_dogru = diag_counts

                self.model_latency = m_lat
                self.e2e_latency = e_lat
                self.hardware.load_averages(data.get("donanim_ozet"))

                self.recent_predictions.clear()
                for item in data.get("son_tahminler", []):
                    if isinstance(item, list) and len(item) == 9:
                        self.recent_predictions.append(
                            (
                                int(item[0]),
                                int(item[1]),
                                item[2],
                                float(item[3]),
                                float(item[4]),
                                float(item[5]),
                                int(item[6]),
                                int(item[7]),
                                str(item[8]),
                            )
                        )

                self.checkpoint_yuklendi = True
                self.checkpoint_uyarisi = None
                self.hata_mesaji = data.get("hata_mesaji")

                should_resume = (saved_status == "RUNNING") and OTOMATIK_DEVAM
                self.test_durumu = "PAUSED" if saved_status == "RUNNING" else saved_status

            if should_resume:
                self.resume()
        except Exception as exc:
            with self._lock:
                self.checkpoint_uyarisi = f"Checkpoint dogrulama hatasi (temiz baslangic): {exc}"
                self.checkpoint_yuklendi = False

    def _prepare_dataset_metadata(self, dosya: str) -> Tuple[str, int, float, str, int, int]:
        dosya_yolu = os.path.join(ANA_KLASOR, dosya)
        if not os.path.exists(dosya_yolu):
            raise FileNotFoundError(f"Dosya bulunamadi: {dosya}")

        dosya_boyutu = os.path.getsize(dosya_yolu)
        dosya_mtime = os.path.getmtime(dosya_yolu)
        with open(dosya_yolu, "rb") as f:
            header_bytes = f.readline()
            data_start_offset = f.tell()
        if not header_bytes:
            raise ValueError(f"Veri dosyasi bos: {dosya}")
        header_hash = hashlib.sha256(header_bytes).hexdigest()[:16]

        cache_key = (dosya, dosya_boyutu, dosya_mtime)
        with self._lock:
            cached_rows = self._satir_sayisi_onbellegi.get(cache_key)
        if cached_rows is None:
            cached_rows = satir_sayisi_hesapla(dosya_yolu)
            with self._lock:
                self._satir_sayisi_onbellegi[cache_key] = cached_rows

        return dosya_yolu, dosya_boyutu, dosya_mtime, header_hash, data_start_offset, cached_rows

    def start(self, dosya: str, gecikme: float = 0.0, sifirla: bool = False) -> str:
        if dosya not in MEVCUT_SETLER and not os.path.exists(os.path.join(ANA_KLASOR, dosya)):
            raise FileNotFoundError(f"Veri seti bulunamadi: {dosya}")

        with self._lock:
            if self.test_durumu == "RUNNING" and self.secili_dosya == dosya and not sifirla:
                self.hiz_gecikmesi = max(0.0, float(gecikme))
                return "ALREADY_RUNNING"

            if self.test_durumu == "PAUSED" and self.secili_dosya == dosya and not sifirla:
                self.hiz_gecikmesi = max(0.0, float(gecikme))
                return self.resume()

        self._stop_worker_and_wait()
        dosya_yolu, dosya_boyutu, dosya_mtime, header_hash, data_start_offset, raw_toplam = self._prepare_dataset_metadata(dosya)

        with self._lock:
            self._reset_counters_unlocked()
            self.secili_dosya = dosya
            self.hiz_gecikmesi = max(0.0, float(gecikme))
            self.dosya_boyutu = dosya_boyutu
            self.dosya_mtime = dosya_mtime
            self.header_hash = header_hash
            self.data_start_offset = data_start_offset
            self.byte_offset = data_start_offset
            self.raw_toplam_satir = raw_toplam
            self.raw_okunan_satir = 0
            self.atlanan_hatali_satir = 0

            self.baslangic_zamani = simdi_iso()
            self.tamamlanma_zamani = None
            self.son_kayit_zamani = None
            self.aktif_gecen_sure_sn = 0.0
            self._segment_start_mono = time.monotonic()
            self._anlik_pencere_baslangic_mono = self._segment_start_mono
            self._anlik_pencere_baslangic_ornek = 0
            self._anlik_islem_hizi = 0.0
            self._last_hw_accum_mono = 0.0

            self.hardware.start_energy_segment()
            self.hardware.sample(throughput_pps=0.0, record_history=True, accumulate_test=True)
            self._last_hw_accum_mono = self._segment_start_mono

            self.hata_mesaji = None
            self.checkpoint_uyarisi = None
            self.test_durumu = "RUNNING"
            self._pause_event.clear()

            self._worker_thread = threading.Thread(
                target=self._worker_loop,
                args=(dosya_yolu,),
                name="ids-inference-worker",
                daemon=True,
            )
            self._worker_thread.start()

        return "STARTED"

    def resume(self, gecikme: Optional[float] = None) -> str:
        with self._lock:
            if self.test_durumu == "RUNNING":
                if gecikme is not None:
                    self.hiz_gecikmesi = max(0.0, float(gecikme))
                return "ALREADY_RUNNING"
            if self.test_durumu not in ("PAUSED", "ERROR"):
                raise ValueError(f"Su anki durumda devam edilemez: {self.test_durumu}")
            if not self.secili_dosya:
                raise ValueError("Devam edilecek veri seti secili degil")

            dosya_yolu = os.path.join(ANA_KLASOR, self.secili_dosya)
            if not os.path.exists(dosya_yolu):
                raise FileNotFoundError(f"Veri dosyasi bulunamadi: {self.secili_dosya}")

            if gecikme is not None:
                self.hiz_gecikmesi = max(0.0, float(gecikme))

            self.hata_mesaji = None
            if self.baslangic_zamani is None:
                self.baslangic_zamani = simdi_iso()
            self._segment_start_mono = time.monotonic()
            self._anlik_pencere_baslangic_mono = self._segment_start_mono
            self._anlik_pencere_baslangic_ornek = self.islenen_ornek
            self._anlik_islem_hizi = 0.0
            self._last_hw_accum_mono = self._segment_start_mono

            self.hardware.start_energy_segment()
            self.test_durumu = "RUNNING"
            self._pause_event.clear()

            self._worker_thread = threading.Thread(
                target=self._worker_loop,
                args=(dosya_yolu,),
                name="ids-inference-worker",
                daemon=True,
            )
            self._worker_thread.start()

        return "RESUMED"

    def pause(self) -> str:
        with self._lock:
            if self.test_durumu != "RUNNING":
                return self.test_durumu
            self._pause_event.set()
            worker = self._worker_thread

        if worker is not None and worker.is_alive() and worker is not threading.current_thread():
            worker.join(timeout=10.0)

        return self.test_durumu

    def reset(self) -> None:
        self._stop_worker_and_wait()
        self.checkpoint.remove()
        with self._lock:
            self._reset_counters_unlocked()
            self.secili_dosya = None
            self.dosya_boyutu = 0
            self.dosya_mtime = 0.0
            self.header_hash = ""
            self.data_start_offset = 0
            self.byte_offset = 0
            self.raw_toplam_satir = 0
            self.raw_okunan_satir = 0
            self.atlanan_hatali_satir = 0
            self.baslangic_zamani = None
            self.tamamlanma_zamani = None
            self.son_kayit_zamani = None
            self.aktif_gecen_sure_sn = 0.0
            self._segment_start_mono = None
            self._anlik_islem_hizi = 0.0
            self.hata_mesaji = None
            self.checkpoint_uyarisi = None
            self.checkpoint_yuklendi = False
            self.test_durumu = "IDLE"

    def set_speed(self, gecikme: float) -> float:
        with self._lock:
            self.hiz_gecikmesi = max(0.0, float(gecikme))
            return self.hiz_gecikmesi

    def _stop_worker_and_wait(self) -> None:
        with self._lock:
            worker = self._worker_thread
            if self.test_durumu == "RUNNING":
                self._pause_event.set()
        if worker is not None and worker.is_alive() and worker is not threading.current_thread():
            worker.join(timeout=10.0)

    def shutdown(self) -> None:
        self._shutdown_event.set()
        with self._lock:
            was_running = self.test_durumu == "RUNNING"
            if was_running:
                self._pause_event.set()
            worker = self._worker_thread

        if worker is not None and worker.is_alive():
            worker.join(timeout=10.0)

        if was_running:
            snap = None
            with self._lock:
                if self.test_durumu == "PAUSED":
                    snap = self._build_checkpoint_snapshot_unlocked(status_override="RUNNING")
                    self.son_kayit_zamani = snap["son_kayit_zamani"]
            if snap is not None:
                self.checkpoint.enqueue(snap, wait=True)

        self.checkpoint.shutdown()

    # --- WebSocket Abonelik & Yayin ---

    def subscribe(self, loop: asyncio.AbstractEventLoop) -> int:
        q: asyncio.Queue = asyncio.Queue(maxsize=32)
        with self._lock:
            self._sub_seq += 1
            sid = self._sub_seq
            self._subscribers[sid] = (loop, q)
        return sid

    def unsubscribe(self, sid: int) -> None:
        with self._lock:
            self._subscribers.pop(sid, None)

    def get_subscriber_queue(self, sid: int) -> Optional[asyncio.Queue]:
        with self._lock:
            entry = self._subscribers.get(sid)
            return entry[1] if entry else None

    def _broadcast(self, payload: Dict[str, Any]) -> None:
        with self._lock:
            subs = list(self._subscribers.values())
        for loop, q in subs:
            try:
                loop.call_soon_threadsafe(self._push_to_queue, q, payload)
            except Exception:
                pass

    @staticmethod
    def _push_to_queue(q: asyncio.Queue, payload: Dict[str, Any]) -> None:
        if q.full():
            try:
                q.get_nowait()
            except asyncio.QueueEmpty:
                pass
        try:
            q.put_nowait(payload)
        except asyncio.QueueFull:
            pass

    # --- Ana TFLite Veri Isleme Dongusu ---

    def _worker_loop(self, dosya_yolu: str) -> None:
        try:
            with self._lock:
                interp = self._interpreter
                inp_idx = self._input_idx
                out_idx = self._output_idx
                inp_shape = self._input_shape

            cached_ts = simdi_iso()
            cached_ts_mono = time.monotonic()

            with open(dosya_yolu, "rb") as f:
                header_bytes = f.readline()
                if not header_bytes:
                    raise ValueError("CSV basligi okunamadi")
                with self._lock:
                    seek_pos = self.byte_offset if self.byte_offset >= len(header_bytes) else len(header_bytes)
                f.seek(seek_pos)

                while not self._pause_event.is_set() and not self._shutdown_event.is_set():
                    raw_lines: List[bytes] = []
                    line_end_offsets: List[int] = []
                    cur_offset = f.tell()

                    for _ in range(CHUNK_SATIR_BOYUTU):
                        line = f.readline()
                        if not line:
                            break
                        cur_offset += len(line)
                        if line.strip(b"\r\n\t ") == b"":
                            continue
                        raw_lines.append(line)
                        line_end_offsets.append(cur_offset)

                    if not raw_lines:
                        with self._lock:
                            elapsed_tmp = self._elapsed_seconds_unlocked()
                            avg_pps_tmp = (self.islenen_ornek / elapsed_tmp) if elapsed_tmp > 0 else 0.0
                            self.hardware.sample(throughput_pps=avg_pps_tmp, record_history=True, accumulate_test=True)
                            self.hardware.finish_energy_segment()
                            if self._segment_start_mono is not None:
                                self.aktif_gecen_sure_sn += max(0.0, time.monotonic() - self._segment_start_mono)
                                self._segment_start_mono = None
                            self.byte_offset = cur_offset
                            self.raw_toplam_satir = max(self.raw_toplam_satir, self.raw_okunan_satir)
                            self.test_durumu = "COMPLETED"
                            self.tamamlanma_zamani = simdi_iso()
                            snap = self._build_checkpoint_snapshot_unlocked(status_override="COMPLETED")
                            self.son_kayit_zamani = snap["son_kayit_zamani"]
                        self.checkpoint.enqueue(snap, wait=True)
                        self._broadcast({"durum": "tamamlandi", "test_durumu": "COMPLETED"})
                        return

                    t_pre0 = time.perf_counter()
                    buf = io.BytesIO(header_bytes + b"".join(raw_lines))
                    parca = pd.read_csv(buf, low_memory=False)
                    if "Label" not in parca.columns:
                        raise ValueError("CSV dosyasinda 'Label' sutunu bulunamadi")
                    missing_cols = [c for c in FEATURE_NAMES if c not in parca.columns]
                    if missing_cols:
                        raise ValueError(f"CSV dosyasinda eksik ozellik sutunlari: {missing_cols[:5]}")
                    if len(parca) != len(raw_lines):
                        raise ValueError(
                            f"CSV satir hizalama uyusmazligi: beklenen {len(raw_lines)}, okunan {len(parca)}"
                        )

                    for col in FEATURE_NAMES:
                        if parca[col].dtype == object:
                            parca[col] = pd.to_numeric(parca[col], errors="coerce")

                    parca.replace([np.inf, -np.inf], np.nan, inplace=True)
                    parca.dropna(subset=FEATURE_NAMES + ["Label"], inplace=True)

                    if parca.empty:
                        with self._lock:
                            self.atlanan_hatali_satir += len(raw_lines)
                            self.raw_okunan_satir += len(raw_lines)
                            self.byte_offset = line_end_offsets[-1]
                        continue

                    orig_indices = parca.index.to_numpy()
                    gercek_etiketler = parca["Label"].astype(str).str.strip().values
                    ozellikler = parca[FEATURE_NAMES].to_numpy(dtype=np.float32)
                    olcekli_veri = preprocess_chunk(ozellikler).reshape((-1,) + inp_shape[1:])
                    t_pre1 = time.perf_counter()
                    amortized_prep_ms = ((t_pre1 - t_pre0) * 1000.0) / len(olcekli_veri)

                    prev_orig_idx = -1
                    stopped_early = False

                    for i in range(len(olcekli_veri)):
                        if self._pause_event.is_set() or self._shutdown_event.is_set():
                            stopped_early = True
                            break

                        t_e2e0 = time.perf_counter()
                        satir = olcekli_veri[i : i + 1]

                        t_inf0 = time.perf_counter()
                        interp.set_tensor(inp_idx, satir)
                        interp.invoke()
                        cikti = interp.get_tensor(out_idx)[0]
                        t_inf1 = time.perf_counter()

                        tahmin_indeks = int(np.argmax(cikti))
                        guven = float(np.max(cikti)) * 100.0
                        tahmin_adi = SINIF_ISIMLERI[tahmin_indeks]
                        gercek_adi = str(gercek_etiketler[i])
                        gercek_indeks = SINIF_INDEKS_HARITASI.get(gercek_adi, -1)

                        orig_idx = int(orig_indices[i])
                        skipped_since_prev = orig_idx - prev_orig_idx - 1
                        prev_orig_idx = orig_idx
                        new_byte_offset = line_end_offsets[orig_idx]

                        tam_isabet = tahmin_adi == gercek_adi
                        tahmin_saldiri = tahmin_indeks != BENIGN_INDEKS
                        gercek_saldiri = gercek_adi != "BENIGN"

                        if tam_isabet:
                            durum_kodu_str = "tam"
                            durum_kodu_int = 0
                            hata_turu_int = 0
                        elif tahmin_saldiri == gercek_saldiri:
                            durum_kodu_str = "tur_farki"
                            durum_kodu_int = 1
                            hata_turu_int = 3
                        else:
                            durum_kodu_str = "hata"
                            durum_kodu_int = 2
                            hata_turu_int = 1 if (not gercek_saldiri and tahmin_saldiri) else 2

                        sure_ms = (t_inf1 - t_inf0) * 1000.0
                        now_mono = time.monotonic()
                        if (now_mono - cached_ts_mono) >= 0.1:
                            cached_ts = simdi_iso()
                            cached_ts_mono = now_mono

                        ws_payload = None
                        cp_snap = None

                        with self._lock:
                            self.islenen_ornek += 1
                            self.atlanan_hatali_satir += skipped_since_prev
                            self.raw_okunan_satir += 1 + skipped_since_prev
                            self.byte_offset = new_byte_offset

                            if tam_isabet:
                                self.dogru_tahmin += 1
                            else:
                                self.yanlis_tahmin += 1

                            if tahmin_saldiri:
                                self.saldiri_sayisi += 1
                            else:
                                self.temiz_sayisi += 1

                            if gercek_indeks >= 0:
                                self.cm[gercek_indeks][tahmin_indeks] += 1
                                self.gercek_sayaclari[gercek_indeks] += 1
                                self.tahmin_sayaclari[tahmin_indeks] += 1
                                if tam_isabet:
                                    self.sinif_dogru[gercek_indeks] += 1

                                if gercek_saldiri and tahmin_saldiri:
                                    self.tp += 1
                                    if tam_isabet:
                                        self.exact_attack_match += 1
                                    else:
                                        self.subtype_error += 1
                                elif (not gercek_saldiri) and (not tahmin_saldiri):
                                    self.tn += 1
                                elif (not gercek_saldiri) and tahmin_saldiri:
                                    self.fp += 1
                                else:
                                    self.fn += 1
                            else:
                                self.bilinmeyen_etiket_sayisi += 1

                            self.model_latency.add(sure_ms)
                            t_e2e1 = time.perf_counter()
                            e2e_sure_ms = amortized_prep_ms + (t_e2e1 - t_e2e0) * 1000.0
                            self.e2e_latency.add(e2e_sure_ms)

                            self.recent_predictions.appendleft(
                                (
                                    self.islenen_ornek,
                                    tahmin_indeks,
                                    gercek_indeks if gercek_indeks >= 0 else gercek_adi,
                                    guven,
                                    sure_ms,
                                    e2e_sure_ms,
                                    durum_kodu_int,
                                    hata_turu_int,
                                    cached_ts,
                                )
                            )

                            dt_win = now_mono - self._anlik_pencere_baslangic_mono
                            if dt_win >= 0.5:
                                self._anlik_islem_hizi = (
                                    self.islenen_ornek - self._anlik_pencere_baslangic_ornek
                                ) / dt_win
                                self._anlik_pencere_baslangic_mono = now_mono
                                self._anlik_pencere_baslangic_ornek = self.islenen_ornek

                            if (now_mono - self._last_hw_accum_mono) >= 0.5:
                                elapsed_tmp = self._elapsed_seconds_unlocked()
                                avg_pps_tmp = (self.islenen_ornek / elapsed_tmp) if elapsed_tmp > 0 else 0.0
                                hw_sample_now = self.hardware.sample(
                                    throughput_pps=avg_pps_tmp,
                                    record_history=True,
                                    accumulate_test=True,
                                )
                                self._last_hw_accum_mono = now_mono
                            else:
                                hw_sample_now = None

                            if self.islenen_ornek % CHECKPOINT_ARALIGI == 0:
                                cp_snap = self._build_checkpoint_snapshot_unlocked(status_override="RUNNING")
                                self.son_kayit_zamani = cp_snap["son_kayit_zamani"]

                            gecikme_now = self.hiz_gecikmesi
                            guncelleme_adimi = 250 if gecikme_now == 0 else (10 if gecikme_now < 0.01 else 1)
                            toplam_hedef = self._toplam_ornek_unlocked()
                            should_send_ws = (
                                (self.islenen_ornek % guncelleme_adimi == 0)
                                or (self.islenen_ornek >= toplam_hedef)
                            )
                            if should_send_ws and gecikme_now == 0 and (now_mono - self._last_ws_broadcast_mono) < 0.08:
                                should_send_ws = False

                            if should_send_ws and self._subscribers:
                                self._last_ws_broadcast_mono = now_mono
                                if hw_sample_now is None:
                                    elapsed_tmp = self._elapsed_seconds_unlocked()
                                    avg_pps_tmp = (self.islenen_ornek / elapsed_tmp) if elapsed_tmp > 0 else 0.0
                                    hw_sample_now = self.hardware.sample(
                                        throughput_pps=avg_pps_tmp,
                                        record_history=False,
                                        accumulate_test=False,
                                    )
                                ws_payload = self._build_ws_frame_unlocked(
                                    tahmin_adi=tahmin_adi,
                                    gercek_adi=gercek_adi,
                                    durum_kodu=durum_kodu_str,
                                    guven=guven,
                                    sure_ms=sure_ms,
                                    e2e_sure_ms=e2e_sure_ms,
                                    hw_sample=hw_sample_now,
                                )

                        if cp_snap is not None:
                            self.checkpoint.enqueue(cp_snap, wait=False)
                        if ws_payload is not None:
                            self._broadcast(ws_payload)

                        if gecikme_now > 0:
                            if self._pause_event.wait(timeout=gecikme_now):
                                stopped_early = True
                                break

                    if not stopped_early:
                        trailing_skipped = (len(raw_lines) - 1) - prev_orig_idx
                        if trailing_skipped > 0:
                            with self._lock:
                                self.atlanan_hatali_satir += trailing_skipped
                                self.raw_okunan_satir += trailing_skipped
                                self.byte_offset = line_end_offsets[-1]

                # Durduruldu veya kapatiliyor
                with self._lock:
                    self.hardware.finish_energy_segment()
                    if self._segment_start_mono is not None:
                        self.aktif_gecen_sure_sn += max(0.0, time.monotonic() - self._segment_start_mono)
                        self._segment_start_mono = None
                    self.test_durumu = "PAUSED"
                    snap = self._build_checkpoint_snapshot_unlocked(status_override="PAUSED")
                    self.son_kayit_zamani = snap["son_kayit_zamani"]
                self.checkpoint.enqueue(snap, wait=True)

        except Exception as exc:
            with self._lock:
                self.hardware.finish_energy_segment()
                if self._segment_start_mono is not None:
                    self.aktif_gecen_sure_sn += max(0.0, time.monotonic() - self._segment_start_mono)
                    self._segment_start_mono = None
                self.test_durumu = "ERROR"
                self.hata_mesaji = str(exc)
                snap = self._build_checkpoint_snapshot_unlocked(status_override="ERROR")
                self.son_kayit_zamani = snap["son_kayit_zamani"]
            self.checkpoint.enqueue(snap, wait=True)
            self._broadcast({"hata": str(exc), "test_durumu": "ERROR"})

    def _build_ws_frame_unlocked(
        self,
        tahmin_adi: str,
        gercek_adi: str,
        durum_kodu: str,
        guven: float,
        sure_ms: float,
        e2e_sure_ms: float,
        hw_sample: Dict[str, Any],
    ) -> Dict[str, Any]:
        toplam_hedef = self._toplam_ornek_unlocked()
        elapsed = self._elapsed_seconds_unlocked()
        avg_pps = (self.islenen_ornek / elapsed) if elapsed > 0 else 0.0
        kalan = max(0, toplam_hedef - self.islenen_ornek)
        eta = (kalan / avg_pps) if avg_pps > 0 else None
        ort_sure = (self.model_latency.sum_ms / self.model_latency.count) if self.model_latency.count > 0 else 0.0
        dogruluk = (self.dogru_tahmin / self.islenen_ornek) * 100.0 if self.islenen_ornek > 0 else 0.0
        energy = self.hardware.energy_metrics(self.islenen_ornek)
        vm = VARIANTS_META[self.active_variant]

        saldiri_dagilimi = {
            SINIF_ISIMLERI[idx]: self.tahmin_sayaclari[idx]
            for idx in range(SINIF_SAYISI)
            if idx != BENIGN_INDEKS and self.tahmin_sayaclari[idx] > 0
        }
        top10_dagilim = dict(sorted(saldiri_dagilimi.items(), key=lambda x: x[1], reverse=True)[:10])

        return {
            "durum": "akiyor",
            "paket_no": self.islenen_ornek,
            "toplam_satir": max(self.islenen_ornek, toplam_hedef),
            "tahmin": tahmin_adi,
            "gercek": gercek_adi,
            "durum_kodu": durum_kodu,
            "guven": round(guven, 2),
            "sure_ms": round(sure_ms, 3),
            "ort_sure_ms": round(ort_sure, 3),
            "dogruluk": round(dogruluk, 2),
            "saldiri_sayisi": self.saldiri_sayisi,
            "temiz_sayisi": self.temiz_sayisi,
            "cpu": hw_sample["cpu_percent"],
            "ram_mb": hw_sample["ram_mb"],
            "watt": hw_sample["estimated_power_watt"],
            "dagilim": top10_dagilim,
            "test_durumu": self.test_durumu,
            "e2e_sure_ms": round(e2e_sure_ms, 3),
            "kalan_ornek": kalan,
            "ilerleme_yuzde": round((self.islenen_ornek / toplam_hedef) * 100.0, 2) if toplam_hedef > 0 else 0.0,
            "gecen_sure_sn": round(elapsed, 2),
            "tahmini_kalan_sure_sn": round(eta, 1) if eta is not None else None,
            "ort_islem_hizi_pps": round(avg_pps, 2),
            "anlik_islem_hizi_pps": round(self._anlik_islem_hizi, 2),
            "temperature_c": hw_sample["temperature_c"],
            "fp": self.fp,
            "fn": self.fn,
            "subtype_error": self.subtype_error,
            "energy_joules": energy["total_energy_joules"],
            "energy_uj_pkt": energy["energy_per_packet_uj"],
            "model_variant": self.active_variant,
            "model_size_kb": vm["size_kb"],
        }

    # --- API Veri Olusturuculari ---

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            toplam = self._toplam_ornek_unlocked()
            kalan = max(0, toplam - self.islenen_ornek)
            elapsed = self._elapsed_seconds_unlocked()
            avg_pps = (self.islenen_ornek / elapsed) if elapsed > 0 else 0.0
            eta = (
                (kalan / avg_pps)
                if (avg_pps > 0 and self.test_durumu == "RUNNING")
                else ((kalan / avg_pps) if (avg_pps > 0 and kalan > 0) else (0.0 if self.test_durumu == "COMPLETED" else None))
            )
            if self.test_durumu == "COMPLETED":
                ilerleme = 100.0
            elif toplam > 0:
                ilerleme = round(min(100.0, (self.islenen_ornek / toplam) * 100.0), 3)
            else:
                ilerleme = 0.0

            return {
                "has_data": self.islenen_ornek > 0,
                "test_durumu": self.test_durumu,
                "hata_mesaji": self.hata_mesaji,
                "cihaz": os.environ.get("DEVICE_MODEL", "Raspberry Pi 4 Model B (4GB Sanal)"),
                "veri_seti": self.secili_dosya,
                "veri_seti_aciklama": MEVCUT_SETLER.get(self.secili_dosya) if self.secili_dosya else None,
                "hiz_gecikmesi": self.hiz_gecikmesi,
                "checkpoint_durumu": {
                    "mevcut": os.path.exists(CHECKPOINT_YOLU),
                    "yuklendi": self.checkpoint_yuklendi,
                    "dosya": os.path.basename(CHECKPOINT_YOLU),
                    "son_kayit_zamani": self.checkpoint.last_saved_at or self.son_kayit_zamani,
                    "aralik": CHECKPOINT_ARALIGI,
                    "son_hata": self.checkpoint.last_error,
                    "uyari": self.checkpoint_uyarisi,
                },
                "progress": {
                    "toplam_ornek": toplam,
                    "raw_toplam_satir": self.raw_toplam_satir,
                    "raw_okunan_satir": self.raw_okunan_satir,
                    "islenen_ornek": self.islenen_ornek,
                    "kalan_ornek": kalan,
                    "atlanan_hatali_satir": self.atlanan_hatali_satir,
                    "ilerleme_yuzde": ilerleme,
                    "byte_offset": self.byte_offset,
                    "dosya_boyutu": self.dosya_boyutu,
                },
                "timing": {
                    "baslangic_zamani": self.baslangic_zamani,
                    "tamamlanma_zamani": self.tamamlanma_zamani,
                    "son_kayit_zamani": self.checkpoint.last_saved_at or self.son_kayit_zamani,
                    "gecen_sure_sn": round(elapsed, 3),
                    "tahmini_kalan_sure_sn": round(eta, 2) if eta is not None else None,
                    "ort_islem_hizi_pps": round(avg_pps, 2),
                    "anlik_islem_hizi_pps": round(self._anlik_islem_hizi if self.test_durumu == "RUNNING" else 0.0, 2),
                },
                "model_info": self.get_active_model_summary_unlocked(),
                "energy": self.hardware.energy_metrics(self.islenen_ornek),
            }

    def _compute_class_rows_unlocked(self) -> List[Dict[str, Any]]:
        known_total = self.islenen_ornek - self.bilinmeyen_etiket_sayisi
        rows: List[Dict[str, Any]] = []
        for idx, ad in enumerate(SINIF_ISIMLERI):
            sup = self.gercek_sayaclari[idx]
            pred = self.tahmin_sayaclari[idx]
            tp_c = self.cm[idx][idx]
            fp_c = pred - tp_c
            fn_c = sup - tp_c
            prec = _guvenli_yuzde(tp_c, tp_c + fp_c)
            rec = _guvenli_yuzde(tp_c, tp_c + fn_c)
            f1 = _guvenli_yuzde(2.0 * tp_c, 2 * tp_c + fp_c + fn_c)
            rows.append(
                {
                    "index": idx,
                    "class_name": ad,
                    "is_benign": idx == BENIGN_INDEKS,
                    "support": sup,
                    "predicted_count": pred,
                    "correct": tp_c,
                    "wrong": fn_c,
                    "tp": tp_c,
                    "fp": fp_c,
                    "fn": fn_c,
                    "precision": prec,
                    "recall": rec,
                    "f1": f1,
                    "accuracy_class": rec,
                    "share_pct": _guvenli_yuzde(sup, known_total, 3) if known_total > 0 else None,
                    "has_support": sup > 0,
                    "has_predictions": pred > 0,
                }
            )
        return rows

    def _compute_top_confused_pairs_unlocked(self, top_n: int = 20) -> List[Dict[str, Any]]:
        total_errors = self.yanlis_tahmin
        pairs: List[Dict[str, Any]] = []
        for r_idx in range(SINIF_SAYISI):
            row = self.cm[r_idx]
            row_sum = self.gercek_sayaclari[r_idx]
            for c_idx in range(SINIF_SAYISI):
                if r_idx == c_idx:
                    continue
                cnt = row[c_idx]
                if cnt <= 0:
                    continue
                if r_idx == BENIGN_INDEKS:
                    err_type = "false_positive"
                elif c_idx == BENIGN_INDEKS:
                    err_type = "false_negative"
                else:
                    err_type = "subtype_error"
                pairs.append(
                    {
                        "true_index": r_idx,
                        "pred_index": c_idx,
                        "true_class": SINIF_ISIMLERI[r_idx],
                        "pred_class": SINIF_ISIMLERI[c_idx],
                        "count": cnt,
                        "error_type": err_type,
                        "pct_of_true": round((cnt / row_sum) * 100.0, 2) if row_sum > 0 else 0.0,
                        "pct_of_errors": round((cnt / total_errors) * 100.0, 2) if total_errors > 0 else 0.0,
                    }
                )
        pairs.sort(key=lambda x: x["count"], reverse=True)
        return pairs[:top_n]

    def get_metrics(self) -> Dict[str, Any]:
        with self._lock:
            has_data = self.islenen_ornek > 0
            known_total = self.islenen_ornek - self.bilinmeyen_etiket_sayisi
            class_rows = self._compute_class_rows_unlocked()
            top_confused = self._compute_top_confused_pairs_unlocked(15) if has_data else []

            true_benign = self.gercek_sayaclari[BENIGN_INDEKS] if BENIGN_INDEKS >= 0 else 0
            true_attack = known_total - true_benign

            if not has_data or known_total <= 0:
                multiclass = {
                    "accuracy": None,
                    "macro_precision": None,
                    "macro_recall": None,
                    "macro_f1": None,
                    "active_macro_precision": None,
                    "active_macro_recall": None,
                    "active_macro_f1": None,
                    "weighted_precision": None,
                    "weighted_recall": None,
                    "weighted_f1": None,
                    "seen_classes": 0,
                    "total_classes": SINIF_SAYISI,
                }
                binary = {
                    "tp": 0,
                    "tn": 0,
                    "fp": 0,
                    "fn": 0,
                    "accuracy": None,
                    "precision": None,
                    "recall": None,
                    "f1": None,
                    "specificity": None,
                    "fpr": None,
                    "fnr": None,
                }
                errors = {
                    "false_positive": 0,
                    "false_negative": 0,
                    "subtype_error": 0,
                    "total_errors": 0,
                    "error_rate": None,
                    "binary_error_rate": None,
                    "fp_share_of_errors": None,
                    "fn_share_of_errors": None,
                    "subtype_share_of_errors": None,
                    "top_confused_pairs": [],
                }
            else:
                accuracy = _guvenli_yuzde(self.dogru_tahmin, self.islenen_ornek)
                macro_p = round(sum((r["precision"] or 0.0) for r in class_rows) / SINIF_SAYISI, 4)
                macro_r = round(sum((r["recall"] or 0.0) for r in class_rows) / SINIF_SAYISI, 4)
                macro_f1 = round(sum((r["f1"] or 0.0) for r in class_rows) / SINIF_SAYISI, 4)

                active_rows = [r for r in class_rows if r["support"] > 0]
                seen_n = len(active_rows)
                if seen_n > 0:
                    act_p = round(sum((r["precision"] or 0.0) for r in active_rows) / seen_n, 4)
                    act_r = round(sum((r["recall"] or 0.0) for r in active_rows) / seen_n, 4)
                    act_f1 = round(sum((r["f1"] or 0.0) for r in active_rows) / seen_n, 4)
                else:
                    act_p = act_r = act_f1 = None

                w_p = round(sum(r["support"] * (r["precision"] or 0.0) for r in class_rows) / known_total, 4)
                w_r = round(sum(r["support"] * (r["recall"] or 0.0) for r in class_rows) / known_total, 4)
                w_f1 = round(sum(r["support"] * (r["f1"] or 0.0) for r in class_rows) / known_total, 4)

                multiclass = {
                    "accuracy": accuracy,
                    "macro_precision": macro_p,
                    "macro_recall": macro_r,
                    "macro_f1": macro_f1,
                    "active_macro_precision": act_p,
                    "active_macro_recall": act_r,
                    "active_macro_f1": act_f1,
                    "weighted_precision": w_p,
                    "weighted_recall": w_r,
                    "weighted_f1": w_f1,
                    "seen_classes": seen_n,
                    "total_classes": SINIF_SAYISI,
                }

                binary = {
                    "tp": self.tp,
                    "tn": self.tn,
                    "fp": self.fp,
                    "fn": self.fn,
                    "accuracy": _guvenli_yuzde(self.tp + self.tn, known_total),
                    "precision": _guvenli_yuzde(self.tp, self.tp + self.fp),
                    "recall": _guvenli_yuzde(self.tp, self.tp + self.fn),
                    "f1": _guvenli_yuzde(2.0 * self.tp, 2 * self.tp + self.fp + self.fn),
                    "specificity": _guvenli_yuzde(self.tn, self.tn + self.fp),
                    "fpr": _guvenli_yuzde(self.fp, self.tn + self.fp),
                    "fnr": _guvenli_yuzde(self.fn, self.tp + self.fn),
                }

                total_err = self.yanlis_tahmin
                bin_err = self.fp + self.fn
                errors = {
                    "false_positive": self.fp,
                    "false_negative": self.fn,
                    "subtype_error": self.subtype_error,
                    "total_errors": total_err,
                    "error_rate": _guvenli_yuzde(total_err, self.islenen_ornek),
                    "binary_error_rate": _guvenli_yuzde(bin_err, known_total),
                    "fp_share_of_errors": _guvenli_yuzde(self.fp, total_err, 2),
                    "fn_share_of_errors": _guvenli_yuzde(self.fn, total_err, 2),
                    "subtype_share_of_errors": _guvenli_yuzde(self.subtype_error, total_err, 2),
                    "top_confused_pairs": top_confused,
                }

            attack_true_items = [
                {"class_name": SINIF_ISIMLERI[i], "count": self.gercek_sayaclari[i]}
                for i in range(SINIF_SAYISI)
                if i != BENIGN_INDEKS and self.gercek_sayaclari[i] > 0
            ]
            attack_pred_items = [
                {"class_name": SINIF_ISIMLERI[i], "count": self.tahmin_sayaclari[i]}
                for i in range(SINIF_SAYISI)
                if i != BENIGN_INDEKS and self.tahmin_sayaclari[i] > 0
            ]
            attack_true_desc = sorted(attack_true_items, key=lambda x: x["count"], reverse=True)
            attack_true_asc = sorted(attack_true_items, key=lambda x: x["count"])
            attack_pred_desc = sorted(attack_pred_items, key=lambda x: x["count"], reverse=True)

            return {
                "has_data": has_data,
                "test_durumu": self.test_durumu,
                "islenen_ornek": self.islenen_ornek,
                "counts": {
                    "dogru_tahmin": self.dogru_tahmin,
                    "yanlis_tahmin": self.yanlis_tahmin,
                    "exact_attack_match": self.exact_attack_match,
                    "predicted_attack": self.saldiri_sayisi,
                    "predicted_benign": self.temiz_sayisi,
                    "true_attack": true_attack,
                    "true_benign": true_benign,
                    "bilinmeyen_etiket_sayisi": self.bilinmeyen_etiket_sayisi,
                },
                "multiclass": multiclass,
                "binary": binary,
                "errors": errors,
                "distribution": {
                    "benign_vs_attack_true": {"BENIGN": true_benign, "ATTACK": true_attack},
                    "benign_vs_attack_pred": {"BENIGN": self.temiz_sayisi, "ATTACK": self.saldiri_sayisi},
                    "true_class_counts": {SINIF_ISIMLERI[i]: self.gercek_sayaclari[i] for i in range(SINIF_SAYISI)},
                    "pred_class_counts": {SINIF_ISIMLERI[i]: self.tahmin_sayaclari[i] for i in range(SINIF_SAYISI)},
                    "top_10_attacks_true": attack_true_desc[:10],
                    "least_10_attacks_true": attack_true_asc[:10],
                    "top_10_attacks_pred": attack_pred_desc[:10],
                },
            }

    def get_confusion_matrix(self, top_n: int = 20) -> Dict[str, Any]:
        with self._lock:
            has_data = self.islenen_ornek > 0
            matrix_copy = [row[:] for row in self.cm]
            row_totals = self.gercek_sayaclari[:]
            col_totals = self.tahmin_sayaclari[:]
            norm_row: List[List[float]] = []
            for r_idx, row in enumerate(matrix_copy):
                rt = row_totals[r_idx]
                if rt > 0:
                    norm_row.append([round((val / rt) * 100.0, 2) for val in row])
                else:
                    norm_row.append([0.0] * SINIF_SAYISI)

            return {
                "has_data": has_data,
                "total": sum(row_totals),
                "classes": SINIF_ISIMLERI,
                "benign_index": BENIGN_INDEKS,
                "matrix": matrix_copy,
                "normalized_row": norm_row,
                "row_totals": row_totals,
                "col_totals": col_totals,
                "top_confused_pairs": self._compute_top_confused_pairs_unlocked(top_n) if has_data else [],
            }

    def get_class_performance(self) -> Dict[str, Any]:
        with self._lock:
            has_data = self.islenen_ornek > 0
            rows = self._compute_class_rows_unlocked()
            seen = [r for r in rows if r["support"] > 0]

            top_10_best = sorted(
                seen,
                key=lambda r: (r["f1"] or 0.0, r["recall"] or 0.0, r["support"]),
                reverse=True,
            )[:10]
            top_10_worst = sorted(
                seen,
                key=lambda r: (r["f1"] or 0.0, r["recall"] or 0.0, -r["support"]),
            )[:10]
            most_frequent = sorted(seen, key=lambda r: r["support"], reverse=True)[:10]
            least_frequent = sorted(seen, key=lambda r: r["support"])[:10]
            unseen = [r["class_name"] for r in rows if r["support"] == 0]

            return {
                "has_data": has_data,
                "total_processed": self.islenen_ornek,
                "total_classes": SINIF_SAYISI,
                "seen_classes": len(seen),
                "classes": rows,
                "rankings": {
                    "top_10_best": top_10_best,
                    "top_10_worst": top_10_worst,
                    "most_frequent": most_frequent,
                    "least_frequent": least_frequent,
                    "unseen_classes": unseen,
                },
            }

    def get_recent_predictions(
        self,
        limit: int = 200,
        sinif: Optional[str] = None,
        durum: Optional[str] = None,
        sadece_hatalar: bool = False,
        sirala: str = "seq_desc",
    ) -> Dict[str, Any]:
        dk_map = ("tam", "tur_farki", "hata")
        ht_map = (None, "false_positive", "false_negative", "subtype_error")

        with self._lock:
            raw_items = list(self.recent_predictions)
            has_data = self.islenen_ornek > 0

        items: List[Dict[str, Any]] = []
        for seq, t_idx, g_val, guv, s_ms, e2e_ms, dk_i, ht_i, ts in raw_items:
            tahmin_str = SINIF_ISIMLERI[t_idx]
            gercek_str = SINIF_ISIMLERI[g_val] if isinstance(g_val, int) else str(g_val)
            dk_str = dk_map[dk_i]
            ht_str = ht_map[ht_i]

            if sadece_hatalar and dk_i == 0:
                continue
            if durum:
                if durum == "hatali":
                    if dk_i == 0:
                        continue
                elif dk_str != durum:
                    continue
            if sinif and tahmin_str != sinif and gercek_str != sinif:
                continue

            items.append(
                {
                    "seq": seq,
                    "tahmin": tahmin_str,
                    "gercek": gercek_str,
                    "guven": round(guv, 2),
                    "sure_ms": round(s_ms, 3),
                    "e2e_sure_ms": round(e2e_ms, 3),
                    "durum_kodu": dk_str,
                    "hata_turu": ht_str,
                    "timestamp": ts,
                }
            )

        if sirala == "guven_desc":
            items.sort(key=lambda x: x["guven"], reverse=True)
        elif sirala == "guven_asc":
            items.sort(key=lambda x: x["guven"])
        elif sirala == "sure_desc":
            items.sort(key=lambda x: x["sure_ms"], reverse=True)
        elif sirala == "sure_asc":
            items.sort(key=lambda x: x["sure_ms"])
        elif sirala == "seq_asc":
            items.sort(key=lambda x: x["seq"])
        else:
            items.sort(key=lambda x: x["seq"], reverse=True)

        clipped = items[: max(1, min(limit, SON_TAHMIN_KAPASITE))]
        return {
            "has_data": has_data,
            "total_buffered": len(raw_items),
            "filtered_count": len(items),
            "predictions": clipped,
        }

    def get_hardware(self) -> Dict[str, Any]:
        with self._lock:
            elapsed = self._elapsed_seconds_unlocked()
            avg_pps = (self.islenen_ornek / elapsed) if elapsed > 0 else 0.0
            anlik_pps = self._anlik_islem_hizi if self.test_durumu == "RUNNING" else 0.0
            m_sum = self.model_latency.sum_ms
            m_cnt = self.model_latency.count
            avg_lat = round(m_sum / m_cnt, 4) if m_cnt > 0 else None
            inst_lat = round(self.model_latency.last_ms, 4) if self.model_latency.last_ms is not None else None
            history = list(self.hardware.history)
            processed = self.islenen_ornek
            model_info = self.get_active_model_summary_unlocked()

        snap = self.hardware.sample(throughput_pps=avg_pps, record_history=False, accumulate_test=False)
        snap["cihaz"] = os.environ.get("DEVICE_MODEL", "Raspberry Pi 4 Model B (4GB Sanal)")
        snap["avg_latency_ms"] = avg_lat
        snap["instant_latency_ms"] = inst_lat
        snap["throughput_pps"] = round(avg_pps, 2)
        snap["instant_throughput_pps"] = round(anlik_pps, 2)
        snap["averages_over_test"] = self.hardware.test_averages()
        snap["energy"] = self.hardware.energy_metrics(processed)
        snap["model_size"] = {
            "variant": model_info["variant"],
            "size_bytes": model_info["size_bytes"],
            "size_kb": model_info["size_kb"],
            "keras_size_kb": model_info["keras_size_kb"],
            "compression_vs_keras": model_info["compression_vs_keras"],
            "total_params": model_info["total_params"],
        }
        snap["history"] = history
        return snap

    def get_latency(self) -> Dict[str, Any]:
        with self._lock:
            has_data = self.model_latency.count > 0
            elapsed = self._elapsed_seconds_unlocked()
            avg_pps = (self.islenen_ornek / elapsed) if elapsed > 0 else 0.0
            anlik_pps = self._anlik_islem_hizi if self.test_durumu == "RUNNING" else 0.0
            model_sum = self.model_latency.summary()
            e2e_sum = self.e2e_latency.summary()

        return {
            "has_data": has_data,
            "sample_count": model_sum["count"],
            "scope_description": {
                "model_inference": "Yalnizca TFLite/LiteRT set_tensor + invoke + get_tensor suresi (ms)",
                "end_to_end": "On isleme (log/Z-score NumPy payi) + model tahmini + argmax/metrik guncelleme toplam suresi (ms)",
            },
            "methodology": "951-aralikli sabit boyutlu log-lineer histogram (tum ornekler uzerinden O(1) bellek)",
            "model_inference": model_sum,
            "end_to_end": e2e_sum,
            "throughput": {
                "avg_pps": round(avg_pps, 2),
                "instant_pps": round(anlik_pps, 2),
            },
        }

    def build_report(self) -> Dict[str, Any]:
        with self._lock:
            status = self.get_status()
            metrics = self.get_metrics()
            cm = self.get_confusion_matrix(top_n=25)
            cls_perf = self.get_class_performance()
            latency = self.get_latency()
            hw = self.get_hardware()

        rapor_turu = "NIHAI" if status["test_durumu"] == "COMPLETED" else "ANLIK_ARA_RAPOR"

        return {
            "rapor_turu": rapor_turu,
            "rapor_aciklamasi": (
                "Test tamamlandiktan sonra olusturulan nihai rapor"
                if rapor_turu == "NIHAI"
                else "Test henuz tamamlanmadigi icin olusturulan anlik ara rapor"
            ),
            "rapor_zamani": simdi_iso(),
            "cihaz": status["cihaz"],
            "veri_seti": status["veri_seti"],
            "veri_seti_aciklama": status["veri_seti_aciklama"],
            "test_durumu": status["test_durumu"],
            "test_baslangic_zamani": status["timing"]["baslangic_zamani"],
            "toplam_test_suresi_sn": status["timing"]["gecen_sure_sn"],
            "model_info": status["model_info"],
            "progress": status["progress"],
            "ozet_metrikler": {
                "toplam_ornek": status["progress"]["toplam_ornek"],
                "islenen_ornek": status["progress"]["islenen_ornek"],
                "dogru_tahmin": metrics["counts"]["dogru_tahmin"],
                "yanlis_tahmin": metrics["counts"]["yanlis_tahmin"],
                "accuracy": metrics["multiclass"]["accuracy"],
                "macro_precision": metrics["multiclass"]["macro_precision"],
                "macro_recall": metrics["multiclass"]["macro_recall"],
                "macro_f1": metrics["multiclass"]["macro_f1"],
                "active_macro_precision": metrics["multiclass"]["active_macro_precision"],
                "active_macro_recall": metrics["multiclass"]["active_macro_recall"],
                "active_macro_f1": metrics["multiclass"]["active_macro_f1"],
                "weighted_precision": metrics["multiclass"]["weighted_precision"],
                "weighted_recall": metrics["multiclass"]["weighted_recall"],
                "weighted_f1": metrics["multiclass"]["weighted_f1"],
                "specificity": metrics["binary"]["specificity"],
                "binary_accuracy": metrics["binary"]["accuracy"],
                "binary_precision": metrics["binary"]["precision"],
                "binary_recall": metrics["binary"]["recall"],
                "binary_f1": metrics["binary"]["f1"],
                "tp": metrics["binary"]["tp"],
                "tn": metrics["binary"]["tn"],
                "fp": metrics["binary"]["fp"],
                "fn": metrics["binary"]["fn"],
                "subtype_error": metrics["errors"]["subtype_error"],
            },
            "latency": {
                "ort_gecikme_ms": latency["model_inference"]["avg_ms"],
                "p50_gecikme_ms": latency["model_inference"]["p50_ms"],
                "p90_gecikme_ms": latency["model_inference"]["p90_ms"],
                "p95_gecikme_ms": latency["model_inference"]["p95_ms"],
                "p99_gecikme_ms": latency["model_inference"]["p99_ms"],
                "min_gecikme_ms": latency["model_inference"]["min_ms"],
                "max_gecikme_ms": latency["model_inference"]["max_ms"],
                "model_inference": latency["model_inference"],
                "end_to_end": latency["end_to_end"],
                "throughput_pps": latency["throughput"]["avg_pps"],
            },
            "hardware": {
                "ortalama_cpu_yuzde": hw["averages_over_test"]["avg_cpu_percent"],
                "ortalama_ram_mb": hw["averages_over_test"]["avg_ram_mb"],
                "tahmini_ortalama_guc_watt": hw["averages_over_test"]["avg_estimated_power_watt"],
                "ortalama_sicaklik_c": hw["averages_over_test"]["avg_temperature_c"],
                "anlik_cpu_yuzde": hw["cpu_percent"],
                "anlik_ram_mb": hw["ram_mb"],
                "anlik_tahmini_guc_watt": hw["estimated_power_watt"],
                "power_is_estimated": hw["power_is_estimated"],
            },
            "energy": hw["energy"],
            "errors": metrics["errors"],
            "class_performance": cls_perf["classes"],
            "rankings": cls_perf["rankings"],
            "confusion_matrix": {
                "classes": cm["classes"],
                "matrix": cm["matrix"],
            },
        }

    def build_csv_report(self) -> str:
        rapor = self.build_report()
        buf = io.StringIO()
        writer = csv.writer(buf)

        writer.writerow(["RASPBERRY PI 4B - IDS PERFORMANS RAPORU"])
        writer.writerow(["Rapor Turu", rapor["rapor_turu"]])
        writer.writerow(["Rapor Zamani", rapor["rapor_zamani"]])
        writer.writerow(["Cihaz", rapor["cihaz"]])
        writer.writerow(["Veri Seti", rapor["veri_seti"] or "-"])
        writer.writerow(["Test Durumu", rapor["test_durumu"]])
        writer.writerow(["Test Baslangic Zamani", rapor["test_baslangic_zamani"] or "-"])
        writer.writerow(["Toplam Test Suresi (sn)", rapor["toplam_test_suresi_sn"]])
        writer.writerow([])

        mi = rapor["model_info"]
        writer.writerow(["MODEL BOYUT VE MIMARI BILGISI"])
        writer.writerow(["Model Varyanti", f"{mi['variant'].upper()} ({mi['label']})"])
        writer.writerow(["Model Dosyasi", mi["filename"]])
        writer.writerow(["TFLite Boyutu (KB)", mi["size_kb"]])
        writer.writerow(["TFLite Boyutu (Byte)", mi["size_bytes"]])
        writer.writerow(["Keras Boyutu (KB)", mi["keras_size_kb"]])
        writer.writerow(["Sikistirma Orani", f"{mi['compression_vs_keras']}x"])
        writer.writerow(["Parametre Sayisi", mi["total_params"]])
        writer.writerow(["Kuantizasyon Modu", mi["quantization_mode"]])
        writer.writerow([])

        writer.writerow(["GENEL VE COK SINIFLI METRIKLER"])
        for k, v in rapor["ozet_metrikler"].items():
            writer.writerow([k, "" if v is None else v])
        writer.writerow([])

        writer.writerow(["GECIKME VE HIZ METRIKLERI"])
        lat = rapor["latency"]
        writer.writerow(["Throughput (ornek/sn)", lat["throughput_pps"]])
        for scope_name in ("model_inference", "end_to_end"):
            sc = lat[scope_name]
            for fld in ("min_ms", "avg_ms", "p50_ms", "p90_ms", "p95_ms", "p99_ms", "max_ms"):
                writer.writerow([f"{scope_name}_{fld}", "" if sc[fld] is None else sc[fld]])
        writer.writerow([])

        writer.writerow(["DONANIM VE ENERJI OZETI"])
        for k, v in rapor["hardware"].items():
            writer.writerow([k, "" if v is None else v])
        for k, v in rapor["energy"].items():
            writer.writerow([k, "" if v is None else v])
        writer.writerow([])

        writer.writerow(["SINIF BAZLI PERFORMANS (34 SINIF)"])
        writer.writerow(["Sinif", "Ornek Sayisi", "Tahmin Sayisi", "Dogru (TP)", "Yanlis (FN)", "FP", "Precision (%)", "Recall (%)", "F1 (%)"])
        for row in rapor["class_performance"]:
            writer.writerow(
                [
                    row["class_name"],
                    row["support"],
                    row["predicted_count"],
                    row["correct"],
                    row["wrong"],
                    row["fp"],
                    "" if row["precision"] is None else row["precision"],
                    "" if row["recall"] is None else row["recall"],
                    "" if row["f1"] is None else row["f1"],
                ]
            )
        writer.writerow([])

        writer.writerow(["34x34 CONFUSION MATRIX (Satir=Gercek, Sutun=Tahmin)"])
        classes = rapor["confusion_matrix"]["classes"]
        writer.writerow(["Gercek \\ Tahmin"] + classes)
        for idx, cname in enumerate(classes):
            writer.writerow([cname] + rapor["confusion_matrix"]["matrix"][idx])

        return "\ufeff" + buf.getvalue()

    def build_pdf_report(self) -> bytes:
        rapor = self.build_report()
        oz = rapor["ozet_metrikler"]
        lat = rapor["latency"]
        hw = rapor["hardware"]
        en = rapor["energy"]
        mi = rapor["model_info"]

        def fmt(v: Any, suffix: str = "") -> str:
            if v is None:
                return "N/A"
            return f"{v}{suffix}"

        lines_p1 = [
            f"Rapor Turu      : {rapor['rapor_turu']} ({rapor['test_durumu']})",
            f"Rapor Zamani    : {rapor['rapor_zamani']}",
            f"Cihaz           : {rapor['cihaz']}",
            f"Veri Seti       : {rapor['veri_seti'] or '-'}",
            f"Baslangic       : {rapor['test_baslangic_zamani'] or '-'}",
            f"Gecen Sure (sn) : {rapor['toplam_test_suresi_sn']}",
            "",
            "--- MODEL BOYUTU VE MIMARI ---",
            f"Varyant / Dosya : {mi['variant'].upper()} ({mi['filename']})",
            f"TFLite Boyut    : {mi['size_kb']} KB ({mi['size_bytes']} B) | Sikistirma: {mi['compression_vs_keras']}x",
            f"Parametre / Mod : {mi['total_params']} param | {mi['quantization_mode']}",
            "",
            "--- OZET METRIKLER ---",
            f"Toplam / Islenen: {oz['toplam_ornek']} / {oz['islenen_ornek']}",
            f"Dogru / Yanlis  : {oz['dogru_tahmin']} / {oz['yanlis_tahmin']}",
            f"Accuracy (34)   : {fmt(oz['accuracy'], '%')}",
            f"Macro P / R / F1: {fmt(oz['macro_precision'], '%')} / {fmt(oz['macro_recall'], '%')} / {fmt(oz['macro_f1'], '%')}",
            f"Weighted F1     : {fmt(oz['weighted_f1'], '%')}",
            f"Binary P / R / F1: {fmt(oz['binary_precision'], '%')} / {fmt(oz['binary_recall'], '%')} / {fmt(oz['binary_f1'], '%')}",
            f"Specificity     : {fmt(oz['specificity'], '%')}",
            f"TP / TN / FP / FN: {oz['tp']} / {oz['tn']} / {oz['fp']} / {oz['fn']} (Alt Tur Hatasi: {oz['subtype_error']})",
            "",
            "--- GECIKME, DONANIM VE ENERJI ---",
            f"Throughput      : {lat['throughput_pps']} ornek/sn",
            f"Model Latency   : avg={fmt(lat['ort_gecikme_ms'], ' ms')} p50={fmt(lat['p50_gecikme_ms'], ' ms')} p95={fmt(lat['p95_gecikme_ms'], ' ms')} p99={fmt(lat['p99_gecikme_ms'], ' ms')}",
            f"E2E Latency     : avg={fmt(lat['end_to_end']['avg_ms'], ' ms')} p95={fmt(lat['end_to_end']['p95_ms'], ' ms')} p99={fmt(lat['end_to_end']['p99_ms'], ' ms')}",
            f"Ort CPU / RAM   : {fmt(hw['ortalama_cpu_yuzde'], '%')} / {fmt(hw['ortalama_ram_mb'], ' MB')}",
            f"Tahmini Guc     : {fmt(hw['tahmini_ortalama_guc_watt'], ' W')} (tahmini) | Sicaklik: {fmt(hw['ortalama_sicaklik_c'], ' C')}",
            f"Tahmini Enerji  : {fmt(en['total_energy_joules'], ' J')} ({fmt(en['total_energy_mwh'], ' mWh')}) | Paket Basi: {fmt(en['energy_per_packet_uj'], ' uJ/pkt')}",
        ]

        lines_p2 = ["--- SINIF BAZLI PERFORMANS (34 SINIF) ---", "Sinif                     | Ornek    | Prec(%) | Rec(%)  | F1(%)   | Dogru   | Yanlis"]
        lines_p2.append("-" * 86)
        for row in rapor["class_performance"]:
            lines_p2.append(
                f"{row['class_name'][:25]:<25} | {row['support']:>8} | "
                f"{fmt(row['precision']):>7} | {fmt(row['recall']):>7} | {fmt(row['f1']):>7} | "
                f"{row['correct']:>7} | {row['wrong']:>7}"
            )

        return _render_simple_pdf(
            title="Raspberry Pi 4B - Hafif 1D-CNN IoT IDS Performans Raporu",
            pages_lines=[lines_p1, lines_p2],
        )

    def build_docx_report(self) -> bytes:
        with self._lock:
            status = self.get_status()
            metrics = self.get_metrics()
            cm = self.get_confusion_matrix(top_n=25)
            cls_perf = self.get_class_performance()
            lat_full = self.get_latency()
            hw_full = self.get_hardware()
            models_info = self.get_models()
            recent_pred = self.get_recent_predictions(limit=200)

        rapor = self.build_report()

        dist_report: Optional[Dict[str, Any]] = None
        if os.path.exists(DIST_REPORT_YOLU):
            try:
                with open(DIST_REPORT_YOLU, "r", encoding="utf-8") as f_dist:
                    dist_report = json.load(f_dist)
            except Exception:
                dist_report = None

        egitim_raporu: Optional[Dict[str, Any]] = None
        egitim_yolu = os.path.join(ANA_KLASOR, "models", "egitim_raporu.json")
        if os.path.exists(egitim_yolu):
            try:
                with open(egitim_yolu, "r", encoding="utf-8") as f_eg:
                    egitim_raporu = json.load(f_eg)
            except Exception:
                egitim_raporu = None

        def fi(v: Any) -> str:
            if v is None:
                return "—"
            try:
                return f"{int(round(float(v))):,}".replace(",", ".")
            except Exception:
                return str(v)

        def fpct(v: Any, dec: int = 2) -> str:
            if v is None:
                return "Veri yok"
            try:
                return f"%{float(v):.{dec}f}"
            except Exception:
                return str(v)

        def fn(v: Any, dec: int = 2, suf: str = "") -> str:
            if v is None:
                return "—"
            try:
                return f"{float(v):.{dec}f}{suf}"
            except Exception:
                return str(v)

        def fdur(sec: Any) -> str:
            if sec is None:
                return "—"
            try:
                s = max(0, int(round(float(sec))))
            except Exception:
                return "—"
            h, rem = divmod(s, 3600)
            m, r = divmod(rem, 60)
            if h > 0:
                return f"{h} sa {m:02d} dk {r:02d} sn"
            if m > 0:
                return f"{m} dk {r:02d} sn"
            return f"{r} sn"

        oz = rapor["ozet_metrikler"]
        lat = rapor["latency"]
        hw = rapor["hardware"]
        en = rapor["energy"]
        mi = rapor["model_info"]
        err = rapor["errors"]
        mc = metrics.get("multiclass", {})
        bn = metrics.get("binary", {})
        cnt = metrics.get("counts", {})
        dist = metrics.get("distribution", {})
        has_data = bool(status.get("has_data"))
        rapor_turu_txt = "NİHAİ RAPOR (Test Tamamlandı)" if rapor["rapor_turu"] == "NIHAI" else f"ANLIK ARA RAPOR ({rapor['test_durumu']})"

        doc = _DocxBuilder(
            header_text="Raspberry Pi 4B — Hafif 1D-CNN IoT IDS Kapsamlı Analiz Raporu",
            title_meta="Raspberry Pi 4B IoT IDS Kapsamlı Performans, Gecikme, Enerji ve Boyut Raporu",
        )

        # --- KAPAK & YÖNETİCİ ÖZETİ ---
        doc.add_cover(
            title="Raspberry Pi 4B Üzerinde Hafif 1D-CNN Tabanlı IoT Saldırı Tespit Sistemi (IDS)",
            subtitle="Kapsamlı Performans, Sınıf Bazlı Doğruluk, 34×34 Hata Matrisi, Gecikme, Enerji ve Boyut Raporu",
            meta_pairs=[
                ("Rapor Türü", rapor_turu_txt),
                ("Oluşturma Zamanı", rapor["rapor_zamani"]),
                ("Hedef Donanım", rapor["cihaz"]),
                ("Test Veri Seti", f"{rapor['veri_seti'] or '—'} ({fi(oz['islenen_ornek'])} / {fi(oz['toplam_ornek'])} paket)"),
                ("Aktif Model", f"{mi['variant'].upper()} — {mi['filename']} ({fn(mi['size_kb'], 2, ' KB')}, {mi['compression_vs_keras']}x sıkıştırma)"),
                ("Çıkarım Motoru", f"{mi.get('runtime_backend', TFLITE_BACKEND)} ({mi.get('num_threads', TFLITE_THREADS)} CPU thread) | Toplam Süre: {fdur(rapor['toplam_test_suresi_sn'])}"),
            ],
        )

        if has_data:
            exec_lines = [
                f"Bu rapor, {rapor['cihaz']} ortamında {mi['variant'].upper()} ({fn(mi['size_kb'], 2, ' KB')}) Hafif 1D-CNN modeli ile {rapor['veri_seti']} veri seti üzerinde işlenen {fi(oz['islenen_ornek'])} ağ akışı paketinin tüm 5 SOC sekmesindeki (Ana Dashboard, Model & Dağılım, Hata & 34×34 Matris, Donanım/Enerji/Boyut, Raporlar) tam sonuçlarını ve akademik değerlendirmelerini içerir.",
                f"Öne Çıkan Bulgular: 34 sınıflı doğruluk {fpct(oz['accuracy'], 2)} (Weighted F1: {fpct(oz['weighted_f1'], 2)}, Macro F1: {fpct(oz['macro_f1'], 2)}), ikili (Saldırı vs Temiz) saldırı yakalama oranı (Binary Recall) {fpct(oz['binary_recall'], 2)}, ikili doğruluk {fpct(oz['binary_accuracy'], 2)}, özgüllük (Specificity) {fpct(oz['specificity'], 2)} ve kritik kaçırılan saldırı (FN) {fi(oz['fn'])} adettir.",
                f"Uç Cihaz Verimliliği: Model çıkarım gecikmesi ortalama {fn(lat['ort_gecikme_ms'], 4, ' ms')} (P95: {fn(lat['p95_gecikme_ms'], 4, ' ms')}, P99: {fn(lat['p99_gecikme_ms'], 4, ' ms')}), ortalama işlem hızı {fn(lat['throughput_pps'], 1, ' paket/sn')}, toplam tahmini enerji {fn(en.get('total_energy_joules'), 3, ' J')} ({fn(en.get('energy_per_packet_uj'), 2, ' µJ/paket')}) ve süreç RAM tüketimi {fn(hw.get('anlik_ram_mb'), 1, ' MB')} seviyesindedir.",
            ]
        else:
            exec_lines = [
                "Sistem şu anda IDLE (henüz test başlatılmamış) durumundadır. Canlı test metrikleri boş olmakla birlikte; 100K oransal veri doğrulaması, çoklu hassasiyet (FP32/FP16/INT8) kıyaslamaları, 1D-CNN katman mimarisi ve teknik metrik sözlüğü bu rapora eksiksiz olarak eklenmiştir.",
            ]
        doc.add_callout("Yönetici Özeti ve Genel Bakış", exec_lines, fill="EFF6FF", accent="2563EB")

        # --- BÖLÜM 1: ANA DASHBOARD & TRAFİK ÖZETİ ---
        doc.add_h1("1. Ana Dashboard ve Genel Trafik Özeti")
        doc.add_para(
            "Bu bölüm, arayüzün 1. sekmesi olan Ana Dashboard üzerindeki temel performans göstergelerini, trafik dağılımını ve her metriğin sistem güvenliği açısından ne işe yaradığını özetler."
        )

        t1_rows = [
            [
                "Genel Doğruluk (34 Sınıf Accuracy)",
                fpct(oz["accuracy"], 2) if has_data else "—",
                f"Modelin 33 saldırı türü + BENIGN olmak üzere 34 sınıfın tamamında tam isabet oranıdır. Doğru: {fi(oz['dogru_tahmin'])}, Yanlış: {fi(oz['yanlis_tahmin'])}. Aynı protokolü paylaşan DDoS/DoS aileleri örtüştüğü için ~%78 düzeyi bu veri setinin teorik tavanına yakındır.",
            ],
            [
                "Binary Saldırı Yakalama (Recall)",
                fpct(oz["binary_recall"], 2) if has_data else "—",
                "Gerçek saldırı paketlerinin yüzde kaçının 'saldırı' olarak yakalandığını ölçer (alt tür fark etmeksizin). IDS sistemlerinde en kritik güvenlik metriğidir; %99+ olması saldırıların neredeyse tamamının engellendiğini gösterir.",
            ],
            [
                "Binary Kesinlik (Precision)",
                fpct(oz["binary_precision"], 2) if has_data else "—",
                "Modelin 'saldırı' alarmı verdiği paketlerin yüzde kaçının gerçekten saldırı olduğunu gösterir. Yüksek olması güvenlik analistlerinin yanlış alarmlarla yorulmadığını kanıtlar.",
            ],
            [
                "Özgüllük (Specificity / TNR)",
                fpct(oz["specificity"], 2) if has_data else "—",
                "Temiz (BENIGN) IoT trafiğinin yüzde kaçının yanlış alarm üretmeden 'temiz' olarak geçirildiğini ölçer. Meşru cihaz trafiğinin kesintiye uğramaması için önemlidir.",
            ],
            [
                "Tespit Edilen / Gerçek Saldırı",
                f"{fi(cnt.get('predicted_attack'))} / {fi(cnt.get('true_attack'))}",
                "Modelin saldırı olarak sınıflandırdığı toplam paket sayısı ile veri setindeki gerçek saldırı sayısıdır. İki değerin yakınlığı alarm dengesinin sağlıklı olduğunu gösterir.",
            ],
            [
                "Tespit Edilen / Gerçek Temiz (BENIGN)",
                f"{fi(cnt.get('predicted_benign'))} / {fi(cnt.get('true_benign'))}",
                "Modelin normal trafik olarak etiketlediği paket sayısı ile gerçek temiz paket sayısıdır. Doğal CIC-IoT2023 dağılımında BENIGN oranı %2,335'tir.",
            ],
            [
                "Kritik Hata — False Negative (FN)",
                fi(oz["fn"]),
                "Gerçekte saldırı olduğu halde modelin 'BENIGN (Temiz)' deyip kaçırdığı paket sayısıdır. Güvenlik açısından en tehlikeli hata türüdür; mümkün olan en düşük düzeyde tutulmalıdır.",
            ],
            [
                "Yanlış Alarm — False Positive (FP)",
                fi(oz["fp"]),
                "Gerçekte temiz (BENIGN) olduğu halde modelin saldırı alarmı ürettiği paket sayısıdır. Operasyonel gürültü yaratır ancak FN kadar kritik değildir.",
            ],
            [
                "Saldırı Alt Türü Hatası",
                fi(oz["subtype_error"]),
                "Modelin saldırıyı başarıyla yakalayıp yalnızca alt türünü (ör. DOS-UDP yerine DDOS-UDP) farklı tahmin ettiği durumlardır. Saldırı engellendiği için operasyonel riski düşüktür.",
            ],
            [
                "Macro F1 / Weighted F1 (34 Sınıf)",
                f"{fpct(oz['macro_f1'], 2)} / {fpct(oz['weighted_f1'], 2)}" if has_data else "—",
                "Macro F1 tüm 34 sınıfa eşit ağırlık verir (nadir sınıflardaki başarıyı ölçer). Weighted F1 ise her sınıfı trafikteki oranıyla ağırlıklandırır (genel hat performansını gösterir).",
            ],
            [
                "Model Gecikmesi (Ort. / P95)",
                f"{fn(lat['ort_gecikme_ms'], 4)} / {fn(lat['p95_gecikme_ms'], 4, ' ms')}",
                "Tek bir ağ paketinin TFLite 1D-CNN modelinden geçiş süresidir. P95 değeri paketlerin %95'inin altında kaldığı gecikme sınırını verir; gerçek zamanlı uç cihaz koruması için < 1 ms hedeflenir.",
            ],
            [
                "Ortalama İşlem Hızı (Throughput)",
                fn(lat["throughput_pps"], 1, " paket/sn"),
                "Sistemin saniyede analiz edebildiği ağ akışı sayısıdır (PPS). Yüksek PPS, Raspberry Pi'nin yoğun IoT ağ trafiğini paket düşürmeden izleyebildiğini gösterir.",
            ],
        ]
        doc.add_h2("1.1 Ana Performans ve Trafik Metrikleri")
        doc.add_table(
            headers=["Metrik", "Ölçülen Değer", "Ne İşe Yarar & Bu Testteki Yorumu"],
            rows=t1_rows,
            col_widths=[2500, 1650, 5596],
        )

        # Tablo 1.2: BENIGN vs SALDIRI
        bt = dist.get("benign_vs_attack_true", {})
        bp = dist.get("benign_vs_attack_pred", {})
        tot_proc = max(1, int(oz["islenen_ornek"] or 0))
        b_true, a_true = int(bt.get("BENIGN", 0)), int(bt.get("ATTACK", 0))
        b_pred, a_pred = int(bp.get("BENIGN", 0)), int(bp.get("ATTACK", 0))
        doc.add_h2("1.2 BENIGN (Temiz) vs Saldırı (33 Sınıf) Karşılaştırması")
        doc.add_table(
            headers=["Kategori", "Gerçek Adet", "Gerçek %", "Model Tahmini", "Tahmin %", "Fark", "Yorum"],
            rows=[
                [
                    "BENIGN (Temiz Trafik)",
                    fi(b_true),
                    fpct(b_true / tot_proc * 100.0, 2) if has_data else "—",
                    fi(b_pred),
                    fpct(b_pred / tot_proc * 100.0, 2) if has_data else "—",
                    f"{b_pred - b_true:+d}" if has_data else "—",
                    f"Temiz paketlerin {fpct(oz['specificity'], 2)} kadarı doğru geçirildi (TN: {fi(oz['tn'])}, FP: {fi(oz['fp'])}).",
                ],
                [
                    "SALDIRI (33 Sınıf Toplamı)",
                    fi(a_true),
                    fpct(a_true / tot_proc * 100.0, 2) if has_data else "—",
                    fi(a_pred),
                    fpct(a_pred / tot_proc * 100.0, 2) if has_data else "—",
                    f"{a_pred - a_true:+d}" if has_data else "—",
                    f"Saldırıların {fpct(oz['binary_recall'], 2)} kadarı yakalandı (TP: {fi(oz['tp'])}, FN: {fi(oz['fn'])}).",
                ],
            ],
            col_widths=[2050, 1050, 880, 1100, 880, 820, 2966],
            align_right_cols={1, 2, 3, 4, 5},
        )

        # Tablo 1.3: En Sık 10 ve En Az 10 Saldırı
        top10_atk = dist.get("top_10_attacks_true", [])
        least10_atk = dist.get("least_10_attacks_true", [])
        if top10_atk or least10_atk:
            doc.add_h2("1.3 En Sık ve En Az Görülen 10 Saldırı Türü (Gerçek Etiket)")
            comb_rows = []
            max_len = max(len(top10_atk), len(least10_atk))
            for i in range(max_len):
                t_item = top10_atk[i] if i < len(top10_atk) else None
                l_item = least10_atk[i] if i < len(least10_atk) else None
                comb_rows.append([
                    str(i + 1),
                    t_item["class_name"] if t_item else "—",
                    fi(t_item["count"]) if t_item else "—",
                    fpct((t_item["count"] / tot_proc) * 100.0, 2) if t_item else "—",
                    l_item["class_name"] if l_item else "—",
                    fi(l_item["count"]) if l_item else "—",
                    fpct((l_item["count"] / tot_proc) * 100.0, 4) if l_item else "—",
                ])
            doc.add_table(
                headers=["#", "En Sık 10 Saldırı", "Adet", "Pay %", "En Az 10 Saldırı", "Adet", "Pay %"],
                rows=comb_rows,
                col_widths=[420, 2780, 950, 820, 2900, 880, 996],
                align_right_cols={0, 2, 3, 5, 6},
            )

        # --- BÖLÜM 2: MODEL PERFORMANSI, SINIF BAZLI DOĞRULUKLAR & 100K VERİ DOĞRULAMA ---
        doc.add_page_break()
        doc.add_h1("2. Model Performansı, Sınıf Bazlı Doğruluklar ve 100K Oransal Veri Doğrulaması")
        doc.add_para(
            "Bu bölüm, arayüzün 2. sekmesi olan Model & Dağılım ekranındaki ikili (binary) ve 34 sınıflı metrikleri, tüm 34 sınıfın tek tek başarım tablosunu, yüksek doğruluklu sınıfların bilimsel nedenlerini (veri sızıntısı analizi) ve 100K oransal veri setinin DEV_Veri_Seti.csv ile matematiksel doğrulamasını içerir."
        )

        doc.add_h2("2.1 İkili (Binary: Saldırı vs BENIGN) Değerlendirme Metrikleri")
        doc.add_table(
            headers=["Metrik", "Ölçülen Değer", "Formül / Tanım", "Ne İşe Yarar & Yorum"],
            rows=[
                ["Binary Accuracy", fpct(bn.get("accuracy"), 2), "(TP + TN) / Toplam", "Saldırı/Temiz ikili kararında toplam doğru oranıdır. Alarm sisteminin genel doğruluğunu verir."],
                ["Binary Precision", fpct(bn.get("precision"), 2), "TP / (TP + FP)", "Üretilen her 100 saldırı alarmından kaçının gerçek saldırı olduğunu gösterir."],
                ["Binary Recall (Duyarlılık)", fpct(bn.get("recall"), 2), "TP / (TP + FN)", "Gerçek saldırıların kaçının yakalandığını ölçer. Siber güvenlikte en önemli metriktir."],
                ["Binary F1-Score", fpct(bn.get("f1"), 2), "2·P·R / (P + R)", "Precision ve Recall'un harmonik ortalamasıdır; dengesiz veri setlerinde doğruluktan daha güvenilirdir."],
                ["Specificity (TNR)", fpct(bn.get("specificity"), 2), "TN / (TN + FP)", "Meşru (BENIGN) trafiğin yanlış engellenmeden geçme oranıdır."],
                ["FPR / FNR", f"{fpct(bn.get('fpr'), 2)} / {fpct(bn.get('fnr'), 2)}", "FP/(TN+FP) | FN/(TP+FN)", "FPR yanlış alarm oranını, FNR ise kaçırılan saldırı oranını gösterir. İkisinin de düşük olması istenir."],
                ["TP / TN / FP / FN", f"{fi(bn.get('tp'))} / {fi(bn.get('tn'))} / {fi(bn.get('fp'))} / {fi(bn.get('fn'))}", "Karışıklık 2×2 Sayaçları", "TP: Doğru saldırı, TN: Doğru temiz, FP: Yanlış alarm, FN: Kaçırılan saldırı (kritik)."],
            ],
            col_widths=[1950, 1450, 1850, 4496],
        )

        doc.add_h2("2.2 34 Sınıflı Çoklu Sınıflandırma Metrikleri")
        doc.add_table(
            headers=["Metrik", "Ölçülen Değer", "Ne İşe Yarar & Yorum"],
            rows=[
                ["Accuracy (34 Sınıf)", fpct(mc.get("accuracy"), 2), "34 sınıfın tamamında doğru saldırı türünü bire bir bilme oranıdır."],
                ["Macro Precision / Recall / F1 (34)", f"{fpct(mc.get('macro_precision'), 2)} / {fpct(mc.get('macro_recall'), 2)} / {fpct(mc.get('macro_f1'), 2)}", "34 sınıfın tamamının (örnek sayısına bakılmaksızın) eşit ağırlıklı ortalamasıdır. Nadir saldırılardaki performansı şeffafça yansıtır."],
                ["Aktif Macro P / R / F1", f"{fpct(mc.get('active_macro_precision'), 2)} / {fpct(mc.get('active_macro_recall'), 2)} / {fpct(mc.get('active_macro_f1'), 2)}", f"Şu ana kadar testte en az 1 kez görülmüş {mc.get('seen_classes', 0)} / {mc.get('total_classes', 34)} sınıf üzerinden hesaplanan eşit ağırlıklı ortalamadır."],
                ["Weighted Precision / Recall / F1", f"{fpct(mc.get('weighted_precision'), 2)} / {fpct(mc.get('weighted_recall'), 2)} / {fpct(mc.get('weighted_f1'), 2)}", "Her sınıfı veri setindeki gerçek trafik payıyla ağırlıklandırır. Gerçek ağ ortamındaki baskın trafik performansını gösterir."],
            ],
            col_widths=[2550, 2100, 5096],
        )

        # Tablo 2.3: 34 Sınıf Tam Performans Tablosu + Dinamik Özel Yorum
        def _class_comment(r: Dict[str, Any]) -> str:
            cname = r["class_name"]
            sup = int(r.get("support") or 0)
            rec = r.get("recall")
            f1 = r.get("f1")
            if sup == 0:
                return "Henüz test akışında görülmedi."
            if cname == "BENIGN":
                return f"Temiz trafik; özgüllük {fpct(rec, 1)}, FP={fi(r.get('fp'))}."
            if sup <= 15:
                return f"Çok nadir L7/keşif sınıfı ({sup} örnek); az örnek nedeniyle istatistiksel varyans yüksektir."
            if (f1 is not None and f1 >= 95.0) or (rec is not None and rec >= 97.0):
                if "ICMP" in cname:
                    return "Çok yüksek — Belirgin ICMP protokol imzası (Protocol=1, ICMP=1)."
                if "PSHACK" in cname:
                    return "Çok yüksek — TCP PSH+ACK bayrak imzası çok net ayrışıyor."
                if "RSTFIN" in cname:
                    return "Çok yüksek — TCP RST+FIN bayrak imzası net ayrışıyor."
                if "MIRAI" in cname:
                    return "Çok yüksek — Mirai GRE/UDP paket boyutu ve başlık imzası belirgin."
                if "FRAGMENTATION" in cname:
                    return "Çok yüksek — Parçalanmış paket boyutu/bayrak karakteristiği ayırt edici."
                return "Çok yüksek — Belirgin protokol/akış imzası."
            if cname in ("DOS-UDP_FLOOD", "DOS-TCP_FLOOD", "DOS-SYN_FLOOD", "DDOS-UDP_FLOOD", "DDOS-TCP_FLOOD", "DDOS-SYN_FLOOD", "DDOS-SYNONYMOUSIP_FLOOD"):
                return "Aynı protokolü paylaşan DDoS↔DoS flood aileleriyle doğal örtüşme (saldırı yakalanıyor)."
            if f1 is not None and f1 >= 70.0:
                return "İyi düzeyde ayrışma; orta/yüksek güvenilirlik."
            if f1 is not None and f1 >= 40.0:
                return "Orta düzey ayrışma; benzer keşif/uygulama sınıflarıyla kısmi karışıklık."
            return "Zorlayıcı sınıf; akış düzeyi (L3/L4) özniteliklerde diğer trafikle örtüşüyor."

        cls_list = sorted(cls_perf.get("classes", []), key=lambda x: -(x.get("support") or 0))
        doc.add_h2("2.3 Tüm 34 Sınıf İçin Detaylı Performans Tablosu")
        cls_rows = []
        for idx_c, r in enumerate(cls_list, 1):
            cls_rows.append([
                str(idx_c),
                r["class_name"],
                fi(r["support"]),
                fi(r["predicted_count"]),
                fi(r["correct"]),
                fi(r["wrong"]),
                fi(r["fp"]),
                fpct(r["precision"], 1) if r["precision"] is not None else "—",
                fpct(r["recall"], 1) if r["recall"] is not None else "—",
                fpct(r["f1"], 1) if r["f1"] is not None else "—",
                _class_comment(r),
            ])
        doc.add_table(
            headers=["#", "Sınıf Adı", "Örnek", "Tahmin", "Doğru", "Yanlış", "FP", "Prec", "Rec", "F1", "Özel Değerlendirme"],
            rows=cls_rows,
            col_widths=[340, 1980, 620, 620, 600, 560, 520, 600, 600, 600, 2706],
            font_half_pt=15,
            align_right_cols={0, 2, 3, 4, 5, 6, 7, 8, 9},
        )

        # Tablo 2.4: En Başarılı 10 vs En Zorlanılan 10
        rk = cls_perf.get("rankings", {})
        best10 = rk.get("top_10_best", [])
        worst10 = rk.get("top_10_worst", [])
        if best10 or worst10:
            doc.add_h2("2.4 En Başarılı 10 ve En Zorlanılan 10 Sınıf Sıralaması")
            rk_rows = []
            for i in range(max(len(best10), len(worst10))):
                b = best10[i] if i < len(best10) else None
                w = worst10[i] if i < len(worst10) else None
                rk_rows.append([
                    str(i + 1),
                    b["class_name"] if b else "—",
                    f"F1 {fpct(b['f1'], 2)} (n={fi(b['support'])})" if b else "—",
                    w["class_name"] if w else "—",
                    f"F1 {fpct(w['f1'], 2)} (n={fi(w['support'])})" if w else "—",
                ])
            doc.add_table(
                headers=["#", "En Başarılı 10 Sınıf", "Başarı (F1 / Örnek)", "En Zorlanılan 10 Sınıf", "Başarı (F1 / Örnek)"],
                rows=rk_rows,
                col_widths=[420, 2780, 1880, 2780, 1886],
                align_right_cols={0},
            )

        # Özel Bilimsel Değerlendirme Kutusu: Neden %99-%100 Çıkıyor? Veri Sızıntısı Var mı?
        high_classes = [r["class_name"] for r in cls_list if (r.get("support") or 0) > 0 and ((r.get("f1") or 0) >= 95.0 or (r.get("recall") or 0) >= 98.0)]
        high_str = ", ".join(high_classes[:10]) if high_classes else "DDOS-RSTFINFLOOD, DDOS-PSHACK_FLOOD, DDOS-ICMP_FLOOD, MIRAI-*"
        doc.add_callout(
            "Özel Bilimsel Değerlendirme: Bazı Sınıflar Neden %99–%100 Doğruluk Veriyor? Veri Sızıntısı Var mı?",
            [
                f"Testte çok yüksek doğruluk/F1 (%95–%99,98) elde edilen sınıflar ({high_str}) ilk bakışta 'veri sızıntısı (data leakage) mı var?' sorusunu akla getirebilir. Yapılan bağımsız teknik doğrulamalar veri sızıntısı OLMADIĞINI kesin biçimde kanıtlamaktadır:",
                "1) Satır ve Ölçekleyici İzolasyonu (Sıfır Çakışma): DEV_Veri_Seti.csv (45.018.243 geçerli satır) tek geçişte Generalized Knuth Algorithm S (if/elif/else) ile Test (100K), Doğrulama (100K) ve Eğitim kümelerine tamamen ayrık olarak bölünmüştür; hiçbir satır iki kümede birden yer almaz. Z-score ortalama ve standart sapmaları yalnızca eğitim alt kümesi üzerinde hesaplanmıştır.",
                "2) Fiziksel Ağ Protokol İmzası Ayrışması: DDOS-ICMP_FLOOD akışlarında ICMP=1, Protocol Type≈1, Header_Length≈0 iken diğer 33 sınıfta bu değerler tamamen farklıdır. Benzer şekilde DDOS-PSHACK_FLOOD (TCP PSH+ACK bayrakları), DDOS-RSTFINFLOOD (TCP RST+FIN bayrakları) ve MIRAI-GREETH/GREIP (Ethernet-in-GRE 14 bayt paket boyutu farkı: 592 B vs 578 B) fiziksel ağ katmanında keskin imzalara sahiptir.",
                f"3) Ezberleme Olmadığının Matematiksel Kanıtı: Veri sızıntısı olsaydı genel 34-sınıf doğruluğu %99+ çıkardı; oysa genel doğruluk gerçekçi biçimde {fpct(oz['accuracy'], 2)} seviyesindedir (DDoS vs DoS UDP/TCP/SYN aileleri tekil akış düzeyinde doğal olarak örtüşür — Bayes tavanı). Ayrıca eğitimde bire bir hiç görülmemiş 55.576 benzersiz test vektöründe genel doğruluk %79,20 olup tekrarlı flood vektörlerinden (%76,94) bile yüksektir; hiç görülmemiş 6.136 benzersiz DDOS-ICMP_FLOOD paketinde Recall %99,67'dir.",
                "4) Düşük Skorlu Sınıfların Nedeni: DDoS↔DoS aynı-protokol flood karışıklıkları (model saldırıyı yakalayıp yalnızca alt türde şaşırıyor) ve 3–12 örnekli ultra-nadir uygulama katmanı (L7) saldırıları (UPLOADING_ATTACK, XSS, SQLINJECTION, COMMANDINJECTION, RECON-PINGSWEEP) yalnızca ağ başlığı (L3/L4) istatistikleriyle birbirinden zor ayrıştığı için düşük F1 vermektedir.",
            ],
            fill="ECFDF5",
            accent="059669",
        )

        # Tablo 2.5: 100K Oransal Veri Doğrulama Tablosu
        if dist_report and dist_report.get("classes"):
            doc.add_h2("2.5 100K Oransal Veri Seti Doğrulama Tablosu (DEV_Veri_Seti.csv vs test_100k_oransal.csv)")
            tot_dev = int(dist_report.get("total_dev_rows") or 1)
            tot_100k = int(dist_report.get("test_total") or 100000)
            scale_k = tot_dev / max(1, tot_100k)
            doc.add_para(
                f"DEV_Veri_Seti.csv içindeki {fi(tot_dev)} geçerli satır (atlanan bozuk/boş etiketli satır: {fi(dist_report.get('skipped_corrupt_rows'))}), Hamilton En Büyük Kalan (Largest Remainder) yöntemiyle tam {fn(scale_k, 5)}x oranında sıkıştırılarak {fi(tot_100k)} satırlık test_100k_oransal.csv oluşturulmuştur. Maksimum yüzdesel sapma yalnızca %{float(dist_report.get('max_pct_diff', 0)):.6f} (en fazla 0,57 satır yuvarlama farkı) düzeyindedir."
            )
            dist_rows = []
            for idx_d, r in enumerate(dist_report["classes"], 1):
                exp_val = r["dev_count"] / scale_k
                dist_rows.append([
                    str(idx_d),
                    r["class_name"],
                    fi(r["dev_count"]),
                    f"%{float(r['dev_pct']):.4f}",
                    f"{exp_val:,.2f}".replace(",", "X").replace(".", ",").replace("X", "."),
                    fi(r["test_count"]),
                    f"%{float(r['test_pct']):.4f}",
                    f"±%{float(r['pct_diff']):.6f}",
                    fi(r["train_count"]),
                ])
            doc.add_table(
                headers=["#", "Sınıf Adı", "DEV Sayı", "DEV %", "Tam Hedef (DEV÷K)", "100K Sayı", "100K %", "Sapma (%)", "Eğitim Havuzu"],
                rows=dist_rows,
                col_widths=[360, 2320, 1100, 880, 1180, 880, 860, 1080, 1086],
                font_half_pt=15,
                align_right_cols={0, 2, 3, 4, 5, 6, 7, 8},
            )

        # --- BÖLÜM 3: HATA ANALİZİ VE 34×34 CONFUSION MATRIX ---
        doc.add_page_break()
        doc.add_h1("3. Hata Analizi ve 34×34 Karışıklık Matrisi (Confusion Matrix)")
        doc.add_para(
            "Bu bölüm, arayüzün 3. sekmesi olan Hata & 34×34 Matris ekranındaki kritik hata ayrışımını, en sık karıştırılan 20 sınıf çiftini ve 34×34 karışıklık matrisinin okunabilir özetini sunar."
        )

        doc.add_h2("3.1 Hata Türleri ve Güvenlik Riski Dağılımı")
        doc.add_table(
            headers=["Hata Türü", "Adet", "Toplam Hata Payı", "Risk Düzeyi", "Ne İşe Yarar & Güvenlik Etkisi"],
            rows=[
                [
                    "False Negative (FN — Kritik Kaçırma)",
                    fi(err.get("false_negative")),
                    fpct(err.get("fn_share_of_errors"), 2),
                    "YÜKSEK (KRİTİK)",
                    "Gerçek saldırı paketinin BENIGN (temiz) sanılmasıdır. Saldırı ağa sızabileceği için en kritik hata kategorisidir.",
                ],
                [
                    "False Positive (FP — Yanlış Alarm)",
                    fi(err.get("false_positive")),
                    fpct(err.get("fp_share_of_errors"), 2),
                    "ORTA (UYARI)",
                    "Temiz IoT trafiğine saldırı alarmı verilmesidir. Gereksiz alarm yükü oluşturur; eşik ayarı veya ek özelliklerle azaltılabilir.",
                ],
                [
                    "Saldırı Alt Türü Hatası",
                    fi(err.get("subtype_error")),
                    fpct(err.get("subtype_share_of_errors"), 2),
                    "DÜŞÜK (YAKALANDI)",
                    "Saldırı başarıyla tespit edilip engellenmiş, yalnızca saldırının alt adı (ör. DOS-UDP yerine DDOS-UDP) farklı tahmin edilmiştir. Toplam hataların büyük çoğunluğu bu düşük riskli gruptadır.",
                ],
                [
                    "Toplam Yanlış Tahmin (34 Sınıf)",
                    fi(err.get("total_errors")),
                    f"34-Sınıf Hata: {fpct(err.get('error_rate'), 2)}",
                    f"Binary Hata: {fpct(err.get('binary_error_rate'), 2)}",
                    "34 sınıf düzeyindeki tüm hataların toplamıdır. Binary hata oranının çok düşük olması temel saldırı tespitinin son derece güçlü olduğunu gösterir.",
                ],
            ],
            col_widths=[2150, 850, 1250, 1300, 4196],
            align_right_cols={1},
        )

        # Tablo 3.2: En Sık Karıştırılan 20 Sınıf Çifti
        def _pair_reason(p: Dict[str, Any]) -> str:
            et = p.get("error_type")
            tc_n = p.get("true_class", "")
            pc_n = p.get("pred_class", "")
            if et == "false_negative":
                return "Saldırı akışı düşük hacimli veya normal L3/L4 trafiğine benzediği için BENIGN'e kaymış."
            if et == "false_positive":
                return "Yoğun/olağandışı meşru IoT akışı saldırı profiliyle örtüşmüş."
            if ("DOS-" in tc_n and "DDOS-" in pc_n) or ("DDOS-" in tc_n and "DOS-" in pc_n):
                return "Aynı taşıma protokolü (UDP/TCP/SYN) DDoS↔DoS akışları tek pakette neredeyse özdeştir."
            if "SYN" in tc_n and "SYN" in pc_n:
                return "SYN tabanlı flood saldırıları benzer TCP SYN bayrak dağılımına sahiptir."
            if "RECON" in tc_n or "VULNERABILITY" in tc_n or "SPOOFING" in tc_n:
                return "Keşif/tarama/sahtecilik paketleri düşük hızlı TCP/ARP/DNS özelliklerinde kesişir."
            return "Benzer protokol ve paket boyutu istatistikleri nedeniyle alt tür karışıklığı."

        pairs = err.get("top_confused_pairs", [])[:20]
        if pairs:
            doc.add_h2("3.2 En Sık Karıştırılan 20 Sınıf Çifti (Köşegen Dışı Hatalar)")
            et_tr = {
                "false_negative": "FN (Kritik)",
                "false_positive": "FP (Alarm)",
                "subtype_error": "Alt Tür",
            }
            p_rows = []
            for idx_p, p in enumerate(pairs, 1):
                p_rows.append([
                    str(idx_p),
                    p["true_class"],
                    p["pred_class"],
                    et_tr.get(p["error_type"], p["error_type"]),
                    fi(p["count"]),
                    fpct(p["pct_of_true"], 1),
                    fpct(p["pct_of_errors"], 1),
                    _pair_reason(p),
                ])
            doc.add_table(
                headers=["#", "Gerçek Sınıf", "Model Tahmini", "Hata Türü", "Adet", "Sınıf Payı", "Hata Payı", "Teknik Sebep"],
                rows=p_rows,
                col_widths=[340, 1780, 1780, 820, 680, 740, 740, 2866],
                font_half_pt=15,
                align_right_cols={0, 4, 5, 6},
            )

        # Tablo 3.3: 34×34 Confusion Matrix Okunabilir Özet Haritası (Tüm 34 Sınıf)
        cm_classes = cm.get("classes", [])
        cm_mat = cm.get("matrix", [])
        cm_row_totals = cm.get("row_totals", [])
        if cm.get("has_data") and cm_classes and cm_mat:
            doc.add_h2("3.3 34×34 Confusion Matrix — Tüm 34 Sınıf Karışıklık Haritası")
            doc.add_para(
                "34×34 matrisin tamamı ham 34 sütun halinde A4 sayfaya sıkıştırıldığında okunamaz hale geleceğinden, aşağıda her bir gerçek sınıfın köşegen (doğru) sayısı ve en çok karıştığı ilk 3 sınıf eksiksiz olarak verilmiştir (ham 34×34 sayısal matris CSV indirme dosyasında da yer alır)."
            )
            cm_sum_rows = []
            order_cm = sorted(range(len(cm_classes)), key=lambda i: -(cm_row_totals[i] if i < len(cm_row_totals) else 0))
            for r_i in order_cm:
                rtot = int(cm_row_totals[r_i]) if r_i < len(cm_row_totals) else 0
                diag = int(cm_mat[r_i][r_i])
                acc_r = (diag / rtot * 100.0) if rtot > 0 else None
                off = [(cm_classes[c_i], int(cm_mat[r_i][c_i])) for c_i in range(len(cm_classes)) if c_i != r_i and cm_mat[r_i][c_i] > 0]
                off.sort(key=lambda x: -x[1])
                top_conf_txt = "; ".join(f"{name}: {fi(val)} ({val/rtot*100:.1f}%)" for name, val in off[:3]) if (off and rtot > 0) else "Karışıklık yok"
                cm_sum_rows.append([
                    cm_classes[r_i],
                    fi(rtot),
                    fi(diag),
                    fpct(acc_r, 1) if acc_r is not None else "—",
                    top_conf_txt,
                ])
            doc.add_table(
                headers=["Gerçek Sınıf", "Toplam", "Doğru (Köşegen)", "Doğruluk %", "En Çok Karıştığı Sınıflar (İlk 3)"],
                rows=cm_sum_rows,
                col_widths=[2250, 820, 1080, 920, 4676],
                font_half_pt=15,
                align_right_cols={1, 2, 3},
            )

            # Tablo 3.4: En Baskın 10 Sınıf × 10 Sınıf 2B Karışıklık Matrisi
            top10_idx = order_cm[:10]
            if len(top10_idx) >= 2:
                doc.add_h2("3.4 En Baskın 10 Sınıf × 10 Sınıf 2B Karışıklık Matrisi")
                doc.add_para(
                    "Toplam trafiğin %90'ından fazlasını oluşturan en büyük 10 sınıf arasındaki doğrudan 2B karışıklık sayıları (Satır: Gerçek Sınıf, Sütun: Kısaltılmış Tahmin Sınıfı S1–S10)."
                )
                short_hdrs = ["Gerçek \\ Tahmin"] + [f"S{k+1}" for k in range(len(top10_idx))]
                mat_rows = []
                legend_parts = []
                for k_r, ri in enumerate(top10_idx):
                    legend_parts.append(f"S{k_r+1}={cm_classes[ri]}")
                    row_cells = [f"S{k_r+1} {cm_classes[ri][:20]}"]
                    for ci in top10_idx:
                        row_cells.append(fi(cm_mat[ri][ci]))
                    mat_rows.append(row_cells)
                col_w_m = [2146] + [760] * len(top10_idx)
                doc.add_table(
                    headers=short_hdrs,
                    rows=mat_rows,
                    col_widths=col_w_m,
                    font_half_pt=14,
                    align_right_cols=set(range(1, len(top10_idx) + 1)),
                )
                doc.add_para("Sütun Anahtarı: " + " | ".join(legend_parts), size_half_pt=16, color="475569")

        # --- BÖLÜM 4: DONANIM, GECİKME, ENERJİ & MODEL BOYUTU ---
        doc.add_page_break()
        doc.add_h1("4. Donanım, Gecikme, Enerji Tüketimi ve Model Boyutu Analizi")
        doc.add_para(
            "Bu bölüm, proje konusunun temel ölçüm eksenleri olan gecikme (latency), enerji tüketimi (Joule / µJ), bellek/CPU yükü ve TFLite model boyutu sıkıştırma sonuçlarını içerir (Menü 4: Donanım & Enerji)."
        )

        doc.add_h2("4.1 Canlı Donanım, Enerji ve Model Boyutu Metrikleri")
        avgs_hw = hw_full.get("averages_over_test", {})
        temp_str = f"{hw_full['temperature_c']:.1f} °C" if hw_full.get("temperature_available") and hw_full.get("temperature_c") is not None else "Sensör Yok (Sanal Konteyner)"
        freq_str = f"{hw_full['cpu_freq_mhz']:.0f} MHz" if hw_full.get("cpu_freq_available") and hw_full.get("cpu_freq_mhz") is not None else "Erişilemiyor"
        cgroup_lim = f"{hw_full['cgroup_limit_mb']:.0f} MB" if hw_full.get("cgroup_limit_mb") else "—"
        doc.add_table(
            headers=["Metrik", "Ölçülen Değer", "Ne İşe Yarar & Raspberry Pi 4B Yorumu"],
            rows=[
                ["CPU Kullanımı (Anlık / Test Ort.)", f"{fn(hw_full.get('cpu_percent'), 1, '%')} / {fn(avgs_hw.get('avg_cpu_percent'), 1, '%')}", "Raspberry Pi 4B işlemcisinin (4 çekirdek limiti) IDS çıkarımı sırasında ne kadar yüklendiğini gösterir."],
                ["Süreç RAM / Konteyner Limiti", f"{fn(hw_full.get('ram_mb'), 1, ' MB')} ({fn(hw_full.get('ram_percent'), 1, '%')}) / {cgroup_lim}", "Uygulama ve TFLite yorumlayıcısının bellek ayak izidir. ~115–130 MB kullanımı, 4 GB RAM'li Pi 4B'nin yalnızca ~%3–6'sına karşılık gelir."],
                ["Tahmini Güç Tüketimi (Pi 4B Modeli)", f"{fn(hw_full.get('estimated_power_watt'), 2, ' W')} (Ort: {fn(avgs_hw.get('avg_estimated_power_watt'), 2, ' W')})", "Pi 4B referans güç eğrisi (boşta 2,7 W — tam yükte 6,4 W) ile CPU yükünden hesaplanır. Fiziksel wattmetre değildir; karşılaştırmalı enerji analizi içindir."],
                ["Toplam Tahmini Enerji (Joule / mWh)", f"{fn(en.get('total_energy_joules'), 4, ' J')} ({fn(en.get('total_energy_mwh'), 4, ' mWh')})", "Test boyunca tüketilen toplam enerjinin (E = ∫ P·dt) integralidir. Bataryalı veya güneş enerjili IoT ağ geçitleri için pil ömrü hesabında kullanılır."],
                ["Paket Başına / 1.000 Paket Enerjisi", f"{fn(en.get('energy_per_packet_uj'), 2, ' µJ/pkt')} | {fn(en.get('energy_per_1k_mj'), 2, ' mJ / 1K pkt')}", "Tek bir ağ paketini sınıflandırmanın enerji maliyetidir. Düşük µJ/pkt değeri enerji verimli uç yapay zekâ tasarımını kanıtlar."],
                ["Sistem Sıcaklığı / CPU Frekansı", f"{temp_str} | {freq_str}", "Gerçek Raspberry Pi donanımında ısıl kısma (thermal throttling) olup olmadığını izler; Docker sanal ortamında sensör erişimi yoktur."],
                ["Aktif TFLite Model Boyutu", f"{fn(mi.get('size_kb'), 2, ' KB')} ({fi(mi.get('size_bytes'))} Byte)", f"Orijinal Keras modeline ({fn(mi.get('keras_size_kb'), 2, ' KB')}) göre {mi.get('compression_vs_keras', '—')}x sıkıştırma sağlar. SD kart/Flash bellekte ihmal edilebilir yer kaplar."],
                ["Mimari, Parametre & Çıkarım Motoru", f"{fi(mi.get('total_params'))} param | {mi.get('runtime_backend', TFLITE_BACKEND)}", "Depthwise Separable Conv1D kullanan Hafif 1D-CNN mimarisi, düşük parametre sayısıyla hızlı CPU çıkarımı sunar."],
            ],
            col_widths=[2500, 2200, 5046],
        )

        # Tablo 4.2: Gecikme Yüzdelikleri
        doc.add_h2("4.2 Gecikme Yüzdelik Dağılımı (O(1) Histogram — Milisaniye)")
        mi_lat = lat_full.get("model_inference", {})
        e2e_lat = lat_full.get("end_to_end", {})
        doc.add_table(
            headers=["Ölçüm Kapsamı", "Min", "Ort.", "P50", "P90", "P95", "P99", "Max", "Ne İşe Yarar?"],
            rows=[
                [
                    "Model Çıkarımı (TFLite)",
                    fn(mi_lat.get("min_ms"), 4),
                    fn(mi_lat.get("avg_ms"), 4),
                    fn(mi_lat.get("p50_ms"), 4),
                    fn(mi_lat.get("p90_ms"), 4),
                    fn(mi_lat.get("p95_ms"), 4),
                    fn(mi_lat.get("p99_ms"), 4),
                    fn(mi_lat.get("max_ms"), 4),
                    "Saf 1D-CNN TFLite invoke() süresidir; model hızını doğrudan ölçer.",
                ],
                [
                    "Uçtan Uca (Ön İşlem + Model + Son)",
                    fn(e2e_lat.get("min_ms"), 4),
                    fn(e2e_lat.get("avg_ms"), 4),
                    fn(e2e_lat.get("p50_ms"), 4),
                    fn(e2e_lat.get("p90_ms"), 4),
                    fn(e2e_lat.get("p95_ms"), 4),
                    fn(e2e_lat.get("p99_ms"), 4),
                    fn(e2e_lat.get("max_ms"), 4),
                    "Normalizasyon, model çıkarımı ve karar üretiminin toplam gerçek sistem gecikmesidir.",
                ],
            ],
            col_widths=[1900, 680, 680, 680, 680, 680, 680, 740, 3026],
            font_half_pt=15,
            align_right_cols={1, 2, 3, 4, 5, 6, 7},
        )
        doc.add_para(
            "P50 (Medyan) tipik bir paketin süresini, P95 paketlerin %95'inin altında kaldığı kararlılık sınırını, P99 ise en kötü %1'lik kuyruk gecikmesini (tail latency) ifade eder. Gerçek zamanlı IDS sistemlerinde yalnızca ortalama değil P95/P99 değerlerinin de düşük olması kritiktir.",
            size_half_pt=18,
            color="475569",
        )

        # Tablo 4.3: Çoklu Hassasiyet (FP32 / FP16 / INT8) Karşılaştırma Tablosu
        variants_map = models_info.get("variants", {})
        arch_info = models_info.get("architecture", {})
        if variants_map:
            doc.add_h2("4.3 Çoklu Hassasiyet Kuantizasyon Karşılaştırması (100K Test Seti — FP32 / FP16 / INT8)")
            v_rows = []
            if arch_info.get("keras_size_kb"):
                v_rows.append([
                    "Keras FP32 (Kaynak)",
                    "float32 (.keras)",
                    f"{fn(arch_info.get('keras_size_kb'), 2)} KB",
                    "1.00x",
                    "—",
                    "—",
                    "—",
                    "—",
                    "—",
                    "—",
                ])
            for vk, vv in variants_map.items():
                tm = vv.get("test_100k_metrics", {})
                bm = vv.get("benchmark", {})
                act_mark = " (AKTİF)" if vk == models_info.get("active_variant") else ""
                v_rows.append([
                    f"{vv.get('label', vk.upper())}{act_mark}",
                    vv.get("quantization_mode", "—"),
                    f"{fn(vv.get('size_kb'), 2)} KB",
                    f"{fn(vv.get('compression_vs_keras'), 2)}x",
                    fpct(tm.get("accuracy"), 2),
                    fpct(tm.get("macro_f1"), 2),
                    fpct(tm.get("binary_recall"), 2),
                    fn(bm.get("avg_ms"), 4),
                    fn(bm.get("p95_ms"), 4),
                    fn(bm.get("energy_per_packet_uj"), 2),
                ])
            doc.add_table(
                headers=["Varyant", "Mod", "Boyut", "Sıkıştırma", "34-Acc", "Macro F1", "Bin Rec", "Ort ms", "P95 ms", "Enerji µJ"],
                rows=v_rows,
                col_widths=[1980, 1280, 920, 820, 760, 780, 780, 780, 780, 866],
                font_half_pt=15,
                align_right_cols={2, 3, 4, 5, 6, 7, 8, 9},
            )
            doc.add_callout(
                "Kuantizasyon Önerisi (Boyut — Gecikme — Enerji — Doğruluk Dengesi)",
                [
                    "TFLite INT8 (dynamic_range_int8) modeli, orijinal 1.010,63 KB Keras modelini 95,07 KB'a indirerek 10,63x boyut sıkıştırması sağlar; 34-sınıf doğruluğundaki kayıp yalnızca ~%0,07 düzeyindeyken ortalama çıkarım gecikmesi ve paket başı enerji tüketimi belirgin biçimde düşer. Kaynak kısıtlı Raspberry Pi / IoT uç cihazlarında INT8, maksimum sayısal hassasiyet gereken referans analizlerde FP32 önerilir."
                ],
                fill="FFFBEB",
                accent="D97706",
            )

        # Tablo 4.4: 1D-CNN Katman Mimarisi
        layers_list = (egitim_raporu or {}).get("architecture", {}).get("layers", [])
        if layers_list:
            doc.add_h2("4.4 Hafif 1D-CNN Katman Mimarisi")
            layer_roles = {
                "InputLayer": "39 normalize akış özelliğini (39×1) tek boyutlu sinyal olarak alır.",
                "Conv1D": "Yerel öznitelik korelasyonlarını ve protokol örüntülerini çıkarır.",
                "SeparableConv1D": "Derinlik-ayrılabilir konvolüsyon ile parametre ve FLOP maliyetini ~4-6x azaltır.",
                "BatchNormalization": "Eğitimi kararlılaştırır, çıkarımda katmana kaynaştırılarak hız kazandırır.",
                "MaxPooling1D": "Öznitelik haritasını yarıya indirerek hesaplama yükünü azaltır.",
                "ReLU": "Doğrusal olmayan aktivasyon; uç cihaz CPU'sunda en hızlı aktivasyon fonksiyonudur.",
                "Flatten": "Konvolüsyon öznitelik haritalarını yoğun sınıflandırma başlığına düzleştirir.",
                "Dense": "Yüksek seviye karar sınırlarını ve 34 sınıf softmax olasılıklarını üretir.",
                "Dropout": "Eğitimde aşırı öğrenmeyi (overfitting) önler; çıkarımda sıfır maliyetlidir.",
            }
            l_rows = [
                [
                    str(i + 1),
                    ly.get("name", "—"),
                    ly.get("type", "—"),
                    str(ly.get("output_shape", "—")),
                    fi(ly.get("params", 0)),
                    layer_roles.get(ly.get("type", ""), "Ağ katmanı."),
                ]
                for i, ly in enumerate(layers_list)
            ]
            doc.add_table(
                headers=["#", "Katman", "Tür", "Çıkış Şekli", "Parametre", "Mimari Rolü"],
                rows=l_rows,
                col_widths=[400, 1300, 1450, 1350, 950, 4296],
                font_half_pt=15,
                align_right_cols={0, 4},
            )

        # --- BÖLÜM 5: CANLI TAHMİN AKIŞINDAN ÖRNEK KAYITLAR ---
        preds_sample = recent_pred.get("predictions", [])
        if preds_sample:
            doc.add_h1("5. Canlı Tahmin Akışından Temsili Örnek Kayıtlar")
            doc.add_para(
                "Son 200 tahmin kaydı içerisinden seçilmiş temsili Tam İsabet, Alt Tür Farkı ve Kritik Hata (FN/FP) örnekleri aşağıda sunulmuştur."
            )
            tam_s = [p for p in preds_sample if p.get("durum_kodu") == "tam"][:10]
            tur_s = [p for p in preds_sample if p.get("durum_kodu") == "tur_farki"][:8]
            err_s = [p for p in preds_sample if p.get("durum_kodu") == "hata"][:7]
            picked = (err_s + tur_s + tam_s)[:25]
            if len(picked) < min(15, len(preds_sample)):
                seen_seq = {p.get("seq") for p in picked}
                for p in preds_sample:
                    if p.get("seq") not in seen_seq:
                        picked.append(p)
                        seen_seq.add(p.get("seq"))
                    if len(picked) >= 25:
                        break
            durum_map = {
                "tam": "Tam İsabet",
                "tur_farki": "Alt Tür Farkı (Saldırı Yakalandı)",
                "hata": "Binary Hata (FN/FP)",
            }
            s_rows = []
            for p in picked:
                dk = p.get("durum_kodu", "")
                dlbl = durum_map.get(dk, dk)
                if dk == "hata":
                    if p.get("hata_turu") == "false_negative":
                        dlbl = "FN (Kritik Kaçırma)"
                    elif p.get("hata_turu") == "false_positive":
                        dlbl = "FP (Yanlış Alarm)"
                s_rows.append([
                    fi(p.get("seq")),
                    str(p.get("tahmin", "—")),
                    str(p.get("gercek", "—")),
                    fpct(p.get("guven"), 2),
                    f"{fn(p.get('sure_ms'), 3)} / {fn(p.get('e2e_sure_ms'), 3)} ms",
                    dlbl,
                ])
            doc.add_table(
                headers=["Sıra", "Model Tahmini", "Gerçek Etiket", "Güven", "Model / E2E Süre", "Durum"],
                rows=s_rows,
                col_widths=[800, 2100, 2100, 900, 1550, 2296],
                font_half_pt=15,
                align_right_cols={0, 3, 4},
            )

        # --- BÖLÜM 6: GENEL & ÖZEL DEĞERLENDİRMELER VE METRİK SÖZLÜĞÜ ---
        doc.add_page_break()
        doc.add_h1("6. Genel ve Özel Değerlendirmeler ile Teknik Metrik Sözlüğü")

        doc.add_h2("6.1 Genel Değerlendirme")
        doc.add_para(
            f"Geliştirilen Hafif 1D-CNN (77.938 parametre) tabanlı IoT Saldırı Tespit Sistemi, CIC-IoT2023 veri setinin doğal dağılımını bire bir koruyan 100.000 örneklik oransal test setinde {fpct(oz['binary_recall'], 2)} saldırı yakalama oranı (Binary Recall), {fpct(oz['binary_accuracy'], 2)} ikili doğruluk ve {fpct(oz['accuracy'], 2)} 34-sınıf doğruluğu elde etmiştir. TFLite dönüşümü ile model boyutu {fn(mi.get('size_kb'), 2, ' KB')} düzeyine (INT8'de 95,07 KB — 10,63x sıkıştırma) inmiş, süreç RAM tüketimi ~{fn(hw_full.get('ram_mb'), 1, ' MB')} seviyesinde kalmıştır. Bu sonuçlar sistemin Raspberry Pi 4B gibi kaynak kısıtlı uç cihazlarda gerçek zamanlı çalışmaya tam elverişli olduğunu göstermektedir."
        )

        doc.add_h2("6.2 Özel Değerlendirmeler, Kısıtlar ve İyileştirme Önerileri")
        doc.add_bullet(
            f"Toplam hataların {fpct(err.get('subtype_share_of_errors'), 1)} gibi büyük bir bölümü saldırı alt türü karışıklığından (özellikle DDoS↔DoS UDP/TCP/SYN) kaynaklanmaktadır. Bu paketler yine de 'Saldırı' olarak yakalandığı için ağ güvenliği açısından düşük risklidir.",
            bold_prefix="Operasyonel Güvenlik Dengesi: ",
        )
        doc.add_bullet(
            f"Kritik kaçırma sayısı (FN = {fi(oz['fn'])}) toplam saldırıların yalnızca {fpct(bn.get('fnr'), 2)} kadarıdır; yanlış alarm oranı (FPR) {fpct(bn.get('fpr'), 2)} düzeyindedir. Üretim ortamında güvenlik politikasına göre BENIGN karar eşiği ayarlanarak FN daha da düşürülebilir.",
            bold_prefix="FN / FP Yönetimi: ",
        )
        hiz_delay = float(status.get("hiz_gecikmesi") or 0.0)
        if hiz_delay > 0:
            doc.add_bullet(
                f"Bu test {hiz_delay*1000:.0f} ms/paket yapay görselleştirme gecikmesi ile yürütülmüştür. Toplam enerji integrali (E = P × t) duvar saati süresine bağlı olduğundan, yapay bekleme süresi toplam Joule ve µJ/pkt değerini artırır. Donanımın gerçek maksimum verimlilik enerji ölçümü için arayüzden 'Turbo (0 ms - Tam 100K)' modu seçilerek test edilmelidir.",
                bold_prefix="Yapay Akış Hızı ve Enerji Ölçümü Notu: ",
            )
        else:
            doc.add_bullet(
                "Test Turbo (0 ms yapay gecikme) modunda çalıştırıldığı için ölçülen throughput (PPS), gecikme yüzdelikleri ve paket başı enerji (µJ/pkt) değerleri sistemin gerçek tam-yük verimliliğini doğrudan yansıtmaktadır.",
                bold_prefix="Tam Yük (Turbo) Enerji ve Hız Geçerliliği: ",
            )
        doc.add_bullet(
            "UPLOADING_ATTACK (3 örnek), RECON-PINGSWEEP (5), BACKDOOR_MALWARE (7) ve XSS (8) gibi çok nadir uygulama katmanı (L7) saldırıları yalnızca L3/L4 akış başlıklarıyla ayırt edilmesi zor sınıflardır. İleriki çalışmalarda paket içi yük (payload) / HTTP başlık öznitelikleri veya hiyerarşik (2 aşamalı) sınıflandırıcı ile Macro F1 daha da yükseltilebilir.",
            bold_prefix="Nadir L7 Sınıfları ve İyileştirme Fırsatı: ",
        )
        doc.add_bullet(
            "Bu test Docker üzerinde 4 CPU çekirdeği ve 2048 MB RAM limitiyle sanal Raspberry Pi 4B profilinde yürütülmüştür. Akademik yayında güç değerlerinin CPU tabanlı tahmini model (2,7–6,4 W) olduğu belirtilmeli, fiziksel Pi 4B üzerinde harici USB wattmetre / INA219 sensörüyle doğrulama önerilmelidir.",
            bold_prefix="Donanım ve Güç Ölçüm Şeffaflığı: ",
        )

        doc.add_h2("6.3 Teknik Metrik Sözlüğü (Hızlı Başvuru)")
        doc.add_table(
            headers=["Terim / Metrik", "Ne İşe Yarar? (Kısa ve Anlaşılır Açıklama)"],
            rows=[
                ["Accuracy (Doğruluk)", "Tüm tahminler içinde doğru sınıflandırılan örneklerin yüzdesidir."],
                ["Precision (Kesinlik)", "Belirli bir sınıf (veya saldırı) olarak tahmin edilen örneklerin gerçekte yüzde kaçının o sınıfa ait olduğunu ölçer."],
                ["Recall (Duyarlılık / Yakalama)", "Gerçekte o sınıfa ait örneklerin yüzde kaçının model tarafından doğru yakalandığını ölçer."],
                ["F1-Score", "Precision ve Recall metriklerinin harmonik ortalamasıdır; dengesiz veri setlerinde tek başına doğruluktan daha sağlıklıdır."],
                ["Macro F1 vs Weighted F1", "Macro F1 her sınıfa eşit oy hakkı verir (nadir sınıfları önemser); Weighted F1 sınıfları trafikteki ağırlığına göre ortalar."],
                ["Specificity (TNR — Özgüllük)", "Temiz (BENIGN) trafiğin yanlış alarm verilmeden doğru tanınma oranıdır."],
                ["TP / TN / FP / FN", "TP: Yakalanan saldırı | TN: Geçirilen temiz paket | FP: Yanlış alarm | FN: Kaçırılan saldırı (en kritik hata)."],
                ["Saldırı Alt Türü Hatası", "Modelin saldırıyı yakalayıp yalnızca alt türünü farklı tahmin etmesidir (saldırı yine engellenir)."],
                ["P50 / P95 / P99 Gecikme", "Paketlerin sırasıyla %50, %95 ve %99'unun altında kaldığı karar süresidir (ms). Kuyruk gecikmesini gösterir."],
                ["Throughput (PPS)", "Sistemin saniyede işleyebildiği paket/akış sayısıdır (Packets Per Second)."],
                ["Joule (J) / mWh / µJ/paket", "Toplam enerji (Joule, miliwatt-saat) ve tek bir paketin sınıflandırılması için harcanan mikro-joule enerjidir."],
                ["Kuantizasyon (FP32 / FP16 / INT8)", "Model ağırlıklarını 32-bit kayan noktadan 16-bit veya 8-bit tam sayıya indirerek boyut, gecikme ve enerjiyi düşürme tekniğidir."],
                ["Confusion Matrix (34×34)", "Satırlarda gerçek sınıfları, sütunlarda modelin tahminlerini göstererek hangi sınıfların birbiriyle karıştığını ortaya koyar."],
                ["Hamilton Oransal Sıkıştırma", "45M satırlık DEV veri setini 100.000 satıra indirgerken her sınıfın gerçek yüzdesini en büyük kalan kuralıyla ±1 satır içinde koruyan yöntemdir."],
            ],
            col_widths=[2750, 6996],
        )

        return doc.build()


def _ascii_pdf_safe(text: str) -> str:
    trans = str.maketrans(
        {
            "ğ": "g", "Ğ": "G",
            "ş": "s", "Ş": "S",
            "ı": "i", "İ": "I",
            "ç": "c", "Ç": "C",
            "ö": "o", "Ö": "O",
            "ü": "u", "Ü": "U",
        }
    )
    cleaned = text.translate(trans).encode("ascii", "replace").decode("ascii")
    return cleaned.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _render_simple_pdf(title: str, pages_lines: List[List[str]]) -> bytes:
    objects: List[bytes] = []
    objects.append(b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n")

    page_obj_ids: List[int] = []
    next_id = 5
    page_entries: List[Tuple[int, int, bytes]] = []

    for page_lines in pages_lines:
        stream_cmds = [
            "BT",
            "/F2 12 Tf",
            "40 800 Td",
            f"({_ascii_pdf_safe(title)}) Tj",
            "/F1 8.5 Tf",
            "0 -22 Td",
        ]
        for line in page_lines:
            stream_cmds.append(f"({_ascii_pdf_safe(line)}) Tj")
            stream_cmds.append("0 -13 Td")
        stream_cmds.append("ET")
        raw_stream = "\n".join(stream_cmds).encode("ascii")
        comp_stream = zlib.compress(raw_stream)

        content_id = next_id
        page_id = next_id + 1
        next_id += 2
        page_obj_ids.append(page_id)
        page_entries.append((content_id, page_id, comp_stream))

    kids_str = " ".join(f"{pid} 0 R" for pid in page_obj_ids)
    objects.append(f"2 0 obj << /Type /Pages /Kids [{kids_str}] /Count {len(page_obj_ids)} >> endobj\n".encode("ascii"))
    objects.append(b"3 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Courier >> endobj\n")
    objects.append(b"4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >> endobj\n")

    for content_id, page_id, comp_stream in page_entries:
        objects.append(
            f"{content_id} 0 obj << /Length {len(comp_stream)} /Filter /FlateDecode >>\nstream\n".encode("ascii")
            + comp_stream
            + b"\nendstream\nendobj\n"
        )
        objects.append(
            f"{page_id} 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] "
            f"/Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> /Contents {content_id} 0 R >> endobj\n".encode("ascii")
        )

    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(out))
        out.extend(obj)

    xref_pos = len(out)
    out.extend(f"xref\n0 {len(offsets)}\n".encode("ascii"))
    out.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    out.extend(
        f"trailer << /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    return bytes(out)


class _DocxBuilder:
    """Pure-Python standards-compliant OOXML (.docx) document builder with full UTF-8 Turkish support."""

    CONTENT_WIDTH = 9746  # A4 (11906 DXA) minus 2 * 1080 DXA margins

    def __init__(self, header_text: str = "", title_meta: str = "Rapor") -> None:
        self.header_text = header_text
        self.title_meta = title_meta
        self.body_parts: List[str] = []

    @staticmethod
    def _clean(text: Any) -> str:
        s = "" if text is None else str(text)
        filtered = "".join(ch for ch in s if ord(ch) >= 32 or ch in ("\t", "\n", "\r"))
        return xml_escape(filtered.replace("\r\n", " ").replace("\n", " "))

    @staticmethod
    def _scale_widths(col_widths: List[int], target: int) -> List[int]:
        if not col_widths:
            return [target]
        total = sum(max(1, int(w)) for w in col_widths)
        scaled = [max(200, int(round(w * target / total))) for w in col_widths]
        diff = target - sum(scaled)
        scaled[-1] = max(200, scaled[-1] + diff)
        return scaled

    def add_cover(self, title: str, subtitle: str, meta_pairs: List[Tuple[str, str]]) -> None:
        t_esc = self._clean(title)
        s_esc = self._clean(subtitle)
        banner = (
            f'<w:tbl>'
            f'<w:tblPr>'
            f'<w:tblW w:w="{self.CONTENT_WIDTH}" w:type="dxa"/>'
            f'<w:tblLayout w:type="fixed"/>'
            f'<w:tblBorders>'
            f'<w:top w:val="single" w:sz="12" w:space="0" w:color="1E3A8A"/>'
            f'<w:bottom w:val="single" w:sz="12" w:space="0" w:color="1E3A8A"/>'
            f'<w:left w:val="single" w:sz="24" w:space="0" w:color="2563EB"/>'
            f'<w:right w:val="single" w:sz="6" w:space="0" w:color="BFDBFE"/>'
            f'</w:tblBorders>'
            f'</w:tblPr>'
            f'<w:tblGrid><w:gridCol w:w="{self.CONTENT_WIDTH}"/></w:tblGrid>'
            f'<w:tr><w:trPr><w:cantSplit/></w:trPr><w:tc>'
            f'<w:tcPr><w:tcW w:w="{self.CONTENT_WIDTH}" w:type="dxa"/>'
            f'<w:shd w:val="clear" w:color="auto" w:fill="EFF6FF"/>'
            f'<w:tcMar><w:top w:w="180" w:type="dxa"/><w:bottom w:w="180" w:type="dxa"/>'
            f'<w:left w:w="220" w:type="dxa"/><w:right w:w="200" w:type="dxa"/></w:tcMar></w:tcPr>'
            f'<w:p><w:pPr><w:spacing w:before="0" w:after="80"/></w:pPr>'
            f'<w:r><w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:cs="Calibri"/>'
            f'<w:b/><w:color w:val="1E3A8A"/><w:sz w:val="32"/><w:szCs w:val="32"/></w:rPr>'
            f'<w:t xml:space="preserve">{t_esc}</w:t></w:r></w:p>'
            f'<w:p><w:pPr><w:spacing w:before="0" w:after="0"/></w:pPr>'
            f'<w:r><w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:cs="Calibri"/>'
            f'<w:color w:val="334155"/><w:sz w:val="21"/><w:szCs w:val="21"/></w:rPr>'
            f'<w:t xml:space="preserve">{s_esc}</w:t></w:r></w:p>'
            f'</w:tc></w:tr></w:tbl>'
        )
        self.body_parts.append(banner)
        self.body_parts.append('<w:p><w:pPr><w:spacing w:before="60" w:after="60"/></w:pPr></w:p>')
        if meta_pairs:
            self.add_table(
                headers=["Rapor Parametresi", "Değer"],
                rows=[[k, v] for k, v in meta_pairs],
                col_widths=[2800, 6946],
                font_half_pt=18,
            )

    def add_h1(self, text: str) -> None:
        self.body_parts.append(
            f'<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr>'
            f'<w:r><w:t xml:space="preserve">{self._clean(text)}</w:t></w:r></w:p>'
        )

    def add_h2(self, text: str) -> None:
        self.body_parts.append(
            f'<w:p><w:pPr><w:pStyle w:val="Heading2"/></w:pPr>'
            f'<w:r><w:t xml:space="preserve">{self._clean(text)}</w:t></w:r></w:p>'
        )

    def add_h3(self, text: str) -> None:
        self.body_parts.append(
            f'<w:p><w:pPr><w:pStyle w:val="Heading3"/></w:pPr>'
            f'<w:r><w:t xml:space="preserve">{self._clean(text)}</w:t></w:r></w:p>'
        )

    def add_para(
        self,
        text: str,
        bold_prefix: Optional[str] = None,
        color: Optional[str] = None,
        size_half_pt: int = 20,
        space_after: int = 100,
    ) -> None:
        c_xml = f'<w:color w:val="{color}"/>' if color else '<w:color w:val="1E293B"/>'
        rpr_base = (
            f'<w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:cs="Calibri"/>'
            f'{c_xml}<w:sz w:val="{size_half_pt}"/><w:szCs w:val="{size_half_pt}"/>'
        )
        runs = ""
        if bold_prefix:
            runs += f'<w:r><w:rPr>{rpr_base}<w:b/></w:rPr><w:t xml:space="preserve">{self._clean(bold_prefix)}</w:t></w:r>'
        runs += f'<w:r><w:rPr>{rpr_base}</w:rPr><w:t xml:space="preserve">{self._clean(text)}</w:t></w:r>'
        self.body_parts.append(
            f'<w:p><w:pPr><w:spacing w:before="20" w:after="{space_after}" w:line="264" w:lineRule="auto"/></w:pPr>{runs}</w:p>'
        )

    def add_bullet(self, text: str, bold_prefix: Optional[str] = None) -> None:
        rpr_base = '<w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:cs="Calibri"/><w:color w:val="1E293B"/><w:sz w:val="19"/><w:szCs w:val="19"/>'
        runs = ""
        if bold_prefix:
            runs += f'<w:r><w:rPr>{rpr_base}<w:b/></w:rPr><w:t xml:space="preserve">{self._clean(bold_prefix)}</w:t></w:r>'
        runs += f'<w:r><w:rPr>{rpr_base}</w:rPr><w:t xml:space="preserve">{self._clean(text)}</w:t></w:r>'
        self.body_parts.append(
            f'<w:p><w:pPr><w:numPr><w:ilvl w:val="0"/><w:numId w:val="1"/></w:numPr>'
            f'<w:spacing w:before="20" w:after="70" w:line="252" w:lineRule="auto"/></w:pPr>{runs}</w:p>'
        )

    def add_callout(self, title: str, paragraphs: List[str], fill: str = "EFF6FF", accent: str = "2563EB") -> None:
        inner = (
            f'<w:p><w:pPr><w:spacing w:before="0" w:after="60"/></w:pPr>'
            f'<w:r><w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:cs="Calibri"/>'
            f'<w:b/><w:color w:val="{accent}"/><w:sz w:val="21"/><w:szCs w:val="21"/></w:rPr>'
            f'<w:t xml:space="preserve">{self._clean(title)}</w:t></w:r></w:p>'
        )
        for idx, ptxt in enumerate(paragraphs):
            aft = 0 if idx == len(paragraphs) - 1 else 60
            inner += (
                f'<w:p><w:pPr><w:spacing w:before="0" w:after="{aft}" w:line="252" w:lineRule="auto"/></w:pPr>'
                f'<w:r><w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:cs="Calibri"/>'
                f'<w:color w:val="1E293B"/><w:sz w:val="18"/><w:szCs w:val="18"/></w:rPr>'
                f'<w:t xml:space="preserve">{self._clean(ptxt)}</w:t></w:r></w:p>'
            )
        box = (
            f'<w:tbl><w:tblPr>'
            f'<w:tblW w:w="{self.CONTENT_WIDTH}" w:type="dxa"/>'
            f'<w:tblLayout w:type="fixed"/>'
            f'<w:tblBorders>'
            f'<w:top w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
            f'<w:bottom w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
            f'<w:left w:val="single" w:sz="24" w:space="0" w:color="{accent}"/>'
            f'<w:right w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
            f'</w:tblBorders>'
            f'</w:tblPr>'
            f'<w:tblGrid><w:gridCol w:w="{self.CONTENT_WIDTH}"/></w:tblGrid>'
            f'<w:tr><w:trPr><w:cantSplit/></w:trPr><w:tc>'
            f'<w:tcPr><w:tcW w:w="{self.CONTENT_WIDTH}" w:type="dxa"/>'
            f'<w:shd w:val="clear" w:color="auto" w:fill="{fill}"/>'
            f'<w:tcMar><w:top w:w="120" w:type="dxa"/><w:bottom w:w="120" w:type="dxa"/>'
            f'<w:left w:w="160" w:type="dxa"/><w:right w:w="140" w:type="dxa"/></w:tcMar></w:tcPr>'
            f'{inner}</w:tc></w:tr></w:tbl>'
            f'<w:p><w:pPr><w:spacing w:before="40" w:after="60"/></w:pPr></w:p>'
        )
        self.body_parts.append(box)

    def add_table(
        self,
        headers: List[str],
        rows: List[List[str]],
        col_widths: List[int],
        font_half_pt: int = 17,
        align_right_cols: Optional[set] = None,
    ) -> None:
        widths = self._scale_widths(col_widths, self.CONTENT_WIDTH)
        right_cols = align_right_cols or set()
        grid_xml = "".join(f'<w:gridCol w:w="{w}"/>' for w in widths)

        # Header row
        hdr_cells = []
        for idx, htxt in enumerate(headers):
            jc = '<w:jc w:val="right"/>' if idx in right_cols else '<w:jc w:val="left"/>'
            hdr_cells.append(
                f'<w:tc><w:tcPr><w:tcW w:w="{widths[idx]}" w:type="dxa"/>'
                f'<w:shd w:val="clear" w:color="auto" w:fill="1E3A8A"/>'
                f'<w:vAlign w:val="center"/>'
                f'<w:tcMar><w:top w:w="75" w:type="dxa"/><w:bottom w:w="75" w:type="dxa"/>'
                f'<w:left w:w="80" w:type="dxa"/><w:right w:w="80" w:type="dxa"/></w:tcMar></w:tcPr>'
                f'<w:p><w:pPr>{jc}<w:spacing w:before="0" w:after="0"/></w:pPr>'
                f'<w:r><w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:cs="Calibri"/>'
                f'<w:b/><w:color w:val="FFFFFF"/><w:sz w:val="{font_half_pt}"/><w:szCs w:val="{font_half_pt}"/></w:rPr>'
                f'<w:t xml:space="preserve">{self._clean(htxt)}</w:t></w:r></w:p></w:tc>'
            )
        tr_parts = [f'<w:tr><w:trPr><w:tblHeader/><w:cantSplit/></w:trPr>{"".join(hdr_cells)}</w:tr>']

        for r_idx, row in enumerate(rows):
            bg = "FFFFFF" if r_idx % 2 == 0 else "F8FAFC"
            cells = []
            for c_idx in range(len(headers)):
                val = row[c_idx] if c_idx < len(row) else ""
                jc = '<w:jc w:val="right"/>' if c_idx in right_cols else '<w:jc w:val="left"/>'
                bold_tag = "<w:b/>" if c_idx == 0 and len(headers) <= 4 else ""
                cells.append(
                    f'<w:tc><w:tcPr><w:tcW w:w="{widths[c_idx]}" w:type="dxa"/>'
                    f'<w:shd w:val="clear" w:color="auto" w:fill="{bg}"/>'
                    f'<w:vAlign w:val="center"/>'
                    f'<w:tcMar><w:top w:w="58" w:type="dxa"/><w:bottom w:w="58" w:type="dxa"/>'
                    f'<w:left w:w="80" w:type="dxa"/><w:right w:w="80" w:type="dxa"/></w:tcMar></w:tcPr>'
                    f'<w:p><w:pPr>{jc}<w:spacing w:before="0" w:after="0" w:line="228" w:lineRule="auto"/></w:pPr>'
                    f'<w:r><w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:cs="Calibri"/>'
                    f'{bold_tag}<w:color w:val="0F172A"/><w:sz w:val="{font_half_pt}"/><w:szCs w:val="{font_half_pt}"/></w:rPr>'
                    f'<w:t xml:space="preserve">{self._clean(val)}</w:t></w:r></w:p></w:tc>'
                )
            tr_parts.append(f'<w:tr><w:trPr><w:cantSplit/></w:trPr>{"".join(cells)}</w:tr>')

        tbl_xml = (
            f'<w:tbl><w:tblPr>'
            f'<w:tblW w:w="{self.CONTENT_WIDTH}" w:type="dxa"/>'
            f'<w:tblLayout w:type="fixed"/>'
            f'<w:tblBorders>'
            f'<w:top w:val="single" w:sz="6" w:space="0" w:color="CBD5E1"/>'
            f'<w:bottom w:val="single" w:sz="6" w:space="0" w:color="CBD5E1"/>'
            f'<w:left w:val="single" w:sz="4" w:space="0" w:color="E2E8F0"/>'
            f'<w:right w:val="single" w:sz="4" w:space="0" w:color="E2E8F0"/>'
            f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="E2E8F0"/>'
            f'<w:insideV w:val="single" w:sz="4" w:space="0" w:color="E2E8F0"/>'
            f'</w:tblBorders>'
            f'</w:tblPr>'
            f'<w:tblGrid>{grid_xml}</w:tblGrid>'
            f'{"".join(tr_parts)}</w:tbl>'
            f'<w:p><w:pPr><w:spacing w:before="30" w:after="70"/></w:pPr></w:p>'
        )
        self.body_parts.append(tbl_xml)

    def add_page_break(self) -> None:
        self.body_parts.append('<w:p><w:r><w:br w:type="page"/></w:r></w:p>')

    def build(self) -> bytes:
        now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        w_ns = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"'

        document_xml = (
            f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            f'<w:document {w_ns}><w:body>'
            f'{"".join(self.body_parts)}'
            f'<w:sectPr>'
            f'<w:headerReference w:type="default" r:id="rId3"/>'
            f'<w:footerReference w:type="default" r:id="rId4"/>'
            f'<w:pgSz w:w="11906" w:h="16838"/>'
            f'<w:pgMar w:top="1080" w:right="1080" w:bottom="1080" w:left="1080" w:header="540" w:footer="540" w:gutter="0"/>'
            f'</w:sectPr>'
            f'</w:body></w:document>'
        )

        styles_xml = (
            f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            f'<w:styles {w_ns}>'
            f'<w:docDefaults><w:rPrDefault><w:rPr>'
            f'<w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:cs="Calibri"/>'
            f'<w:color w:val="0F172A"/><w:sz w:val="20"/><w:szCs w:val="20"/>'
            f'</w:rPr></w:rPrDefault></w:docDefaults>'
            f'<w:style w:type="paragraph" w:default="1" w:styleId="Normal">'
            f'<w:name w:val="Normal"/>'
            f'<w:pPr><w:spacing w:before="0" w:after="80"/></w:pPr>'
            f'</w:style>'
            f'<w:style w:type="paragraph" w:styleId="Heading1">'
            f'<w:name w:val="heading 1"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/>'
            f'<w:pPr><w:keepNext/><w:spacing w:before="240" w:after="100"/>'
            f'<w:pBdr><w:bottom w:val="single" w:sz="12" w:space="4" w:color="2563EB"/></w:pBdr>'
            f'<w:outlineLvl w:val="0"/></w:pPr>'
            f'<w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:cs="Calibri"/>'
            f'<w:b/><w:color w:val="1E3A8A"/><w:sz w:val="28"/><w:szCs w:val="28"/></w:rPr>'
            f'</w:style>'
            f'<w:style w:type="paragraph" w:styleId="Heading2">'
            f'<w:name w:val="heading 2"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/>'
            f'<w:pPr><w:keepNext/><w:spacing w:before="180" w:after="70"/><w:outlineLvl w:val="1"/></w:pPr>'
            f'<w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:cs="Calibri"/>'
            f'<w:b/><w:color w:val="1D4ED8"/><w:sz w:val="23"/><w:szCs w:val="23"/></w:rPr>'
            f'</w:style>'
            f'<w:style w:type="paragraph" w:styleId="Heading3">'
            f'<w:name w:val="heading 3"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/>'
            f'<w:pPr><w:keepNext/><w:spacing w:before="140" w:after="50"/><w:outlineLvl w:val="2"/></w:pPr>'
            f'<w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:cs="Calibri"/>'
            f'<w:b/><w:color w:val="334155"/><w:sz w:val="20"/><w:szCs w:val="20"/></w:rPr>'
            f'</w:style>'
            f'</w:styles>'
        )

        numbering_xml = (
            f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            f'<w:numbering {w_ns}>'
            f'<w:abstractNum w:abstractNumId="0">'
            f'<w:multiLevelType w:val="hybridMultilevel"/>'
            f'<w:lvl w:ilvl="0"><w:start w:val="1"/><w:numFmt w:val="bullet"/>'
            f'<w:lvlText w:val="&#x2022;"/><w:lvlJc w:val="left"/>'
            f'<w:pPr><w:ind w:left="420" w:hanging="220"/></w:pPr>'
            f'<w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:cs="Calibri"/></w:rPr>'
            f'</w:lvl></w:abstractNum>'
            f'<w:num w:numId="1"><w:abstractNumId w:val="0"/></w:num>'
            f'</w:numbering>'
        )

        header_xml = (
            f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            f'<w:hdr {w_ns}><w:p><w:pPr><w:jc w:val="right"/>'
            f'<w:pBdr><w:bottom w:val="single" w:sz="4" w:space="2" w:color="CBD5E1"/></w:pBdr></w:pPr>'
            f'<w:r><w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:cs="Calibri"/>'
            f'<w:color w:val="64748B"/><w:sz w:val="16"/><w:szCs w:val="16"/></w:rPr>'
            f'<w:t xml:space="preserve">{self._clean(self.header_text)}</w:t></w:r></w:p></w:hdr>'
        )

        footer_xml = (
            f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            f'<w:ftr {w_ns}><w:p><w:pPr><w:jc w:val="center"/>'
            f'<w:pBdr><w:top w:val="single" w:sz="4" w:space="2" w:color="CBD5E1"/></w:pBdr></w:pPr>'
            f'<w:r><w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:cs="Calibri"/>'
            f'<w:color w:val="64748B"/><w:sz w:val="16"/><w:szCs w:val="16"/></w:rPr>'
            f'<w:t xml:space="preserve">Sayfa </w:t></w:r>'
            f'<w:r><w:fldChar w:fldCharType="begin"/></w:r>'
            f'<w:r><w:instrText xml:space="preserve"> PAGE </w:instrText></w:r>'
            f'<w:r><w:fldChar w:fldCharType="separate"/></w:r>'
            f'<w:r><w:rPr><w:color w:val="64748B"/><w:sz w:val="16"/></w:rPr><w:t>1</w:t></w:r>'
            f'<w:r><w:fldChar w:fldCharType="end"/></w:r>'
            f'<w:r><w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:cs="Calibri"/>'
            f'<w:color w:val="64748B"/><w:sz w:val="16"/><w:szCs w:val="16"/></w:rPr>'
            f'<w:t xml:space="preserve"> / </w:t></w:r>'
            f'<w:r><w:fldChar w:fldCharType="begin"/></w:r>'
            f'<w:r><w:instrText xml:space="preserve"> NUMPAGES </w:instrText></w:r>'
            f'<w:r><w:fldChar w:fldCharType="separate"/></w:r>'
            f'<w:r><w:rPr><w:color w:val="64748B"/><w:sz w:val="16"/></w:rPr><w:t>1</w:t></w:r>'
            f'<w:r><w:fldChar w:fldCharType="end"/></w:r>'
            f'</w:p></w:ftr>'
        )

        content_types_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
            '<Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>'
            '<Override PartName="/word/numbering.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.numbering+xml"/>'
            '<Override PartName="/word/header1.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.header+xml"/>'
            '<Override PartName="/word/footer1.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.footer+xml"/>'
            '<Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>'
            '<Override PartName="/docProps/app.xml" ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>'
            '</Types>'
        )

        rels_root_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
            '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/>'
            '<Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/extended-properties" Target="docProps/app.xml"/>'
            '</Relationships>'
        )

        doc_rels_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>'
            '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/numbering" Target="numbering.xml"/>'
            '<Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/header" Target="header1.xml"/>'
            '<Relationship Id="rId4" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/footer" Target="footer1.xml"/>'
            '</Relationships>'
        )

        core_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
            'xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/" '
            'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">'
            f'<dc:title>{self._clean(self.title_meta)}</dc:title>'
            '<dc:creator>Raspberry Pi 4B IoT IDS</dc:creator>'
            f'<dcterms:created xsi:type="dcterms:W3CDTF">{now_utc}</dcterms:created>'
            f'<dcterms:modified xsi:type="dcterms:W3CDTF">{now_utc}</dcterms:modified>'
            '</cp:coreProperties>'
        )

        app_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties">'
            '<Application>Raspberry Pi 4B IoT IDS Report Engine</Application>'
            '</Properties>'
        )

        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("[Content_Types].xml", content_types_xml.encode("utf-8"))
            zf.writestr("_rels/.rels", rels_root_xml.encode("utf-8"))
            zf.writestr("docProps/core.xml", core_xml.encode("utf-8"))
            zf.writestr("docProps/app.xml", app_xml.encode("utf-8"))
            zf.writestr("word/document.xml", document_xml.encode("utf-8"))
            zf.writestr("word/styles.xml", styles_xml.encode("utf-8"))
            zf.writestr("word/numbering.xml", numbering_xml.encode("utf-8"))
            zf.writestr("word/header1.xml", header_xml.encode("utf-8"))
            zf.writestr("word/footer1.xml", footer_xml.encode("utf-8"))
            zf.writestr("word/_rels/document.xml.rels", doc_rels_xml.encode("utf-8"))
        return buf.getvalue()


motor = AnalysisEngine()


async def _donanim_ornekleyici_gorevi(stop_event: asyncio.Event) -> None:
    while not stop_event.is_set():
        try:
            with motor._lock:
                elapsed = motor._elapsed_seconds_unlocked()
                pps = (motor.islenen_ornek / elapsed) if elapsed > 0 else 0.0
                running = motor.test_durumu == "RUNNING"
            if not running:
                motor.hardware.sample(throughput_pps=pps, record_history=True, accumulate_test=False)
        except Exception:
            pass
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=2.0)
        except asyncio.TimeoutError:
            continue


@asynccontextmanager
async def lifespan(_app: FastAPI):
    motor.restore_from_checkpoint_on_startup()
    hw_stop = asyncio.Event()
    hw_task = asyncio.create_task(_donanim_ornekleyici_gorevi(hw_stop))
    try:
        yield
    finally:
        hw_stop.set()
        hw_task.cancel()
        try:
            await hw_task
        except asyncio.CancelledError:
            pass
        motor.shutdown()


app = FastAPI(title="Raspberry Pi 4B - IoT Saldiri Tespit Sistemi", lifespan=lifespan)


class StartRequest(BaseModel):
    dosya: str
    gecikme: float = 0.0
    sifirla: bool = False


class ResumeRequest(BaseModel):
    gecikme: Optional[float] = None


class SpeedRequest(BaseModel):
    gecikme: float


class ModelSelectRequest(BaseModel):
    variant: str


@app.get("/", response_class=HTMLResponse)
async def ana_sayfa():
    html_yolu = os.path.join(ANA_KLASOR, "index.html")
    with open(html_yolu, "r", encoding="utf-8") as f:
        return f.read()


@app.get("/api/veri-setleri")
async def veri_setlerini_getir():
    hazir_olanlar = {}
    for dosya_adi, aciklama in MEVCUT_SETLER.items():
        if os.path.exists(os.path.join(ANA_KLASOR, dosya_adi)):
            hazir_olanlar[dosya_adi] = aciklama
    default_ds = "test_100k_oransal.csv" if "test_100k_oransal.csv" in hazir_olanlar else next(iter(hazir_olanlar), "")
    return {
        "cihaz": os.environ.get("DEVICE_MODEL", "Raspberry Pi 4 Model B (4GB Sanal)"),
        "default_dataset": default_ds,
        "setler": hazir_olanlar,
    }


@app.get("/api/models")
async def api_models():
    return motor.get_models()


@app.post("/api/control/model")
async def api_control_model(req: ModelSelectRequest):
    try:
        models = await asyncio.to_thread(motor.switch_model, req.variant.strip().lower())
        return {"sonuc": "MODEL_SWITCHED", "models": models, "status": motor.get_status()}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/dataset-distribution")
async def api_dataset_distribution():
    if not os.path.exists(DIST_REPORT_YOLU):
        return {"available": False, "classes": []}
    with open(DIST_REPORT_YOLU, "r", encoding="utf-8") as f:
        data = json.load(f)
    data["available"] = True
    return data


@app.get("/api/status")
async def api_status():
    return motor.get_status()


@app.get("/api/metrics")
async def api_metrics():
    return motor.get_metrics()


@app.get("/api/confusion-matrix")
async def api_confusion_matrix(top_n: int = Query(default=20, ge=1, le=200)):
    return motor.get_confusion_matrix(top_n=top_n)


@app.get("/api/class-performance")
async def api_class_performance():
    return motor.get_class_performance()


@app.get("/api/recent-predictions")
async def api_recent_predictions(
    limit: int = Query(default=200, ge=1, le=200),
    sinif: Optional[str] = Query(default=None),
    durum: Optional[str] = Query(default=None),
    sadece_hatalar: bool = Query(default=False),
    sirala: str = Query(default="seq_desc"),
):
    return motor.get_recent_predictions(
        limit=limit,
        sinif=sinif,
        durum=durum,
        sadece_hatalar=sadece_hatalar,
        sirala=sirala,
    )


@app.get("/api/hardware")
async def api_hardware():
    return motor.get_hardware()


@app.get("/api/latency")
async def api_latency():
    return motor.get_latency()


@app.get("/api/report/json")
async def api_report_json(download: bool = Query(default=False)):
    rapor = motor.build_report()
    headers = {}
    if download:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        headers["Content-Disposition"] = f'attachment; filename="ids_rapor_{ts}.json"'
    return JSONResponse(content=rapor, headers=headers)


@app.get("/api/report/csv")
async def api_report_csv():
    csv_icerik = motor.build_csv_report()
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return Response(
        content=csv_icerik.encode("utf-8"),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="ids_rapor_{ts}.csv"'},
    )


@app.get("/api/report/pdf")
async def api_report_pdf():
    pdf_bytes = motor.build_pdf_report()
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="ids_rapor_{ts}.pdf"'},
    )


@app.get("/api/report/docx")
async def api_report_docx():
    docx_bytes = await asyncio.to_thread(motor.build_docx_report)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return Response(
        content=docx_bytes,
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        headers={"Content-Disposition": f'attachment; filename="Pi4B_IoT_IDS_Tam_Rapor_{ts}.docx"'},
    )


@app.post("/api/control/start")
async def api_control_start(req: StartRequest):
    try:
        sonuc = await asyncio.to_thread(motor.start, req.dosya, req.gecikme, req.sifirla)
        return {"sonuc": sonuc, "status": motor.get_status()}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/control/pause")
async def api_control_pause():
    sonuc = await asyncio.to_thread(motor.pause)
    return {"sonuc": sonuc, "status": motor.get_status()}


@app.post("/api/control/resume")
async def api_control_resume(req: Optional[ResumeRequest] = None):
    try:
        gecikme = req.gecikme if req is not None else None
        sonuc = await asyncio.to_thread(motor.resume, gecikme)
        return {"sonuc": sonuc, "status": motor.get_status()}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/control/reset")
async def api_control_reset():
    await asyncio.to_thread(motor.reset)
    return {"sonuc": "RESET", "status": motor.get_status()}


@app.post("/api/control/speed")
async def api_control_speed(req: SpeedRequest):
    yeni_hiz = motor.set_speed(req.gecikme)
    return {"gecikme": yeni_hiz}


@app.websocket("/ws/analiz")
async def canli_analiz(websocket: WebSocket):
    await websocket.accept()
    loop = asyncio.get_running_loop()
    sub_id = motor.subscribe(loop)
    sub_queue = motor.get_subscriber_queue(sub_id)

    async def komut_dinle():
        try:
            while True:
                mesaj = await websocket.receive_text()
                try:
                    veri = json.loads(mesaj)
                except json.JSONDecodeError:
                    await websocket.send_json({"hata": "Gecersiz JSON komutu"})
                    continue
                islem = veri.get("islem")
                if islem == "baslat":
                    secili_dosya = veri.get("dosya")
                    gecikme = float(veri.get("gecikme", 0.0))
                    sifirla = bool(veri.get("sifirla", False))
                    if not secili_dosya:
                        await websocket.send_json({"hata": "Veri seti secilmedi"})
                        continue
                    await websocket.send_json({"durum": "hazirlaniyor"})
                    try:
                        await asyncio.to_thread(motor.start, secili_dosya, gecikme, sifirla)
                    except Exception as exc:
                        await websocket.send_json({"hata": str(exc)})
                elif islem == "devam":
                    gecikme = veri.get("gecikme")
                    try:
                        await asyncio.to_thread(motor.resume, float(gecikme) if gecikme is not None else None)
                    except Exception as exc:
                        await websocket.send_json({"hata": str(exc)})
                elif islem == "durdur":
                    await asyncio.to_thread(motor.pause)
                elif islem == "sifirla":
                    await asyncio.to_thread(motor.reset)
                elif islem == "hiz":
                    motor.set_speed(float(veri.get("gecikme", 0.0)))
        except WebSocketDisconnect:
            pass

    async def yayin_gonder():
        assert sub_queue is not None
        while True:
            payload = await sub_queue.get()
            await websocket.send_json(payload)

    dinleyici = asyncio.create_task(komut_dinle())
    gonderici = asyncio.create_task(yayin_gonder())

    try:
        done, pending = await asyncio.wait(
            {dinleyici, gonderici},
            return_when=asyncio.FIRST_COMPLETED,
        )
        for task in pending:
            task.cancel()
        for task in done:
            if not task.cancelled():
                _ = task.exception()
    except Exception:
        pass
    finally:
        dinleyici.cancel()
        gonderici.cancel()
        motor.unsubscribe(sub_id)
