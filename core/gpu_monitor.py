"""
Piper Voice Studio - Eskandalo System
Módulo de monitorización en tiempo real de GPU (NVIDIA CUDA).
Utiliza nvml.dll mediante ctypes para consultas instantáneas sin sobrecarga de procesos,
con respaldo automático a nvidia-smi.
"""

import ctypes
import os
import subprocess
import sys
from typing import Dict, Any


class GpuMonitor:
    """Monitor de hardware GPU NVIDIA / CUDA en tiempo real."""

    def __init__(self):
        self.available: bool = False
        self.device_name: str = "GPU NVIDIA"
        self._nvml = None
        self.handle = None
        self._init_nvml()

    def _init_nvml(self):
        try:
            self._nvml = ctypes.CDLL("nvml.dll")
            if self._nvml.nvmlInit() == 0:
                self.handle = ctypes.c_void_p()
                if self._nvml.nvmlDeviceGetHandleByIndex(0, ctypes.byref(self.handle)) == 0:
                    self.available = True
                    # Obtener nombre de la tarjeta
                    name_buf = ctypes.create_string_buffer(64)
                    if self._nvml.nvmlDeviceGetName(self.handle, name_buf, 64) == 0:
                        self.device_name = name_buf.value.decode("utf-8", errors="ignore").strip()
        except Exception:
            self.available = False

    def get_stats(self) -> Dict[str, Any]:
        """
        Devuelve el estado actual de uso de la GPU:
        - ok: bool
        - cuda_pct: porcentaje de uso del motor CUDA/3D (0 a 100)
        - vram_used_mb, vram_total_mb
        - vram_used_gb, vram_total_gb
        - temp_c: temperatura en °C
        - device_name: nombre del dispositivo
        """
        if self.available and self.handle and self._nvml:
            try:
                class nvmlUtilization_t(ctypes.Structure):
                    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]

                class nvmlMemory_t(ctypes.Structure):
                    _fields_ = [
                        ("total", ctypes.c_ulonglong),
                        ("free", ctypes.c_ulonglong),
                        ("used", ctypes.c_ulonglong),
                    ]

                util = nvmlUtilization_t()
                res1 = self._nvml.nvmlDeviceGetUtilizationRates(self.handle, ctypes.byref(util))

                mem = nvmlMemory_t()
                res2 = self._nvml.nvmlDeviceGetMemoryInfo(self.handle, ctypes.byref(mem))

                temp = ctypes.c_uint()
                res3 = self._nvml.nvmlDeviceGetTemperature(self.handle, 0, ctypes.byref(temp))

                if res1 == 0 and res2 == 0:
                    used_mb = int(mem.used // (1024 * 1024))
                    total_mb = int(mem.total // (1024 * 1024))
                    return {
                        "ok": True,
                        "cuda_pct": int(util.gpu),
                        "vram_used_mb": used_mb,
                        "vram_total_mb": total_mb,
                        "vram_used_gb": round(used_mb / 1024, 1),
                        "vram_total_gb": round(total_mb / 1024, 1),
                        "temp_c": int(temp.value) if res3 == 0 else 0,
                        "device_name": self.device_name,
                    }
            except Exception:
                pass

        # Fallback a nvidia-smi si nvml no respondió
        try:
            res = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,name",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=1,
                creationflags=0x08000000,  # CREATE_NO_WINDOW
            )
            if res.returncode == 0 and res.stdout.strip():
                parts = [p.strip() for p in res.stdout.strip().split(",")]
                if len(parts) >= 4:
                    used_mb = int(parts[1])
                    total_mb = int(parts[2])
                    name = parts[4] if len(parts) > 4 else self.device_name
                    return {
                        "ok": True,
                        "cuda_pct": int(parts[0]),
                        "vram_used_mb": used_mb,
                        "vram_total_mb": total_mb,
                        "vram_used_gb": round(used_mb / 1024, 1),
                        "vram_total_gb": round(total_mb / 1024, 1),
                        "temp_c": int(parts[3]),
                        "device_name": name,
                    }
        except Exception:
            pass

        return {
            "ok": False,
            "cuda_pct": 0,
            "vram_used_mb": 0,
            "vram_total_mb": 0,
            "vram_used_gb": 0.0,
            "vram_total_gb": 0.0,
            "temp_c": 0,
            "device_name": self.device_name,
        }
