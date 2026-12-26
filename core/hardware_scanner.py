"""
Hardware Scanner Module - Eskandalo System
Escanea el hardware del equipo con foco exclusivo en tarjetas gráficas NVIDIA.
Detecta arquitectura, VRAM, versión de driver, tipo (laptop vs desktop),
recomienda el batch size óptimo y selecciona las ruedas de CUDA / PyTorch a medida.
"""

import os
import re
import sys
import shutil
import ctypes
import subprocess
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


@dataclass
class HardwareProfile:
    has_nvidia: bool
    gpu_name: str
    gpu_type: str            # 'Portátil (Laptop)' o 'Sobremesa (Desktop)'
    gpu_arch: str            # 'Blackwell (Gen 50)', 'Ada Lovelace (Gen 40)', 'Ampere (Gen 30)', etc.
    vram_gb: float           # Memoria de vídeo dedicada en GB
    driver_version: str      # Versión del driver de NVIDIA
    recommended_batch_size: int
    cuda_wheel_fish: str     # 'cu124' o 'cu121'
    cuda_wheel_piper: str    # 'cu124' o 'cu118'
    ram_total_gb: float
    ram_avail_gb: float
    disk_free_gb: float
    cpu_name: str
    is_compatible: bool
    status_message: str
    non_nvidia_gpus: List[str]


class HardwareScanner:
    """Escanea el hardware del equipo y genera un perfil técnico adaptado a NVIDIA."""

    def __init__(self, target_dir: str = "D:/Proyectos"):
        self.target_dir = target_dir

    def scan(self) -> HardwareProfile:
        non_nvidia_gpus = []
        nvidia_info = self._query_nvidia_smi()

        # Si no se detectó con nvidia-smi, intentar con WMI de Windows
        if not nvidia_info:
            wmi_gpus = self._query_wmi_gpus()
            for g in wmi_gpus:
                if "nvidia" in g["name"].lower():
                    # Encontrada NVIDIA por WMI
                    nvidia_info = {
                        "name": g["name"],
                        "vram_mb": g.get("vram_mb", 0),
                        "driver": g.get("driver", "Desconocido")
                    }
                else:
                    non_nvidia_gpus.append(g["name"])
        else:
            # Buscar otras GPUs (ej. Intel integrada)
            wmi_gpus = self._query_wmi_gpus()
            for g in wmi_gpus:
                if "nvidia" not in g["name"].lower():
                    non_nvidia_gpus.append(g["name"])

        # Memoria RAM del sistema
        ram_total, ram_avail = self._get_ram_info()

        # Espacio en disco disponible
        disk_free = self._get_disk_free(self.target_dir)

        # Nombre de CPU
        cpu_name = self._get_cpu_name()

        # Si NO hay NVIDIA
        if not nvidia_info:
            other_desc = ", ".join(non_nvidia_gpus) if non_nvidia_gpus else "No detectada"
            return HardwareProfile(
                has_nvidia=False,
                gpu_name="No se detectó GPU NVIDIA",
                gpu_type="Desconocido",
                gpu_arch="Incompatible",
                vram_gb=0.0,
                driver_version="",
                recommended_batch_size=2,
                cuda_wheel_fish="cpu",
                cuda_wheel_piper="cpu",
                ram_total_gb=ram_total,
                ram_avail_gb=ram_avail,
                disk_free_gb=disk_free,
                cpu_name=cpu_name,
                is_compatible=False,
                status_message=(
                    f"Incompatible: Se detectó GPU no NVIDIA ({other_desc}). "
                    "Este software requiere obligatoriamente una GPU NVIDIA con núcleos CUDA."
                ),
                non_nvidia_gpus=non_nvidia_gpus
            )

        # Procesar características de la GPU NVIDIA
        name = nvidia_info["name"]
        vram_mb = nvidia_info.get("vram_mb", 0)
        vram_gb = round(vram_mb / 1024.0, 1) if vram_mb > 0 else 8.0
        driver = nvidia_info.get("driver", "")

        # Detección de Laptop vs Sobremesa
        is_laptop = any(k in name.lower() for k in ["laptop", "mobile", "max-q"])
        gpu_type = "Portátil (Laptop)" if is_laptop else "Sobremesa (Desktop)"

        # Detección de Arquitectura y Selección de Ruedas CUDA a Medida
        # RTX 5000 Series (Blackwell)
        if re.search(r"RTX\s*50\d0", name, re.IGNORECASE):
            arch = "Blackwell (Gen 50 - sm_100/120)"
            cuda_fish = "cu124"
            cuda_piper = "cu124"
        # RTX 4000 Series (Ada Lovelace)
        elif re.search(r"RTX\s*40\d0", name, re.IGNORECASE):
            arch = "Ada Lovelace (Gen 40 - sm_89)"
            cuda_fish = "cu121"
            cuda_piper = "cu118"
        # RTX 3000 Series / A100 (Ampere)
        elif re.search(r"RTX\s*30\d0|A100|A10\b|A6000", name, re.IGNORECASE):
            arch = "Ampere (Gen 30 - sm_86)"
            cuda_fish = "cu121"
            cuda_piper = "cu118"
        # RTX 2000 Series / GTX 1600 (Turing)
        elif re.search(r"RTX\s*20\d0|GTX\s*16\d0|T4|Titan RTX", name, re.IGNORECASE):
            arch = "Turing (Gen 20/16 - sm_75)"
            cuda_fish = "cu121"
            cuda_piper = "cu118"
        # GTX 1000 Series (Pascal)
        elif re.search(r"GTX\s*10\d0|P100|Titan X", name, re.IGNORECASE):
            arch = "Pascal (Gen 10 - sm_61)"
            cuda_fish = "cu121"
            cuda_piper = "cu118"
        else:
            arch = "NVIDIA CUDA Compatible"
            cuda_fish = "cu121"
            cuda_piper = "cu118"

        # Recomendación de Batch Size según la VRAM exacta detectada
        if vram_gb >= 20.0:
            rec_batch = 16
        elif vram_gb >= 11.0:
            rec_batch = 12
        elif vram_gb >= 7.5:
            rec_batch = 8
        elif vram_gb >= 5.5:
            rec_batch = 4
        else:
            rec_batch = 2

        is_compatible = True
        prefix = "" if name.upper().startswith("NVIDIA") else "NVIDIA "
        status_msg = f"{prefix}{name} detectada ({vram_gb} GB VRAM). Totalmente compatible con aceleración CUDA."

        return HardwareProfile(
            has_nvidia=True,
            gpu_name=name,
            gpu_type=gpu_type,
            gpu_arch=arch,
            vram_gb=vram_gb,
            driver_version=driver,
            recommended_batch_size=rec_batch,
            cuda_wheel_fish=cuda_fish,
            cuda_wheel_piper=cuda_piper,
            ram_total_gb=ram_total,
            ram_avail_gb=ram_avail,
            disk_free_gb=disk_free,
            cpu_name=cpu_name,
            is_compatible=is_compatible,
            status_message=status_msg,
            non_nvidia_gpus=non_nvidia_gpus
        )

    def _query_nvidia_smi(self) -> Optional[Dict]:
        """Consulta directa a nvidia-smi en Windows."""
        candidate_paths = [
            "nvidia-smi",
            r"C:\Windows\System32\nvidia-smi.exe",
            r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe"
        ]
        for cmd in candidate_paths:
            try:
                proc = subprocess.run(
                    [cmd, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    timeout=5
                )
                if proc.returncode == 0 and proc.stdout.strip():
                    line = proc.stdout.strip().splitlines()[0]
                    parts = [p.strip() for p in line.split(",")]
                    return {
                        "name": parts[0],
                        "vram_mb": int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 8188,
                        "driver": parts[2] if len(parts) > 2 else ""
                    }
            except Exception:
                continue
        return None

    def _query_wmi_gpus(self) -> List[Dict]:
        """Consulta las controladoras de vídeo registradas en Windows mediante CIM/WMI."""
        gpus = []
        try:
            ps_cmd = "Get-CimInstance Win32_VideoController | Select-Object Name, AdapterRAM, DriverVersion | ConvertTo-Json"
            proc = subprocess.run(
                ["powershell", "-NoProfile", "-Command", ps_cmd],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                timeout=8
            )
            if proc.returncode == 0 and proc.stdout.strip():
                import json
                data = json.loads(proc.stdout)
                if isinstance(data, dict):
                    data = [data]
                for item in data:
                    name = item.get("Name", "").strip()
                    if name:
                        raw_ram = item.get("AdapterRAM", 0) or 0
                        vram_mb = int(raw_ram / (1024 * 1024)) if raw_ram else 0
                        gpus.append({
                            "name": name,
                            "vram_mb": vram_mb,
                            "driver": item.get("DriverVersion", "")
                        })
        except Exception:
            pass
        return gpus

    def _get_ram_info(self) -> Tuple[float, float]:
        """Obtiene RAM total y disponible mediante API nativa de Windows."""
        try:
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]
            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
            total_gb = round(stat.ullTotalPhys / (1024 ** 3), 1)
            avail_gb = round(stat.ullAvailPhys / (1024 ** 3), 1)
            return total_gb, avail_gb
        except Exception:
            return 16.0, 8.0

    def _get_disk_free(self, path: str) -> float:
        """Calcula el espacio libre en el disco de destino en GB."""
        try:
            target = path if os.path.exists(path) else os.path.dirname(os.path.abspath(__file__))
            _, _, free_bytes = shutil.disk_usage(target)
            return round(free_bytes / (1024 ** 3), 1)
        except Exception:
            return 50.0

    def _get_cpu_name(self) -> str:
        """Obtiene el nombre de la CPU."""
        try:
            proc = subprocess.run(
                ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                timeout=5
            )
            if proc.returncode == 0 and proc.stdout.strip():
                return proc.stdout.strip().splitlines()[0]
        except Exception:
            pass
        return os.environ.get("PROCESSOR_IDENTIFIER", "CPU x86_64")
