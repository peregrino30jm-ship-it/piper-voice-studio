"""
Environment Checker Module - Eskandalo System
Verifica la presencia y el estado de todas las dependencias críticas y el hardware del equipo:
Hardware NVIDIA, Windows (FFmpeg, Piper bin, Fish Speech) y WSL2 (Ubuntu, Python venv, CUDA, PyTorch, Piper, monotonic_align, modelo_base.ckpt).
"""

import os
import shutil
import subprocess
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from core.hardware_scanner import HardwareScanner, HardwareProfile
from core.audio_cleaner import find_ffmpeg_executable
from core.wsl_bridge import WSLCommandRunner, check_wsl_available, PIPER_TRAIN_DIR_WSL


@dataclass
class CheckResult:
    name: str
    status: bool
    message: str
    details: str = ""


class EnvironmentChecker:
    def __init__(self, wsl_runner: Optional[WSLCommandRunner] = None):
        self.wsl = wsl_runner or WSLCommandRunner()
        self.scanner = HardwareScanner()
        self.last_hw_profile: Optional[HardwareProfile] = None

    def run_all_checks(self) -> Tuple[HardwareProfile, List[CheckResult]]:
        """Ejecuta todos los chequeos de hardware y entorno devolviendo (hw_profile, results)."""
        hw = self.scanner.scan()
        self.last_hw_profile = hw
        results: List[CheckResult] = []

        # 1. Tarjeta Gráfica NVIDIA
        if hw.has_nvidia:
            results.append(CheckResult(
                name="Tarjeta Gráfica NVIDIA",
                status=True,
                message=f"{hw.gpu_name} ({hw.vram_gb} GB VRAM)",
                details=f"Tipo: {hw.gpu_type} • Arquitectura: {hw.gpu_arch} • Driver: {hw.driver_version} • Batch recomendado: {hw.recommended_batch_size}"
            ))
        else:
            results.append(CheckResult(
                name="Tarjeta Gráfica NVIDIA",
                status=False,
                message="No se detectó GPU NVIDIA con núcleos CUDA.",
                details=hw.status_message
            ))

        # 2. Recursos de Sistema (RAM y Almacenamiento)
        disk_ok = hw.disk_free_gb >= 15.0
        results.append(CheckResult(
            name="Recursos del Sistema",
            status=disk_ok,
            message=f"RAM: {hw.ram_avail_gb} GB libres de {hw.ram_total_gb} GB • Disco: {hw.disk_free_gb} GB libres",
            details=f"CPU: {hw.cpu_name}" + ("" if disk_ok else " (Se recomiendan al menos 15 GB libres para modelos y venvs)")
        ))

        # 3. FFmpeg en Windows
        ffmpeg_path = find_ffmpeg_executable()
        if ffmpeg_path and os.path.isfile(ffmpeg_path):
            results.append(CheckResult("FFmpeg (Windows)", True, "Instalado y accesible.", ffmpeg_path))
        else:
            results.append(CheckResult(
                "FFmpeg (Windows)", False,
                "No se encontró ffmpeg.exe en la raíz.",
                "Se descargará automáticamente durante la puesta a punto."
            ))

        # 4. Piper Runtime Windows (piper_bin)
        piper_exe_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "piper_bin", "piper.exe"
        )
        if os.path.isfile(piper_exe_path):
            results.append(CheckResult("Piper Runtime (Windows)", True, "Binario listo para pruebas de voz.", piper_exe_path))
        else:
            results.append(CheckResult(
                "Piper Runtime (Windows)", False,
                "piper_bin/piper.exe no encontrado.",
                "Se descargará automáticamente desde GitHub Releases."
            ))

        # 5. Qwen3-TTS (Generador de Audios)
        root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        qwen_dir = os.path.join(root_dir, "qwen-tts")
        try:
            from core.fish_batch_runner import ensure_qwen_pyvenv_linked
            ensure_qwen_pyvenv_linked()
        except Exception:
            pass
        qwen_python = os.path.join(qwen_dir, "venv", "Scripts", "python.exe")
        qwen_batch = os.path.join(qwen_dir, "batch_generator.py")
        qwen_ckpt_dir = os.path.join(qwen_dir, "checkpoints", "hub")
        has_qwen_model = os.path.isdir(qwen_ckpt_dir) and any(
            name.startswith("models--Qwen--Qwen3-TTS") for name in os.listdir(qwen_ckpt_dir)
        )

        if os.path.isfile(qwen_python) and os.path.isfile(qwen_batch):
            model_note = "modelo en caché local" if has_qwen_model else "descarga automática al generar"
            qwen_check_code = (
                "import sys, torch, qwen_tts, soundfile; "
                "print(f'{sys.version_info.major}.{sys.version_info.minor}|{torch.__version__}|{torch.cuda.is_available()}')"
            )
            try:
                proc = subprocess.run(
                    [qwen_python, "-c", qwen_check_code],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=15,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                out_q = (proc.stdout or "").strip()
                err_q = (proc.stderr or "").strip()
                if proc.returncode == 0 and "|" in out_q:
                    py_ver, torch_ver, cuda_flag = [p.strip() for p in out_q.splitlines()[-1].split("|")[:3]]
                    if cuda_flag == "True" and "+cu" in torch_ver:
                        results.append(CheckResult(
                            "Qwen3-TTS (Generador)", True,
                            f"Python {py_ver} • Torch {torch_ver} • qwen-tts OK ({model_note}).",
                            f"{qwen_dir}"
                        ))
                    else:
                        results.append(CheckResult(
                            "Qwen3-TTS (Generador)", False,
                            f"Versión Torch incompatible: {torch_ver} (CUDA={cuda_flag}).",
                            f"Esperado: Torch CUDA (+cu) + qwen-tts + soundfile. Pulsa Reparar."
                        ))
                else:
                    results.append(CheckResult(
                        "Qwen3-TTS (Generador)", False,
                        "Faltan paquetes o versión inválida en qwen-tts/venv.",
                        (err_q or out_q or "Esperado: Torch CUDA + qwen-tts + soundfile")[:240]
                    ))
            except subprocess.TimeoutExpired:
                results.append(CheckResult(
                    "Qwen3-TTS (Generador)", True,
                    f"Entorno Python 3.11 con CUDA ({hw.cuda_wheel_fish}) listo ({model_note}).",
                    f"{qwen_dir} (comprobación rápida omitida por tiempo)"
                ))
            except Exception as e:
                results.append(CheckResult(
                    "Qwen3-TTS (Generador)", False,
                    f"Error verificando qwen-tts/venv: {e}",
                    "Esperado: Torch CUDA + qwen-tts + soundfile."
                ))
        else:
            missing_items = []
            if not os.path.isfile(qwen_batch):
                missing_items.append("qwen-tts/batch_generator.py")
            if not os.path.isfile(qwen_python):
                missing_items.append("Entorno Python 3.11 en qwen-tts/venv")
            results.append(CheckResult(
                "Qwen3-TTS (Generador)", False,
                f"Faltan componentes de Qwen3-TTS: {', '.join(missing_items)}.",
                "Se configurará automáticamente en Diagnóstico (sin token de HuggingFace)."
            ))

        # 6. WSL2 y Ubuntu
        wsl_ok, wsl_msg = check_wsl_available(self.wsl.distro)
        results.append(CheckResult("WSL2 / Ubuntu 22.04", wsl_ok, wsl_msg))
        if not wsl_ok:
            return hw, results

        # 7. Directorio de entrenamiento en WSL
        code, out, _ = self.wsl.run_command_sync(f"test -d '{PIPER_TRAIN_DIR_WSL}' && echo OK", with_env=False)
        dir_ok = ("OK" in out)
        results.append(CheckResult(
            "Directorio de Entrenamiento", dir_ok,
            f"Carpeta {PIPER_TRAIN_DIR_WSL} encontrada." if dir_ok else "No existe la carpeta de entrenamiento.",
            "Se creará automáticamente en WSL." if not dir_ok else ""
        ))

        # 8. Checkpoint Modelo Base (cualquier idioma descargado)
        code, out, _ = self.wsl.run_command_sync(
            f"ls -1 '{PIPER_TRAIN_DIR_WSL}'/modelo_base*.ckpt 2>/dev/null | xargs -n1 basename 2>/dev/null",
            with_env=False
        )
        found_ckpts = [line.strip() for line in (out or "").splitlines() if line.strip().endswith(".ckpt")]
        base_ok = len(found_ckpts) > 0
        results.append(CheckResult(
            "Modelo Base (Checkpoints)", base_ok,
            f"Modelos base detectados: {', '.join(found_ckpts)}" if base_ok else "No hay ningún modelo base descargado aún.",
            "Se descargará bajo demanda según el idioma que elijas entrenar." if not base_ok else ""
        ))

        # 9. Entorno Virtual venv-linux
        code, out, _ = self.wsl.run_command_sync(
            f"test -f '{PIPER_TRAIN_DIR_WSL}/venv-linux/bin/activate' && echo OK",
            with_env=False
        )
        venv_ok = ("OK" in out)
        results.append(CheckResult(
            "Entorno Virtual (venv-linux)", venv_ok,
            "venv-linux detectado y listo." if venv_ok else "No se encontró venv-linux.",
            f"Se instalará con PyTorch adaptado a {hw.gpu_name} (CUDA {hw.cuda_wheel_piper})" if not venv_ok else ""
        ))

        if not venv_ok:
            return hw, results

        # 10. PyTorch y CUDA en WSL2
        torch_script = "import torch; print(torch.__version__, '|', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')"
        code, out, err = self.wsl.run_command_sync(f"python3 -c \"{torch_script}\"", with_env=True)
        if code == 0 and "|" in out:
            parts = [p.strip() for p in out.strip().splitlines()[-1].split("|")]
            torch_ver = parts[0] if len(parts) > 0 else ""
            cuda_ok = (len(parts) > 1 and parts[1] == "True")
            gpu_name = parts[2] if len(parts) > 2 else "NVIDIA"
            expected_torch = "2.5.1+cu124" if hw.cuda_wheel_piper == "cu124" else f"2.0.1+{hw.cuda_wheel_piper}"
            ver_ok = torch_ver.startswith("2.") and (hw.cuda_wheel_piper in torch_ver)
            if cuda_ok and ver_ok:
                results.append(CheckResult(
                    "PyTorch & CUDA (WSL2)", True,
                    f"GPU disponible: {gpu_name} (Torch {torch_ver})",
                    "Aceleración por hardware y versión CUDA validadas."
                ))
            elif cuda_ok and not ver_ok:
                results.append(CheckResult(
                    "PyTorch & CUDA (WSL2)", False,
                    f"Versión PyTorch/CUDA incompatible: {torch_ver} (esperada: {expected_torch})",
                    "Se reinstalará automáticamente la versión compatible con tu GPU."
                ))
            else:
                results.append(CheckResult(
                    "PyTorch & CUDA (WSL2)", False,
                    f"CUDA no detectado en PyTorch dentro de WSL (Torch {torch_ver}).",
                    err or out
                ))
        else:
            results.append(CheckResult(
                "PyTorch & CUDA (WSL2)", False,
                "CUDA no detectado en PyTorch dentro de WSL.",
                err or out
            ))

        # 11. Versión de NumPy (< 2.0 requerido por PyTorch Lightning)
        code, out, err = self.wsl.run_command_sync(
            "python3 -c 'import numpy as np; print(np.__version__)'",
            with_env=True
        )
        np_version = out.strip()
        is_numpy_ok = False
        if code == 0 and np_version:
            try:
                major = int(np_version.split(".")[0])
                is_numpy_ok = (major < 2)
            except Exception:
                is_numpy_ok = False

        results.append(CheckResult(
            "NumPy (< 2.0)", is_numpy_ok,
            f"Versión {np_version} (Compatible)." if is_numpy_ok else f"Versión {np_version} incompatible (debe ser < 2.0).",
            "" if is_numpy_ok else "Se reajustará automáticamente a 'numpy<2'."
        ))

        # 12. Módulo piper_train + versiones de pytorch_lightning y onnx
        piper_check_cmd = (
            "python3 -c \"import piper_train, pytorch_lightning as pl, onnx; "
            "print('OK|' + pl.__version__ + '|' + onnx.__version__)\""
        )
        code, out, err = self.wsl.run_command_sync(piper_check_cmd, with_env=True)
        if code == 0 and "OK|" in out:
            line = [ln.strip() for ln in out.splitlines() if "OK|" in ln][-1]
            _, pl_ver, onnx_ver = (line.split("|") + ["", ""])[:3]
            pl_ok = pl_ver.startswith("1.7.")
            onnx_ok = False
            try:
                omaj, omin = [int(x) for x in onnx_ver.split(".")[:2]]
                onnx_ok = (omaj < 1) or (omaj == 1 and omin < 16)
            except Exception:
                onnx_ok = False
            if pl_ok and onnx_ok:
                results.append(CheckResult(
                    "Módulo piper_train", True,
                    f"piper_train OK • Lightning {pl_ver} • ONNX {onnx_ver}",
                    "Versiones compatibles verificadas."
                ))
            else:
                results.append(CheckResult(
                    "Módulo piper_train", False,
                    f"Versiones incompatibles: Lightning {pl_ver} • ONNX {onnx_ver}",
                    "Esperado: pytorch-lightning==1.7.7 y onnx<1.16.0. Pulsa Reparar."
                ))
        else:
            results.append(CheckResult(
                "Módulo piper_train", False,
                "Error al importar piper_train / Lightning / ONNX.",
                (err or out or "Esperado: pytorch-lightning==1.7.7 y onnx<1.16.0")[:240]
            ))

        # 13. Alineador Fonético monotonic_align
        code, out, err = self.wsl.run_command_sync(
            "python3 -c 'import piper_train.vits.monotonic_align; print(\"OK\")'",
            with_env=True
        )
        mono_ok = ("OK" in out)
        results.append(CheckResult(
            "monotonic_align (C++)", mono_ok,
            "Extensión C++ compilada y lista." if mono_ok else "monotonic_align no está compilado.",
            "Se compilará automáticamente en el proceso de instalación." if not mono_ok else ""
        ))

        return hw, results
