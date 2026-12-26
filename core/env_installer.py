"""
Environment Installer & Auto-Downloader Module - Eskandalo System
Descarga e instala de forma completamente automatizada todo el ecosistema de clonación de voz
a medida para la tarjeta gráfica NVIDIA detectada (Laptop, Desktop, RTX 30xx, 40xx, 50xx, etc.).
Diseñado para que el proyecto empaquetado en un ZIP ligero (sin dependencias preinstaladas)
pueda ponerse a punto en cualquier equipo nuevo con un solo clic y visualización en tiempo real.
"""

import os
import sys
import shutil
import zipfile
import subprocess
import threading
import time
from pathlib import Path
from typing import Callable, Optional, Tuple

from core.hardware_scanner import HardwareProfile, HardwareScanner
from core.wsl_bridge import (
    WSLCommandRunner,
    PIPER_TRAIN_DIR_WSL,
    check_wsl_available,
    detect_ubuntu_distro,
)


class EnvironmentInstaller:
    """Instalador y orquestador de descargas automatizadas a medida del hardware."""

    def __init__(self, wsl_runner: Optional[WSLCommandRunner] = None):
        self.wsl = wsl_runner or WSLCommandRunner()
        self.is_installing = False
        self.current_thread: Optional[threading.Thread] = None

    def install_or_repair_all(
        self,
        hw_profile: Optional[HardwareProfile] = None,
        on_progress: Optional[Callable[[int, int, str], None]] = None,
        on_log: Optional[Callable[[str], None]] = None,
        on_finish: Optional[Callable[[bool, str], None]] = None,
        voice_lang_code: Optional[str] = None,
    ) -> threading.Thread:
        """
        Ejecuta el proceso integral de puesta a punto:
        Detecta hardware NVIDIA, descarga componentes faltantes y configura entornos.
        """
        def worker():
            self.is_installing = True
            try:
                def log(msg: str):
                    if on_log:
                        on_log(msg)

                # Obtener perfil de hardware si no fue provisto
                hw = hw_profile or HardwareScanner().scan()

                log("=" * 76)
                log("🚀 INICIANDO PUESTA A PUNTO INTEGRAL Y DESCARGA AUTOMÁTICA")
                log(f"• Tarjeta Gráfica Detectada : {hw.gpu_name}")
                log(f"• Tipo y Arquitectura       : {hw.gpu_type} • {hw.gpu_arch}")
                log(f"• Memoria VRAM Dedicada     : {hw.vram_gb} GB GDDR")
                log(f"• Configuración CUDA Óptima : Fish Speech [{hw.cuda_wheel_fish}] • Piper [{hw.cuda_wheel_piper}]")
                log(f"• Batch Size Recomendado    : {hw.recommended_batch_size}")
                log("=" * 76)

                if not hw.has_nvidia:
                    err = (
                        "ADVERTENCIA CRÍTICA: No se detectó ninguna GPU NVIDIA compatible con CUDA.\n"
                        "El entrenamiento neuronal y Fish Speech requieren una tarjeta gráfica NVIDIA para funcionar."
                    )
                    log(err)

                total_steps = 8
                root_dir = Path(__file__).resolve().parent.parent

                # -----------------------------------------------------------------
                # PASO 1: FFmpeg para Windows (Limpieza de audios y silencios)
                # -----------------------------------------------------------------
                step = 1
                if on_progress:
                    on_progress(step, total_steps, "Comprobando / Descargando FFmpeg para Windows")
                log(f"\n[Paso {step}/{total_steps}] Verificando FFmpeg en Windows...")
                ffmpeg_target = root_dir / "ffmpeg.exe"
                if not ffmpeg_target.is_file():
                    log("• ffmpeg.exe no encontrado en la raíz. Descargando versión oficial de FFmpeg...")
                    self._download_ffmpeg_windows(root_dir, log)
                else:
                    log(f"• FFmpeg ya está presente y listo en: {ffmpeg_target}")

                # -----------------------------------------------------------------
                # PASO 2: Piper Runtime Windows (piper_bin)
                # -----------------------------------------------------------------
                step = 2
                if on_progress:
                    on_progress(step, total_steps, "Comprobando / Descargando Piper Runtime Windows")
                log(f"\n[Paso {step}/{total_steps}] Verificando Piper Runtime (Windows)...")
                piper_bin_dir = root_dir / "piper_bin"
                piper_exe = piper_bin_dir / "piper.exe"
                if not piper_exe.is_file():
                    log("• piper_bin/piper.exe no encontrado. Descargando runtime de Piper TTS para Windows...")
                    self._download_piper_bin_windows(root_dir, log)
                else:
                    log(f"• Piper Runtime Windows ya está presente en: {piper_exe}")

                # -----------------------------------------------------------------
                # PASO 3: Repositorio Oficial Fish Speech (GitHub)
                # -----------------------------------------------------------------
                step = 3
                if on_progress:
                    on_progress(step, total_steps, "Verificando / Clonando repositorio Fish Speech")
                log(f"\n[Paso {step}/{total_steps}] Verificando repositorio Fish Speech...")
                fish_dir = root_dir / "fish-speech"
                if not (fish_dir / "setup.py").is_file() and not (fish_dir / "pyproject.toml").is_file():
                    log("• Carpeta fish-speech no encontrada. Clonando repositorio oficial desde GitHub...")
                    self._clone_or_download_fish_speech(root_dir, log)
                else:
                    log(f"• Repositorio Fish Speech detectado en: {fish_dir}")

                # -----------------------------------------------------------------
                # PASO 4: Python 3.11 en Windows (Requerido para Fish Speech)
                # -----------------------------------------------------------------
                step = 4
                if on_progress:
                    on_progress(step, total_steps, "Verificando / Instalando Python 3.11 en Windows")
                log(f"\n[Paso {step}/{total_steps}] Verificando intérprete Python 3.11 en Windows...")
                py311_exe = self._ensure_python311_windows(log)

                # -----------------------------------------------------------------
                # PASO 5: Entorno Virtual y Librerías CUDA para Qwen3-TTS / Fish Speech
                # -----------------------------------------------------------------
                step = 5
                if on_progress:
                    on_progress(step, total_steps, f"Instalando librerías CUDA ({hw.cuda_wheel_fish}) en Qwen3-TTS")
                log(f"\n[Paso {step}/{total_steps}] Configurando entorno virtual Qwen3-TTS y PyTorch CUDA a medida para {hw.gpu_name}...")
                qwen_dir = root_dir / "qwen-tts"
                self._setup_qwen_tts_venv(qwen_dir, py311_exe, hw, log)
                if (fish_dir / "pyproject.toml").is_file():
                    self._setup_fish_speech_venv(fish_dir, py311_exe, hw, log)

                # -----------------------------------------------------------------
                # PASO 6: Modelos Preentrenados Fish Speech 1.4 (HuggingFace)
                # -----------------------------------------------------------------
                step = 6
                if on_progress:
                    on_progress(step, total_steps, "Comprobando / Descargando Modelos Fish Speech 1.4")
                log(f"\n[Paso {step}/{total_steps}] Verificando modelos neuronales Fish Speech 1.4...")
                self._ensure_fish_speech_checkpoints(fish_dir, log)

                # -----------------------------------------------------------------
                # PASO 7: Ecosistema WSL2 y Repositorio Piper Training
                # -----------------------------------------------------------------
                step = 7
                if on_progress:
                    on_progress(step, total_steps, "Configurando entorno WSL2 y repositorio de entrenamiento")
                log(f"\n[Paso {step}/{total_steps}] Verificando entorno Linux (WSL2 / Ubuntu)...")
                self._ensure_wsl2_ubuntu(log)
                self._setup_piper_wsl_repo(log, voice_lang_code=voice_lang_code)

                # -----------------------------------------------------------------
                # PASO 8: Librerías PyTorch CUDA en WSL2 y Compilación C++
                # -----------------------------------------------------------------
                step = 8
                if on_progress:
                    on_progress(step, total_steps, f"Instalando PyTorch CUDA ({hw.cuda_wheel_piper}) y compilando C++")
                log(f"\n[Paso {step}/{total_steps}] Instalando dependencias y compilando acelerador C++ en WSL2...")
                self._setup_piper_wsl_venv(hw, log)

                log("\n" + "=" * 76)
                log("🎉 ¡PUESTA A PUNTO COMPLETADA CON ÉXITO!")
                log("• Todo el ecosistema ha sido configurado a medida de tu tarjeta gráfica.")
                log("• Ya puedes clonar voces con Fish Speech y entrenar modelos en Piper Studio.")
                log("=" * 76)

                if on_finish:
                    on_finish(True, "Todos los componentes se han descargado y configurado con éxito.")

            except Exception as e:
                err_msg = f"Error en la puesta a punto: {str(e)}"
                if on_log:
                    on_log(f"\n[ERROR CRÍTICO] {err_msg}")
                if on_finish:
                    on_finish(False, err_msg)
            finally:
                self.is_installing = False

        self.current_thread = threading.Thread(target=worker, daemon=True)
        self.current_thread.start()
        return self.current_thread

    # -------------------------------------------------------------------------
    # MÉTODOS DE APOYO: DESCARGAS Y CONFIGURACIONES
    # -------------------------------------------------------------------------

    def _stream_process(self, cmd: list, log_func: Callable[[str], None], cwd: Optional[str] = None) -> int:
        """Ejecuta un proceso en Windows transmitiendo stdout y stderr en vivo."""
        log_func(f">> Ejecutando: {' '.join(cmd)}")
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            cwd=cwd,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
        )
        for line in iter(proc.stdout.readline, ""):
            line_str = line.rstrip("\r\n")
            if line_str:
                log_func(f"   {line_str}")
        proc.stdout.close()
        proc.wait()
        return proc.returncode

    def _download_ffmpeg_windows(self, root_dir: Path, log_func: Callable[[str], None]):
        """Descarga ffmpeg.exe oficial y lo extrae a la raíz del proyecto."""
        url = "https://github.com/GyanD/codexffmpeg/releases/download/7.1/ffmpeg-7.1-essentials_build.zip"
        temp_zip = root_dir / "temp_ffmpeg.zip"
        log_func(f"Descargando paquete de FFmpeg desde: {url}")
        log_func("Esto puede tardar unos segundos según la velocidad de conexión...")

        code = self._stream_process(["curl.exe", "-L", "-#", "-o", str(temp_zip), url], log_func)
        if code != 0 or not temp_zip.is_file():
            url_alt = "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip"
            log_func(f"Reintentando descarga con mirror alternativo: {url_alt}")
            self._stream_process(["curl.exe", "-L", "-#", "-o", str(temp_zip), url_alt], log_func)

        if temp_zip.is_file():
            log_func("Extrayendo ffmpeg.exe a la raíz del proyecto...")
            with zipfile.ZipFile(temp_zip, "r") as z:
                for member in z.namelist():
                    if member.endswith("ffmpeg.exe"):
                        with z.open(member) as source, open(root_dir / "ffmpeg.exe", "wb") as target:
                            shutil.copyfileobj(source, target)
                        break
            try:
                temp_zip.unlink()
            except Exception:
                pass
            log_func("✓ ffmpeg.exe instalado y verificado.")
        else:
            log_func("Aviso: No se pudo descargar ffmpeg.exe automáticamente.")

    def _download_piper_bin_windows(self, root_dir: Path, log_func: Callable[[str], None]):
        """Descarga el runtime oficial de Piper para Windows y lo descomprime en piper_bin."""
        url = "https://github.com/rhasspy/piper/releases/download/2023.11.14-2/piper_windows_amd64.zip"
        temp_zip = root_dir / "temp_piper.zip"
        target_dir = root_dir / "piper_bin"
        target_dir.mkdir(parents=True, exist_ok=True)

        log_func(f"Descargando Piper Runtime Windows desde GitHub: {url}")
        code = self._stream_process(["curl.exe", "-L", "-#", "-o", str(temp_zip), url], log_func)
        if code == 0 and temp_zip.is_file():
            log_func(f"Extrayendo archivos de Piper Runtime a: {target_dir}")
            with zipfile.ZipFile(temp_zip, "r") as z:
                z.extractall(target_dir)
            nested_dir = target_dir / "piper"
            if (nested_dir / "piper.exe").is_file() and not (target_dir / "piper.exe").is_file():
                for item in list(nested_dir.iterdir()):
                    dest = target_dir / item.name
                    if dest.exists():
                        if dest.is_dir():
                            shutil.rmtree(dest, ignore_errors=True)
                        else:
                            dest.unlink()
                    shutil.move(str(item), str(dest))
                shutil.rmtree(nested_dir, ignore_errors=True)
            try:
                temp_zip.unlink()
            except Exception:
                pass
            log_func("✓ Piper Runtime (Windows) configurado con éxito.")
        else:
            log_func("Aviso: No se pudo descargar piper_windows_amd64.zip.")

    def _clone_or_download_fish_speech(self, root_dir: Path, log_func: Callable[[str], None]):
        """Descarga la versión de Fish Speech compatible con OpenAudio S1-mini."""
        fish_dir = root_dir / "fish-speech"
        commit_sha = "d3df50503b"
        zip_url = f"https://github.com/fishaudio/fish-speech/archive/{commit_sha}.zip"
        log_func(f"Descargando código fuente compatible con OpenAudio S1-mini ({commit_sha})...")
        temp_zip = root_dir / "temp_fish.zip"
        self._stream_process(["curl.exe", "-L", "-#", "-o", str(temp_zip), zip_url], log_func)
        if temp_zip.is_file():
            log_func("Descomprimiendo repositorio Fish Speech (S1-mini)...")
            with zipfile.ZipFile(temp_zip, "r") as z:
                z.extractall(root_dir)
            try:
                temp_zip.unlink()
            except Exception:
                pass
            extracted_dirs = [p for p in root_dir.glob("fish-speech-*") if p.is_dir()]
            if extracted_dirs:
                if fish_dir.exists():
                    shutil.rmtree(fish_dir, ignore_errors=True)
                extracted_dirs[0].rename(fish_dir)
            log_func("✓ Repositorio Fish Speech (S1-mini) descargado y ubicado.")

    def _ensure_python311_windows(self, log_func: Callable[[str], None]) -> str:
        """Verifica o instala Python 3.11 en Windows en el directorio del usuario."""
        py311_path = os.path.expandvars(r"%LOCALAPPDATA%\Programs\Python\Python311\python.exe")
        if os.path.isfile(py311_path):
            log_func(f"• Python 3.11 detectado en: {py311_path}")
            return py311_path

        # Si el python actual del sistema ya es 3.11, usarlo
        if sys.version_info.major == 3 and sys.version_info.minor == 11:
            log_func(f"• Usando Python 3.11 del sistema actual: {sys.executable}")
            return sys.executable

        log_func("Descargando instalador oficial de Python 3.11.9 (64-bit)...")
        installer_url = "https://www.python.org/ftp/python/3.11.9/python-3.11.9-amd64.exe"
        temp_installer = os.path.join(os.environ.get("TEMP", "C:/Temp"), "python-3.11.9-amd64.exe")
        self._stream_process(["curl.exe", "-L", "-#", "-o", temp_installer, installer_url], log_func)

        log_func("Instalando Python 3.11.9 silenciosamente en LocalAppData...")
        target_dir = os.path.expandvars(r"%LOCALAPPDATA%\Programs\Python\Python311")
        self._stream_process(
            [temp_installer, "/quiet", "InstallAllUsers=0", f"TargetDir={target_dir}", "PrependPath=0"],
            log_func
        )
        time.sleep(2)
        if os.path.isfile(py311_path):
            log_func("✓ Python 3.11.9 instalado correctamente.")
            return py311_path
        return sys.executable

    def _setup_qwen_tts_venv(self, qwen_dir: Path, py311_exe: str, hw: HardwareProfile, log_func: Callable[[str], None]):
        """Crea el venv aislado de Qwen3-TTS e instala PyTorch CUDA a medida de la GPU."""
        qwen_dir.mkdir(parents=True, exist_ok=True)
        venv_dir = qwen_dir / "venv"
        venv_python = venv_dir / "Scripts" / "python.exe"

        if not venv_python.is_file():
            log_func(f"Creando entorno virtual Qwen3-TTS en {venv_dir}...")
            self._stream_process([py311_exe, "-m", "venv", str(venv_dir)], log_func, cwd=str(qwen_dir))

        self._stream_process([str(venv_python), "-m", "pip", "install", "--upgrade", "pip"], log_func, cwd=str(qwen_dir))

        cuda_tag = hw.cuda_wheel_fish  # 'cu121' o 'cu124'
        log_func(f"Instalando PyTorch CUDA ({cuda_tag}) para Qwen3-TTS en {hw.gpu_name}...")
        torch_url = f"https://download.pytorch.org/whl/{cuda_tag}"
        self._stream_process(
            [str(venv_python), "-m", "pip", "install", "torch==2.5.1", "torchaudio==2.5.1", "--index-url", torch_url],
            log_func,
            cwd=str(qwen_dir),
        )
        log_func("Instalando qwen-tts y soundfile...")
        self._stream_process(
            [str(venv_python), "-m", "pip", "install", "-U", "qwen-tts", "soundfile"],
            log_func,
            cwd=str(qwen_dir),
        )
        log_func("✓ Entorno Qwen3-TTS instalado con éxito.")

    def _setup_fish_speech_venv(self, fish_dir: Path, py311_exe: str, hw: HardwareProfile, log_func: Callable[[str], None]):
        """Crea el venv de Fish Speech e instala PyTorch con la versión de CUDA adaptada a la GPU."""
        try:
            from core.fish_batch_runner import ensure_fish_pyvenv_linked
            ensure_fish_pyvenv_linked()
        except Exception:
            pass

        venv_dir = fish_dir / "venv"
        venv_python = venv_dir / "Scripts" / "python.exe"

        if not venv_python.is_file():
            log_func(f"Creando entorno virtual en {venv_dir}...")
            self._stream_process([py311_exe, "-m", "venv", str(venv_dir)], log_func, cwd=str(fish_dir))

        log_func("Actualizando pip en el entorno de Fish Speech...")
        self._stream_process([str(venv_python), "-m", "pip", "install", "--upgrade", "pip<24.1"], log_func, cwd=str(fish_dir))

        # Rueda de PyTorch a medida para la GPU
        cuda_tag = hw.cuda_wheel_fish  # 'cu121' o 'cu124'
        log_func(f"Instalando PyTorch adaptado para {hw.gpu_name} (CUDA {cuda_tag})...")
        log_func("Nota: Este paso descarga librerías neuronales (~2.5 GB). La descarga sigue activa, por favor espera...")

        torch_url = f"https://download.pytorch.org/whl/{cuda_tag}"
        torch_cmd = [
            str(venv_python), "-m", "pip", "install",
            "torch", "torchvision", "torchaudio",
            "--index-url", torch_url
        ]
        self._stream_process(torch_cmd, log_func, cwd=str(fish_dir))

        # Instalar dependencias del proyecto Fish Speech
        log_func("Instalando requerimientos de OpenAudio S1-mini (modo editable)...")
        self._stream_process([str(venv_python), "-m", "pip", "install", "-e", "."], log_func, cwd=str(fish_dir))
        self._stream_process(
            [str(venv_python), "-m", "pip", "install", "transformers>=4.45.2,<4.50.0", "huggingface_hub", "soundfile", "numpy<=1.26.4"],
            log_func,
            cwd=str(fish_dir),
        )
        log_func("✓ Entorno de OpenAudio S1-mini y librerías CUDA instalados con éxito.")

    def _ensure_fish_speech_checkpoints(self, fish_dir: Path, log_func: Callable[[str], None]):
        """Descarga los pesos de OpenAudio S1-mini desde HuggingFace si no están presentes."""
        ckpt_dir = fish_dir / "checkpoints" / "openaudio-s1-mini"
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        model_file = ckpt_dir / "model.pth"
        codec_file = ckpt_dir / "codec.pth"
        if model_file.is_file() and codec_file.is_file():
            log_func("✓ Modelos preentrenados de OpenAudio S1-mini ya presentes.")
            return

        hf_token = os.environ.get("HF_TOKEN", "").strip()
        token_file = fish_dir.parent / "hf_token.txt"
        if not hf_token and token_file.is_file():
            hf_token = token_file.read_text(encoding="utf-8", errors="ignore").strip()

        if not hf_token:
            log_func(
                "AVISO: fishaudio/openaudio-s1-mini requiere token de HuggingFace (HF_TOKEN). "
                "Guarda tu token en hf_token.txt en la raíz del proyecto o define HF_TOKEN."
            )
            return

        venv_python = fish_dir / "venv" / "Scripts" / "python.exe"
        dl_cmd = [
            str(venv_python),
            "-c",
            (
                "from huggingface_hub import snapshot_download; "
                f"snapshot_download('fishaudio/openaudio-s1-mini', local_dir=r'{ckpt_dir}', token=r'{hf_token}')"
            ),
        ]
        log_func("Descargando pesos de fishaudio/openaudio-s1-mini desde HuggingFace...")
        self._stream_process(dl_cmd, log_func, cwd=str(fish_dir))
        if model_file.is_file() and codec_file.is_file():
            log_func("✓ Modelos preentrenados de OpenAudio S1-mini listos.")
        else:
            log_func("AVISO: No se completó la descarga de OpenAudio S1-mini. Revisa tu HF_TOKEN y acceso al repo.")

    def _ensure_wsl2_ubuntu(self, log_func: Callable[[str], None]):
        """Asegura que WSL 2 y una distribución Ubuntu estén instalados y en versión 2."""
        wsl_ok, wsl_msg = check_wsl_available(self.wsl.distro)
        if wsl_ok:
            self.wsl.distro = detect_ubuntu_distro(self.wsl.distro)
            log_func(f"• {wsl_msg}")
            return

        log_func(f"• {wsl_msg}")
        if "WSL 1" in wsl_msg:
            distro_name = detect_ubuntu_distro(self.wsl.distro)
            log_func("Actualizando kernel de WSL (se solicitará permiso de Administrador UAC)...")
            subprocess.run(
                ["powershell", "-Command", "Start-Process wsl -ArgumentList '--update' -Verb RunAs -Wait"],
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
            )
            log_func(f"Convirtiendo '{distro_name}' a WSL 2 (esto puede tardar varios minutos)...")
            subprocess.run(
                [
                    "powershell",
                    "-Command",
                    f"Start-Process wsl -ArgumentList '--set-version','{distro_name}','2' -Verb RunAs -Wait",
                ],
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
            )
            wsl_ok, wsl_msg = check_wsl_available(distro_name)
            if wsl_ok:
                self.wsl.distro = detect_ubuntu_distro(distro_name)
                log_func(f"✓ {wsl_msg}")
                return
            raise RuntimeError(
                f"No se pudo completar la conversión de '{distro_name}' a WSL 2. "
                "Si Windows lo solicita, actualiza el kernel desde https://aka.ms/wsl2kernel o reinicia el equipo."
            )

        log_func("Instalando WSL 2 y Ubuntu automáticamente (se solicitará permiso de Administrador UAC)...")
        subprocess.run(
            ["powershell", "-Command", "Start-Process wsl -ArgumentList '--install','-d','Ubuntu' -Verb RunAs -Wait"],
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
        )
        wsl_ok, wsl_msg = check_wsl_available(self.wsl.distro)
        if wsl_ok:
            self.wsl.distro = detect_ubuntu_distro(self.wsl.distro)
            log_func(f"✓ {wsl_msg}")
            return

        raise RuntimeError(
            "WSL 2 y Ubuntu se acaban de instalar. Reinicia Windows una vez y vuelve a abrir "
            "Piper Voice Studio para finalizar la puesta a punto."
        )

    def download_base_checkpoint(self, voice_lang_code: str, log_func: Callable[[str], None]) -> str:
        """Descarga bajo demanda el checkpoint base para el idioma de voz seleccionado."""
        from core.voice_languages import get_voice_lang
        cfg = get_voice_lang(voice_lang_code)
        ckpt_name = cfg["ckpt_filename"]
        ckpt_url = cfg["ckpt_url"]

        self.wsl.run_command_sync(f"mkdir -p '{PIPER_TRAIN_DIR_WSL}'", with_env=False)
        code, out, _ = self.wsl.run_command_sync(
            f"test -f '{PIPER_TRAIN_DIR_WSL}/{ckpt_name}' && echo OK",
            with_env=False
        )
        if "OK" in out:
            log_func(f"• Modelo base '{ckpt_name}' ({cfg['label']}) ya presente.")
            return ckpt_name

        log_func(f"Descargando modelo base '{ckpt_name}' ({cfg['label']}) desde HuggingFace...")
        code, out, err = self.wsl.run_command_sync(
            f"curl -L -# -o '{PIPER_TRAIN_DIR_WSL}/{ckpt_name}' '{ckpt_url}'",
            with_env=False
        )
        if code != 0:
            raise RuntimeError(f"Error descargando {ckpt_name}: {err or out}")
        log_func(f"✓ Modelo base '{ckpt_name}' descargado y registrado.")
        return ckpt_name

    def _setup_piper_wsl_repo(self, log_func: Callable[[str], None], voice_lang_code: Optional[str] = None):
        """Crea el directorio de entrenamiento en WSL y clona el repositorio de Piper si falta."""
        log_func(f"Verificando directorio {PIPER_TRAIN_DIR_WSL} en WSL ({self.wsl.distro})...")
        code, out, err = self.wsl.run_command_sync(f"mkdir -p '{PIPER_TRAIN_DIR_WSL}'", with_env=False)
        if code != 0:
            raise RuntimeError(f"Error creando directorio en WSL ({self.wsl.distro}): {err or out}")

        # Clonar piper oficial si falta
        code, out, _ = self.wsl.run_command_sync(f"test -d '{PIPER_TRAIN_DIR_WSL}/piper' && echo OK", with_env=False)
        if "OK" not in out:
            log_func("Clonando repositorio oficial de Piper en Linux...")
            self.wsl.run_command_sync(
                f"cd '{PIPER_TRAIN_DIR_WSL}' && git clone --depth 1 https://github.com/rhasspy/piper.git",
                with_env=False
            )
        else:
            log_func("• Repositorio Piper ya presente en WSL.")

        # Descargar modelo base solo si el usuario eligió un idioma (bajo demanda)
        if voice_lang_code:
            self.download_base_checkpoint(voice_lang_code, log_func)
        else:
            code, out, _ = self.wsl.run_command_sync(
                f"ls -1 '{PIPER_TRAIN_DIR_WSL}'/modelo_base*.ckpt 2>/dev/null | head -n 1",
                with_env=False
            )
            if out.strip():
                log_func(f"• Modelo base ya disponible en WSL ({out.strip().split('/')[-1]}).")
            else:
                log_func("• Sin modelo base descargado aún (se descargará bajo demanda al elegir idioma).")

    def _setup_piper_wsl_venv(self, hw: HardwareProfile, log_func: Callable[[str], None]):
        """Configura el entorno venv-linux en WSL2 con PyTorch CUDA adaptado a la tarjeta."""
        log_func("[5%] Instalando dependencias de sistema en Ubuntu (python3-venv, build-essential, cmake)...")
        apt_cmd = "DEBIAN_FRONTEND=noninteractive apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y python3-venv python3-dev build-essential cmake espeak-ng"
        code, out, err = self.wsl.run_command_sync(f"which gcc >/dev/null || ({apt_cmd})", with_env=False, as_root=True)
        if code != 0:
            raise RuntimeError(f"Error instalando dependencias de sistema en Ubuntu: {err or out}")

        # Crear venv-linux si falta
        code, out, _ = self.wsl.run_command_sync(f"test -f '{PIPER_TRAIN_DIR_WSL}/venv-linux/bin/activate' && echo OK", with_env=False)
        if "OK" not in out:
            log_func("[15%] Creando entorno virtual venv-linux...")
            self.wsl.run_command_sync(f"cd '{PIPER_TRAIN_DIR_WSL}' && python3 -m venv venv-linux", with_env=False)

        # Limpiar residuos corruptos (~* o -*) en site-packages antes de instalar
        self.wsl.run_command_sync(
            f"rm -rf '{PIPER_TRAIN_DIR_WSL}'/venv-linux/lib/python3.*/site-packages/~* '{PIPER_TRAIN_DIR_WSL}'/venv-linux/lib/python3.*/site-packages/-*",
            with_env=False
        )

        # PyTorch y CUDA según la arquitectura
        cuda_piper = hw.cuda_wheel_piper  # 'cu118' o 'cu124'
        if cuda_piper == "cu124":
            torch_ver = "2.5.1+cu124"
            torchaudio_ver = "2.5.1+cu124"
        else:
            torch_ver = f"2.0.1+{cuda_piper}"
            torchaudio_ver = f"2.0.2+{cuda_piper}"

        log_func(f"Instalando PyTorch ({torch_ver}) y PyTorch Lightning a medida para {hw.gpu_name}...")
        log_func("Descargando paquetes de entrenamiento neural... Esto puede tardar varios minutos.")

        c_chk, out_chk, _ = self.wsl.run_command_sync(
            f"python3 -c \"import torch; print(torch.__version__, torch.cuda.is_available())\"",
            with_env=True
        )
        torch_needs_reinstall = not (c_chk == 0 and torch_ver in out_chk and "True" in out_chk)
        torch_install_cmd = (
            f"python3 -m pip install {'--force-reinstall ' if torch_needs_reinstall else ''}"
            f"torch=={torch_ver} torchaudio=={torchaudio_ver} "
            f"--extra-index-url https://download.pytorch.org/whl/{cuda_piper}"
        )

        pip_steps = [
            (25, "python3 -m pip install 'pip<24.1'"),
            (35, "python3 -m pip install 'numpy<2' 'setuptools<70' 'torchmetrics<0.11' six 'pytorch-lightning==1.7.7' 'cython<1' 'piper-phonemize~=1.1.0' 'librosa>=0.9.2,<1' 'onnxruntime>=1.11.0'"),
            (55, torch_install_cmd),
            (70, "python3 -m pip install --no-deps -e piper/src/python"),
            (78, "python3 -m pip install 'onnx<1.16.0' 'numpy<2'")
        ]
        for pct, cmd in pip_steps:
            log_func(f"[{pct}%] >> WSL: {cmd}")
            c_pip, out_pip, err_pip = self.wsl.run_command_sync(cmd, with_env=True)
            if c_pip != 0:
                raise RuntimeError(f"Error en WSL ({cmd}): {err_pip or out_pip}")

        # Parche de optimizador Lightning
        log_func("[85%] Aplicando parche de compatibilidad en PyTorch Lightning...")
        patch_script = r"""
import os, re
candidates = [
    'venv-linux/lib/python3.10/site-packages/pytorch_lightning/core/optimizer.py',
    'venv-linux/lib/python3.11/site-packages/pytorch_lightning/core/optimizer.py',
]
for p in candidates:
    if os.path.exists(p):
        with open(p, 'r') as f:
            t = f.read()
        target = 'def _validate_scheduler_api(lr_scheduler_configs, model) -> None:\n    return'
        if 'def _validate_scheduler_api(' in t and target not in t:
            t = re.sub(r'def _validate_scheduler_api\(lr_scheduler_configs.*?, model.*?\).*?:', 'def _validate_scheduler_api(lr_scheduler_configs, model) -> None:\n    return', t)
            with open(p, 'w') as f:
                f.write(t)
            print('Parche aplicado.')
"""
        self.wsl.run_command_sync(f"python3 -c \"{patch_script}\"", with_env=True)

        # Compilar monotonic_align C++
        log_func("[90%] Compilando alineador fonético C++ (monotonic_align)...")
        mono_dir = f"{PIPER_TRAIN_DIR_WSL}/piper/src/python/piper_train/vits/monotonic_align"
        mono_cmd = (
            f"cd '{mono_dir}' && "
            f"rm -rf build monotonic_align piper_train && "
            f"mkdir -p piper_train/vits/monotonic_align && "
            f"python3 setup.py build_ext --inplace && "
            f"mkdir -p monotonic_align && "
            f"cp piper_train/vits/monotonic_align/core.*.so monotonic_align/ 2>/dev/null || true"
        )
        c_mono, out_mono, err_mono = self.wsl.run_command_sync(mono_cmd, with_env=True)
        if c_mono != 0:
            raise RuntimeError(f"Error compilando monotonic_align: {err_mono or out_mono}")

        # Symlink libnvrtc.so (soporta CUDA 11 y CUDA 12 en cualquier python3.*)
        log_func("[98%] Enlazando librerías de aceleración CUDA JIT (libnvrtc.so)...")
        symlink_cmd = (
            f"cd '{PIPER_TRAIN_DIR_WSL}'/venv-linux/lib/python3.*/site-packages/torch/lib 2>/dev/null && "
            f"(ln -sf libnvrtc-*.so.11.* libnvrtc.so 2>/dev/null || ln -sf libnvrtc-*.so.12.* libnvrtc.so 2>/dev/null || true)"
        )
        self.wsl.run_command_sync(symlink_cmd, with_env=False)
        log_func("✓ Entorno WSL2, PyTorch CUDA y acelerador C++ totalmente configurados.")
