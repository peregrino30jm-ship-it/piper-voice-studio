"""
Piper Voice Studio - Eskandalo System
Módulo de ejecución por lotes autónomo para Fish Speech 1.4.
Permite lanzar la generación de 300 audios y metadata.csv en segundo plano,
monitorizando el progreso frase a frase, tiempo restante y registro de eventos.
"""

import os
import sys
import subprocess
import threading
import time
from pathlib import Path
from typing import Callable, Optional, List

WORKSPACE_DIR = Path(__file__).resolve().parent.parent
FISH_DIR = WORKSPACE_DIR / "fish-speech"
FISH_PYTHON = FISH_DIR / "venv" / "Scripts" / "python.exe"
BATCH_SCRIPT = FISH_DIR / "batch_generator.py"

QWEN_DIR = WORKSPACE_DIR / "qwen-tts"
QWEN_PYTHON = QWEN_DIR / "venv" / "Scripts" / "python.exe"
QWEN_BATCH_SCRIPT = QWEN_DIR / "batch_generator.py"

ENGINE_MODELS = {
    "Qwen3-TTS 1.7B (Máxima Calidad)": ("qwen", "Qwen/Qwen3-TTS-12Hz-1.7B-Base"),
    "Qwen3-TTS 0.6B (Ligero / Rápido)": ("qwen", "Qwen/Qwen3-TTS-12Hz-0.6B-Base"),
    "OpenAudio S1-mini (Fish Speech)": ("fish", "openaudio-s1-mini"),
}


def _relink_pyvenv(venv_dir: Path):
    """Asegura que pyvenv.cfg apunte al intérprete Python 3.11 real del sistema."""
    venv_cfg = venv_dir / "pyvenv.cfg"
    if not venv_cfg.is_file():
        return
    py311_candidates = [
        Path(os.path.expandvars(r"%LOCALAPPDATA%\Programs\Python\Python311\python.exe")),
        Path(r"C:\Users") / os.environ.get("USERNAME", "") / r"AppData\Local\Programs\Python\Python311\python.exe",
        Path(r"C:\Program Files\Python311\python.exe"),
    ]
    for cand in py311_candidates:
        if cand.is_file():
            try:
                content = venv_cfg.read_text(encoding="utf-8", errors="ignore")
                real_home = str(cand.parent)
                if f"home = {real_home}" not in content:
                    new_cfg = (
                        f"home = {real_home}\n"
                        f"include-system-site-packages = false\n"
                        f"version = 3.11.9\n"
                        f"executable = {str(cand)}\n"
                        f"command = {str(cand)} -m venv {str(venv_dir)}\n"
                    )
                    venv_cfg.write_text(new_cfg, encoding="utf-8")
            except Exception:
                pass
            break


def ensure_fish_pyvenv_linked():
    """Asegura que pyvenv.cfg en fish-speech/venv apunte al intérprete Python 3.11 real del sistema."""
    _relink_pyvenv(FISH_DIR / "venv")


def ensure_qwen_pyvenv_linked():
    """Asegura que pyvenv.cfg en qwen-tts/venv apunte al intérprete Python 3.11 real del sistema."""
    _relink_pyvenv(QWEN_DIR / "venv")


class FishBatchRunner:
    """Controla el proceso de generación autónoma en lote con Fish Speech."""

    def __init__(self):
        self.process: Optional[subprocess.Popen] = None
        self._thread: Optional[threading.Thread] = None
        self.is_running: bool = False
        self._cancel_requested: bool = False

    def start(
        self,
        ref_audio: str,
        ref_text: str,
        sentences: List[str],
        output_dir: str,
        voice_name: str,
        overwrite: bool = False,
        temperature: float = 0.7,
        top_p: float = 0.8,
        repetition_penalty: float = 1.05,
        engine: str = "qwen",
        model_id: str = "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        language: str = "Spanish",
        on_progress: Optional[Callable[[int, int, str, str, float], None]] = None,
        on_log: Optional[Callable[[str], None]] = None,
        on_finish: Optional[Callable[[bool, str, Optional[str]], None]] = None,
    ) -> bool:
        """
        Inicia la generación en segundo plano en un hilo independiente.
        
        Callbacks:
          on_progress(current, total, filename, speed_str, elapsed_sec)
          on_log(line)
          on_finish(success, message, output_dir)
        """
        if self.is_running:
            if on_log:
                on_log("[WARN] Ya hay una generación por lotes en curso.")
            return False

        if engine == "qwen":
            ensure_qwen_pyvenv_linked()
            py_exe = QWEN_PYTHON
            script_path = QWEN_BATCH_SCRIPT
            work_dir = QWEN_DIR
            engine_label = f"Qwen3-TTS ({model_id})"
        else:
            ensure_fish_pyvenv_linked()
            py_exe = FISH_PYTHON
            script_path = BATCH_SCRIPT
            work_dir = FISH_DIR
            engine_label = "OpenAudio S1-mini"

        if not py_exe.exists():
            if on_log:
                on_log(f"[ERROR] No se encontró el entorno Python de {engine_label} en: {py_exe}")
            if on_finish:
                on_finish(False, f"Python de {engine_label} no encontrado: {py_exe}", None)
            return False

        if not script_path.exists():
            if on_log:
                on_log(f"[ERROR] No se encontró el script batch_generator.py en: {script_path}")
            if on_finish:
                on_finish(False, f"Script batch_generator.py no encontrado: {script_path}", None)
            return False

        # Guardar lista de frases en un archivo temporal
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        temp_lines_file = out_path / "_temp_frases_generacion.txt"
        try:
            with open(temp_lines_file, "w", encoding="utf-8") as f:
                for line in sentences:
                    stripped = line.strip()
                    if stripped:
                        f.write(stripped + "\n")
        except Exception as e:
            if on_log:
                on_log(f"[ERROR] No se pudo guardar el archivo temporal de frases: {e}")
            if on_finish:
                on_finish(False, f"Error al guardar frases temporales: {e}", None)
            return False

        self._cancel_requested = False
        self.is_running = True

        self._thread = threading.Thread(
            target=self._run_worker,
            args=(
                py_exe,
                script_path,
                work_dir,
                engine,
                model_id,
                language,
                ref_audio,
                ref_text,
                str(temp_lines_file),
                output_dir,
                voice_name,
                overwrite,
                temperature,
                top_p,
                repetition_penalty,
                on_progress,
                on_log,
                on_finish,
            ),
            daemon=True,
        )
        self._thread.start()
        return True

    def _run_worker(
        self,
        py_exe: Path,
        script_path: Path,
        work_dir: Path,
        engine: str,
        model_id: str,
        language: str,
        ref_audio: str,
        ref_text: str,
        lines_file: str,
        output_dir: str,
        voice_name: str,
        overwrite: bool,
        temperature: float,
        top_p: float,
        repetition_penalty: float,
        on_progress,
        on_log,
        on_finish,
    ):
        cmd = [
            str(py_exe),
            str(script_path),
            "--ref-audio", str(ref_audio),
            "--lines-file", str(lines_file),
            "--output-dir", str(output_dir),
            "--voice-name", str(voice_name),
            "--temperature", str(temperature),
            "--top-p", str(top_p),
            "--repetition-penalty", str(repetition_penalty),
        ]
        if engine == "qwen" and model_id:
            cmd.extend(["--model-id", model_id])
            if language:
                cmd.extend(["--language", language])
        if ref_text.strip():
            cmd.extend(["--ref-text", ref_text.strip()])
        if overwrite:
            cmd.append("--overwrite")

        if on_log:
            on_log(f"[INFO] Lanzando proceso de generación autónoma ({engine})...")
            on_log(f"[CMD] {cmd[0]} {cmd[1]} ...")

        # Flags para evitar abrir ventana cmd emergente en Windows
        creation_flags = 0x08000000  # CREATE_NO_WINDOW

        success = False
        message = ""
        try:
            self.process = subprocess.Popen(
                cmd,
                cwd=str(work_dir),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                creationflags=creation_flags,
            )

            for raw_line in iter(self.process.stdout.readline, ""):
                line = raw_line.strip()
                if not line:
                    continue

                if line.startswith("PROGRESS|"):
                    parts = line.split("|")
                    if len(parts) >= 6:
                        try:
                            curr = int(parts[1])
                            tot = int(parts[2])
                            fname = parts[3]
                            speed = parts[4]
                            elap = float(parts[5])
                            if on_progress:
                                on_progress(curr, tot, fname, speed, elap)
                        except Exception:
                            pass
                    if on_log:
                        on_log(f"[PROGRESO] {line}")
                elif line.startswith("STATUS|"):
                    msg = line[len("STATUS|"):]
                    if on_log:
                        on_log(f"[ESTADO] {msg}")
                elif line.startswith("READY|"):
                    msg = line[len("READY|"):]
                    if on_log:
                        on_log(f"[LISTO] {msg}")
                elif line.startswith("WARN|"):
                    msg = line[len("WARN|"):]
                    if on_log:
                        on_log(f"[AVISO] {msg}")
                elif line.startswith("ERROR|"):
                    msg = line[len("ERROR|"):]
                    message = msg
                    if on_log:
                        on_log(f"[ERROR] {msg}")
                elif line.startswith("SUCCESS|"):
                    parts = line.split("|")
                    message = parts[1] if len(parts) > 1 else "Completado con éxito."
                    success = True
                    if on_log:
                        on_log(f"[ÉXITO] {message}")
                else:
                    if on_log:
                        on_log(line)

            self.process.stdout.close()
            ret_code = self.process.wait()

            if self._cancel_requested:
                success = False
                message = "Generación cancelada por el usuario."
            elif ret_code == 0 and not message:
                success = True
                message = "Lote generado correctamente."
            elif ret_code != 0 and not message:
                message = f"El proceso terminó con código de salida {ret_code}."

        except Exception as e:
            message = f"Error en la ejecución del generador: {e}"
            if on_log:
                on_log(f"[ERROR] {message}")
        finally:
            self.is_running = False
            self.process = None

            # Limpiar archivo temporal de frases si existe
            try:
                if os.path.exists(lines_file):
                    os.remove(lines_file)
            except Exception:
                pass

            if on_finish:
                on_finish(success, message, output_dir if success else None)

    def cancel(self):
        """Cancela y mata el proceso de generación inmediatamente."""
        self._cancel_requested = True
        if self.process and self.process.poll() is None:
            try:
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(self.process.pid)],
                    capture_output=True,
                    check=False,
                )
            except Exception:
                try:
                    self.process.kill()
                except Exception:
                    pass
        self.is_running = False
