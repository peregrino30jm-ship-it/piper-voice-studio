"""
WSL Bridge Module
Facilita la ejecución de comandos dentro de WSL2 (Ubuntu 22.04),
conversión bidireccional de rutas y control de procesos en segundo plano.
"""

import os
import re
import subprocess
import threading
from typing import Callable, Optional, Tuple, List


_proj_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_drive_letter = os.path.splitdrive(_proj_root)[0].lower().rstrip(":") or "d"
PIPER_TRAIN_DIR_WSL = f"/mnt/{_drive_letter}/Proyectos/piper-entrenamiento"
VENV_ACTIVATE_WSL = f"{PIPER_TRAIN_DIR_WSL}/venv-linux/bin/activate"
DEFAULT_WSL_DISTRO = "Ubuntu-22.04"


def win_to_wsl_path(win_path: str) -> str:
    """Convierte una ruta de Windows (ej: D:\\Proyectos\\Voz) a ruta WSL (/mnt/d/Proyectos/Voz)."""
    norm = os.path.abspath(win_path).replace("\\", "/")
    # Detectar letra de unidad (ej: D:/...)
    match = re.match(r"^([a-zA-Z]):/(.*)", norm)
    if match:
        drive = match.group(1).lower()
        rest = match.group(2)
        return f"/mnt/{drive}/{rest}"
    return norm


def wsl_to_win_path(wsl_path: str) -> str:
    """Convierte una ruta WSL (ej: /mnt/d/Proyectos/Voz) a ruta Windows (D:/Proyectos/Voz)."""
    match = re.match(r"^/mnt/([a-zA-Z])/(.*)", wsl_path)
    if match:
        drive = match.group(1).upper()
        rest = match.group(2)
        return f"{drive}:/{rest}".replace("/", os.sep)
    return wsl_path


def detect_ubuntu_distro(preferred: str = DEFAULT_WSL_DISTRO) -> str:
    """Detecta el nombre exacto de la distribución Ubuntu instalada en WSL."""
    try:
        proc = subprocess.run(
            ["wsl.exe", "-l", "-q"],
            capture_output=True,
            text=True,
            encoding="utf-16le",
            errors="ignore",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
        )
        distros = [line.strip().replace("\x00", "") for line in (proc.stdout or "").splitlines() if line.strip()]
        for d in distros:
            if d.lower() == preferred.lower():
                return d
        for d in distros:
            if "ubuntu" in d.lower():
                return d
    except Exception:
        pass
    return preferred


def check_wsl_available(distro: str = DEFAULT_WSL_DISTRO) -> Tuple[bool, str]:
    """Comprueba si WSL está instalado, contiene Ubuntu y ejecuta WSL Versión 2."""
    try:
        proc = subprocess.run(
            ["wsl.exe", "-l", "-v"],
            capture_output=True,
            text=True,
            encoding="utf-16le",
            errors="ignore",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
        )
        output = (proc.stdout or "").replace("\x00", "")
        found_name = None
        found_ver = None

        for raw_line in output.splitlines():
            line = raw_line.strip().lstrip("*").strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 3:
                continue
            name, ver = parts[0], parts[-1]
            if ver not in ("1", "2"):
                continue
            if name.lower() == distro.lower():
                found_name, found_ver = name, ver
                break
            if "ubuntu" in name.lower() and found_name is None:
                found_name, found_ver = name, ver

        if found_name:
            if found_ver == "2":
                return True, f"WSL2 y la distribución '{found_name}' están operativos."
            return False, f"La distribución '{found_name}' está en WSL 1 (sin soporte GPU/CUDA). Se actualizará a WSL 2."
        return False, "WSL2 / Ubuntu no está instalado. Se instalará automáticamente."
    except Exception as e:
        return False, f"Error comprobando WSL: {str(e)}"


class WSLCommandRunner:
    """Ejecuta comandos dentro de WSL2 con soporte de streaming de logs y cancelación segura."""

    def __init__(self, distro: str = DEFAULT_WSL_DISTRO):
        self.distro = detect_ubuntu_distro(distro) if distro == DEFAULT_WSL_DISTRO else distro
        self.process: Optional[subprocess.Popen] = None
        self._is_running = False

    @property
    def is_running(self) -> bool:
        return self._is_running

    def run_command_sync(self, command: str, with_env: bool = True, as_root: bool = False) -> Tuple[int, str, str]:
        """Ejecuta un comando en WSL de forma síncrona y devuelve (código, stdout, stderr)."""
        full_cmd = self._build_full_command(command, with_env=with_env)
        try:
            cmd_args = ["wsl.exe", "-d", self.distro]
            if as_root:
                cmd_args.extend(["-u", "root"])
            cmd_args.extend(["--", "bash", "-c", full_cmd])
            proc = subprocess.run(
                cmd_args,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
            )
            return proc.returncode, proc.stdout, proc.stderr
        except Exception as e:
            return -1, "", str(e)

    def run_command_stream(
        self,
        command: str,
        on_stdout_line: Optional[Callable[[str], None]] = None,
        on_stderr_line: Optional[Callable[[str], None]] = None,
        on_finish: Optional[Callable[[int], None]] = None,
        with_env: bool = True,
    ) -> threading.Thread:
        """
        Ejecuta un comando en segundo plano transmitiendo la salida línea por línea.
        """
        full_cmd = self._build_full_command(command, with_env=with_env)

        def worker():
            self._is_running = True
            try:
                self.process = subprocess.Popen(
                    ["wsl.exe", "-d", self.distro, "--", "bash", "-c", full_cmd],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
                )

                def read_stream(stream, callback):
                    if not stream or not callback:
                        return
                    for line in iter(stream.readline, ""):
                        callback(line.rstrip("\r\n"))
                    stream.close()

                t_out = threading.Thread(target=read_stream, args=(self.process.stdout, on_stdout_line), daemon=True)
                t_err = threading.Thread(target=read_stream, args=(self.process.stderr, on_stderr_line or on_stdout_line), daemon=True)

                t_out.start()
                t_err.start()

                self.process.wait()
                t_out.join()
                t_err.join()
                ret = self.process.returncode
            except Exception as e:
                if on_stderr_line:
                    on_stderr_line(f"Excepción en WSL runner: {str(e)}")
                ret = -1
            finally:
                self._is_running = False
                if on_finish:
                    on_finish(ret)

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        return thread

    def stop_training_gracefully(self) -> Tuple[bool, str]:
        """
        Envía SIGINT (equivalente a Ctrl + C) a piper_train dentro de WSL
        para que PyTorch Lightning guarde el último checkpoint de forma limpia.
        """
        try:
            # Enviamos SIGINT al proceso de piper_train
            res = subprocess.run(
                ["wsl.exe", "-d", self.distro, "--", "pkill", "-INT", "-f", "piper_train"],
                capture_output=True,
                text=True,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
            )
            return True, "Señal de detención suave (SIGINT/Ctrl+C) enviada al entrenamiento."
        except Exception as e:
            return False, f"Error al enviar señal de parada: {str(e)}"

    def force_kill(self) -> Tuple[bool, str]:
        """Fuerza la detención inmediata de cualquier proceso piper_train restante."""
        try:
            subprocess.run(
                ["wsl.exe", "-d", self.distro, "--", "pkill", "-9", "-f", "piper_train"],
                capture_output=True,
                text=True,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
            )
            if self.process:
                self.process.terminate()
            return True, "Proceso finalizado de forma forzada."
        except Exception as e:
            return False, f"Error al forzar detención: {str(e)}"

    def restart_wsl(self) -> Tuple[bool, str]:
        """
        Reinicia el subsistema WSL2 para limpiar contextos de GPU bloqueados,
        liberar controladores CUDA desincronizados tras suspensión de Windows y restaurar la GPU.
        """
        import time
        try:
            self.force_kill()
            subprocess.run(
                ["wsl.exe", "--shutdown"],
                capture_output=True,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                timeout=15
            )
            time.sleep(2)
            check_ok, msg = check_wsl_available(self.distro)
            if check_ok:
                return True, "Subsistema WSL2 y controlador de GPU reiniciados y restaurados correctamente."
            return True, "Reinicio de WSL2 completado."
        except Exception as e:
            return False, f"Error al reiniciar WSL2: {str(e)}"

    def _build_full_command(self, user_cmd: str, with_env: bool = True) -> str:
        """Agrega export de LD_LIBRARY_PATH, activación del venv y cd al directorio de trabajo."""
        if not with_env:
            return user_cmd
        return (
            f"export PYTHONNOUSERSITE=1 && "
            f"export PATH='{PIPER_TRAIN_DIR_WSL}/venv-linux/bin':\"$PATH\" && "
            f"export LD_LIBRARY_PATH=/usr/lib/wsl/lib:{PIPER_TRAIN_DIR_WSL}/venv-linux/lib/python3.10/site-packages/torch/lib:\"$LD_LIBRARY_PATH\" && "
            f"source '{VENV_ACTIVATE_WSL}' 2>/dev/null && "
            f"cd '{PIPER_TRAIN_DIR_WSL}' && "
            f"{user_cmd}"
        )
