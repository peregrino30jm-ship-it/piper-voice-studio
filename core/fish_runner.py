"""
Piper Voice Studio - Eskandalo System
Módulo de integración y ejecución del servidor Fish Speech 1.4.
Permite levantar el servidor localmente en segundo plano, monitorizar su estado,
abrir la interfaz como aplicación nativa y gestionar los audios generados.
"""

import os
import sys
import time
import subprocess
import threading
import ctypes
from pathlib import Path
from typing import Callable, Optional

user32 = ctypes.windll.user32 if sys.platform == "win32" else None

# Rutas estándar del proyecto
WORKSPACE_DIR = Path(__file__).resolve().parent.parent
FISH_DIR = WORKSPACE_DIR / "fish-speech"
FISH_VENV_PYTHON = FISH_DIR / "venv" / "Scripts" / "python.exe"
FISH_CHECKPOINTS_DIR = FISH_DIR / "checkpoints" / "openaudio-s1-mini"
FISH_PORT = 7860
FISH_URL = f"http://127.0.0.1:{FISH_PORT}/?__theme=dark"


def ensure_fish_pyvenv_linked():
    """Asegura que pyvenv.cfg en fish-speech/venv apunte al intérprete Python 3.11 real del sistema."""
    venv_cfg = FISH_DIR / "venv" / "pyvenv.cfg"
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
                        f"command = {str(cand)} -m venv {str(FISH_DIR / 'venv')}\n"
                    )
                    venv_cfg.write_text(new_cfg, encoding="utf-8")
            except Exception:
                pass
            break

# Navegador Edge de Windows
EDGE_PATHS = [
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
]


class EmbeddedBrowser:
    """Controla una ventana de Edge Chromium embebida en un Frame de Windows."""
    def __init__(self):
        self.proc: Optional[subprocess.Popen] = None
        self.child_hwnd: Optional[int] = None

    def start_and_embed(self, parent_hwnd: int, width: int, height: int) -> bool:
        self.close()
        edge_exe = None
        for p in EDGE_PATHS:
            if p.exists():
                edge_exe = str(p)
                break

        if not edge_exe:
            return False

        user_data = os.path.join(os.environ.get("TEMP", "C:/Temp"), "fish_edge_embed")
        cmd = [
            edge_exe,
            f"--app={FISH_URL}",
            f"--user-data-dir={user_data}",
            "--no-first-run",
            "--disable-extensions",
            "--disable-features=Translate,OptimizationHints",
            "--window-name=FishSpeechEmbedded",
        ]

        self.proc = subprocess.Popen(cmd)

        for _ in range(50):
            time.sleep(0.1)
            found = []

            def cb(hwnd, lparam):
                cls = ctypes.create_unicode_buffer(256)
                user32.GetClassNameW(hwnd, cls, 256)
                if cls.value == "Chrome_WidgetWin_1":
                    pid = ctypes.c_ulong()
                    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
                    if pid.value == self.proc.pid:
                        found.append(hwnd)
                        return False
                return True

            WNDENUMPROC = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_int, ctypes.c_int)
            user32.EnumWindows(WNDENUMPROC(cb), 0)
            if found:
                self.child_hwnd = found[0]
                break

        if self.child_hwnd:
            # 1. Establecer el contenedor padre en Windows
            user32.SetParent(self.child_hwnd, parent_hwnd)

            # 2. Convertir en ventana hija pura (sin bordes, sin título, sin menú de sistema ni botones de cerrar)
            GWL_STYLE = -16
            WS_CHILD = 0x40000000
            WS_VISIBLE = 0x10000000
            WS_CLIPCHILDREN = 0x02000000
            WS_CLIPSIBLINGS = 0x04000000

            new_style = WS_CHILD | WS_VISIBLE | WS_CLIPCHILDREN | WS_CLIPSIBLINGS
            user32.SetWindowLongW(self.child_hwnd, GWL_STYLE, new_style)

            # 3. Quitar cualquier estilo extendido de borde
            GWL_EXSTYLE = -20
            user32.SetWindowLongW(self.child_hwnd, GWL_EXSTYLE, 0)

            # 4. Maximizar dentro del contenedor para fijar en (0, 0) y ocupar el 100% sin posibilidad de mover
            SW_MAXIMIZE = 3
            user32.ShowWindow(self.child_hwnd, SW_MAXIMIZE)

            w = max(width, 800)
            h = max(height, 600)
            user32.SetWindowPos(
                self.child_hwnd, 0, 0, 0, w, h,
                0x0020 | 0x0004 | 0x0040  # SWP_FRAMECHANGED | SWP_NOZORDER | SWP_SHOWWINDOW
            )
            user32.MoveWindow(self.child_hwnd, 0, 0, w, h, True)
            return True

        return False

    def resize(self, width: int, height: int):
        if self.child_hwnd and user32:
            SW_MAXIMIZE = 3
            user32.ShowWindow(self.child_hwnd, SW_MAXIMIZE)
            user32.MoveWindow(self.child_hwnd, 0, 0, max(width, 10), max(height, 10), True)

    def close(self):
        if self.proc:
            try:
                self.proc.kill()
            except Exception:
                pass
            self.proc = None
        self.child_hwnd = None


class FishSpeechRunner:
    def __init__(self, fish_dir: Optional[Path] = None):
        self.fish_dir = Path(fish_dir) if fish_dir else FISH_DIR
        self.python_bin = self.fish_dir / "venv" / "Scripts" / "python.exe"
        self.process: Optional[subprocess.Popen] = None
        self._is_running = False
        self._is_starting = False
        self._monitor_thread: Optional[threading.Thread] = None
        self._stop_requested = False
        self.embedded_browser = EmbeddedBrowser()

    @property
    def is_running(self) -> bool:
        if self.process is not None:
            poll = self.process.poll()
            if poll is not None:
                self._is_running = False
                self._is_starting = False
                return False
            return self._is_running
        return False

    @property
    def is_starting(self) -> bool:
        return self._is_starting

    def check_installed(self) -> dict:
        """Comprueba si Fish Speech y sus componentes están listos."""
        ensure_fish_pyvenv_linked()
        has_dir = self.fish_dir.exists()
        has_python = self.python_bin.exists()
        model_pth = self.fish_dir / "checkpoints" / "openaudio-s1-mini" / "model.pth"
        generator_pth = (
            self.fish_dir
            / "checkpoints"
            / "openaudio-s1-mini"
            / "codec.pth"
        )
        has_models = model_pth.exists() and generator_pth.exists()

        return {
            "has_dir": has_dir,
            "has_python": has_python,
            "has_models": has_models,
            "ready": has_dir and has_python and has_models,
            "fish_dir": str(self.fish_dir),
            "python_bin": str(self.python_bin),
            "model_pth": str(model_pth),
        }

    def start_server(
        self,
        log_callback: Optional[Callable[[str], None]] = None,
        ready_callback: Optional[Callable[[str], None]] = None,
        exit_callback: Optional[Callable[[int], None]] = None,
    ) -> bool:
        """
        Inicia el servidor Fish Speech en segundo plano.
        """
        if self.is_running or self.is_starting:
            if log_callback:
                log_callback("[Fish Speech] El servidor ya se encuentra en ejecución o iniciándose.\n")
            return True

        if not self.python_bin.exists():
            if log_callback:
                log_callback(f"[ERROR] No se encontró el ejecutable de Python en: {self.python_bin}\n")
            return False

        self._stop_requested = False
        self._is_starting = True

        def run_worker():
            try:
                cmd = [
                    str(self.python_bin),
                    "-u",
                    "-m",
                    "tools.run_webui",
                    "--llama-checkpoint-path",
                    "checkpoints/openaudio-s1-mini",
                    "--decoder-checkpoint-path",
                    "checkpoints/openaudio-s1-mini/codec.pth",
                    "--decoder-config-name",
                    "modded_dac_vq",
                    "--theme",
                    "dark",
                ]

                # Ocultar ventana de consola en Windows
                creation_flags = 0
                if sys.platform == "win32":
                    creation_flags = subprocess.CREATE_NO_WINDOW

                if log_callback:
                    log_callback(f"[Fish Speech] Iniciando servidor con Python 3.11 en {self.fish_dir}...\n")
                    log_callback("[Fish Speech] Cargando modelos Llama y VQ-GAN en GPU RTX 4060...\n")

                self.process = subprocess.Popen(
                    cmd,
                    cwd=str(self.fish_dir),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                    creationflags=creation_flags,
                    encoding="utf-8",
                    errors="replace",
                )

                server_ready = False

                for line in iter(self.process.stdout.readline, ""):
                    if not line:
                        break

                    clean_line = line.strip()
                    if log_callback and clean_line:
                        log_callback(f"[Fish] {clean_line}\n")

                    # Detección de arranque exitoso
                    if (
                        "Running on local URL" in clean_line
                        or "Warming up done" in clean_line
                        or "launching the web UI" in clean_line
                    ):
                        if not server_ready:
                            server_ready = True
                            self._is_running = True
                            self._is_starting = False
                            if log_callback:
                                log_callback(f"\n[OK] ¡Servidor Fish Speech 1.4 LISTO en {FISH_URL}!\n\n")
                            if ready_callback:
                                ready_callback(FISH_URL)

                self.process.wait()
                exit_code = self.process.returncode
                self._is_running = False
                self._is_starting = False

                if log_callback:
                    log_callback(f"[Fish Speech] Servidor detenido (código {exit_code}).\n")

                if exit_callback:
                    exit_callback(exit_code)

            except Exception as e:
                self._is_running = False
                self._is_starting = False
                if log_callback:
                    log_callback(f"[ERROR al iniciar Fish Speech]: {e}\n")
                if exit_callback:
                    exit_callback(-1)

        self._monitor_thread = threading.Thread(target=run_worker, daemon=True)
        self._monitor_thread.start()
        return True

    def stop_server(self):
        """Detiene el servidor y la ventana embebida de forma segura."""
        self._stop_requested = True
        self._is_starting = False
        self._is_running = False

        self.embedded_browser.close()

        if self.process is not None:
            try:
                # En Windows, usamos taskkill para matar el proceso y todos sus subprocesos
                if sys.platform == "win32":
                    subprocess.run(
                        ["taskkill", "/F", "/T", "/PID", str(self.process.pid)],
                        capture_output=True,
                        check=False,
                    )
                else:
                    self.process.terminate()
            except Exception:
                pass
            self.process = None

    def embed_ui(self, parent_hwnd: int, width: int, height: int) -> bool:
        """Incrusta la interfaz web de Fish Speech directamente en el frame padre."""
        return self.embedded_browser.start_and_embed(parent_hwnd, width, height)

    def resize_embedded(self, width: int, height: int):
        """Redimensiona la ventana embebida al tamaño del frame contenedor."""
        self.embedded_browser.resize(width, height)

    def close_embedded(self):
        """Cierra la ventana embebida."""
        self.embedded_browser.close()

    def open_ui(self) -> bool:
        """
        Abre la interfaz de Fish Speech en una ventana de aplicación dedicada
        a tamaño completo (maximizada), sin barras de navegación.
        """
        user_data = os.path.join(os.environ.get("TEMP", "C:/Temp"), "fish_speech_app")
        for p in EDGE_PATHS:
            if p.exists():
                try:
                    cmd = [
                        str(p),
                        f"--app={FISH_URL}",
                        f"--user-data-dir={user_data}",
                        "--start-maximized",
                        "--no-first-run",
                        "--disable-extensions",
                    ]
                    subprocess.Popen(cmd)
                    return True
                except Exception:
                    pass

        import webbrowser
        try:
            webbrowser.open_new_tab(FISH_URL)
            return True
        except Exception:
            return False
