"""
Piper Voice Studio - Eskandalo System
Ventana dedicada e independiente para Fish Speech 1.4.
Se abre a tamaño completo, muestra el proceso de arranque del servidor en tiempo real
y levanta la interfaz de generación a pantalla completa sin interferir con la ventana principal.
"""

import os
import subprocess
import tkinter as tk
from tkinter import messagebox
import customtkinter as ctk

from core.fish_runner import FishSpeechRunner, FISH_URL, FISH_DIR


class FishSpeechStudioWindow(ctk.CTkToplevel):
    def __init__(self, parent, fish_runner: FishSpeechRunner):
        super().__init__(parent)

        self.parent = parent
        self.runner = fish_runner

        self.title("OpenAudio S1-mini Studio • Proceso de Arranque y Generación de Voces")
        self.geometry("1100x800")
        self.minsize(900, 600)

        # Vincular como ventana hija modal/transitoria para que permanezca SIEMPRE al frente
        try:
            self.transient(parent)
        except Exception:
            pass

        # Abrir directamente a tamaño completo / pantalla completa
        self.after(10, lambda: self.state("zoomed"))

        # Traer al frente
        self.after(100, self.lift)
        self.after(150, self.focus_force)

        self._build_ui()
        self._refresh_status_ui()

    def _build_ui(self):
        # 1. Encabezado principal
        header_frame = ctk.CTkFrame(self, corner_radius=10, fg_color="#181825")
        header_frame.pack(fill="x", padx=15, pady=(12, 6))

        title_box = ctk.CTkFrame(header_frame, fg_color="transparent")
        title_box.pack(side="left", padx=15, pady=10)

        lbl_title = ctk.CTkLabel(
            title_box,
            text="OPENAUDIO S1-MINI STUDIO",
            font=ctk.CTkFont(family="Segoe UI", size=22, weight="bold"),
            text_color="#818cf8"
        )
        lbl_title.pack(anchor="w")

        lbl_sub = ctk.CTkLabel(
            title_box,
            text="Proceso de Arranque y Generación Neuronal de Voces • Aceleración GPU RTX 4060",
            font=ctk.CTkFont(family="Segoe UI", size=13),
            text_color="#94a3b8"
        )
        lbl_sub.pack(anchor="w")

        # Badge de estado del servidor
        self.badge_status = ctk.CTkLabel(
            header_frame,
            text="[ ● SERVIDOR DETENIDO ]",
            font=ctk.CTkFont(family="Segoe UI", size=13, weight="bold"),
            fg_color="#334155",
            corner_radius=6,
            text_color="#94a3b8",
            padx=14,
            pady=8
        )
        self.badge_status.pack(side="right", padx=15, pady=10)

        # 2. Barra de Control de Acciones
        toolbar_frame = ctk.CTkFrame(self, corner_radius=10, fg_color="#1e1e2d")
        toolbar_frame.pack(fill="x", padx=15, pady=6)

        self.btn_start = ctk.CTkButton(
            toolbar_frame,
            text="▶ Iniciar Servidor Fish",
            font=ctk.CTkFont(weight="bold", size=13),
            fg_color="#16a34a",
            hover_color="#15803d",
            width=200,
            height=38,
            command=self._on_start_clicked
        )
        self.btn_start.pack(side="left", padx=(12, 6), pady=8)

        self.btn_stop = ctk.CTkButton(
            toolbar_frame,
            text="■ Detener Servidor",
            font=ctk.CTkFont(weight="bold", size=13),
            fg_color="#dc2626",
            hover_color="#b91c1c",
            width=150,
            height=38,
            state="disabled",
            command=self._on_stop_clicked
        )
        self.btn_stop.pack(side="left", padx=6, pady=8)

        self.btn_open_gen = ctk.CTkButton(
            toolbar_frame,
            text="🌐 Abrir Estudio de Generación",
            font=ctk.CTkFont(weight="bold", size=13),
            fg_color="#6366f1",
            hover_color="#4f46e5",
            width=240,
            height=38,
            state="disabled",
            command=self._on_open_gen_clicked
        )
        self.btn_open_gen.pack(side="left", padx=6, pady=8)

        self.btn_back = ctk.CTkButton(
            toolbar_frame,
            text="⬅️ Volver a Piper Studio",
            width=170,
            height=38,
            fg_color="#334155",
            hover_color="#475569",
            command=self._on_back_clicked
        )
        self.btn_back.pack(side="right", padx=(6, 12), pady=8)

        self.btn_open_folder = ctk.CTkButton(
            toolbar_frame,
            text="📁 Carpeta Fish",
            fg_color="#334155",
            hover_color="#475569",
            width=130,
            height=38,
            command=self._on_open_folder_clicked
        )
        self.btn_open_folder.pack(side="right", padx=6, pady=8)

        # 3. Guía informativa de pasos
        info_frame = ctk.CTkFrame(self, corner_radius=8, fg_color="#13141f")
        info_frame.pack(fill="x", padx=15, pady=4)

        info_text = (
            "💡 Pasos: "
            "1. Haz clic en '▶ Iniciar Servidor Fish' (observa abajo el proceso de carga de modelos en tu RTX 4060) | "
            "2. En ~15 segundos el estudio de generación se abrirá automáticamente a pantalla completa | "
            "3. Carga tu muestra de voz de referencia (5-15s) y genera las 300 frases de entrenamiento para Piper."
        )
        ctk.CTkLabel(
            info_frame,
            text=info_text,
            font=ctk.CTkFont(size=12),
            text_color="#cbd5e1"
        ).pack(padx=12, pady=8, anchor="w")

        # 4. Terminal amplia a pantalla completa para el proceso de arranque
        log_header = ctk.CTkFrame(self, fg_color="transparent")
        log_header.pack(fill="x", padx=15, pady=(8, 2))

        ctk.CTkLabel(
            log_header,
            text="Proceso de Arranque y Registro en Tiempo Real (GPU RTX 4060):",
            font=ctk.CTkFont(weight="bold", size=13)
        ).pack(side="left")

        btn_clear = ctk.CTkButton(
            log_header,
            text="Limpiar Log",
            width=90,
            height=26,
            fg_color="#334155",
            hover_color="#475569",
            command=self._clear_log
        )
        btn_clear.pack(side="right")

        self.txt_log = ctk.CTkTextbox(
            self,
            font=ctk.CTkFont(family="Consolas", size=12),
            fg_color="#090a10",
            text_color="#e2e8f0"
        )
        self.txt_log.pack(fill="both", expand=True, padx=15, pady=(2, 12))
        self._make_readonly(self.txt_log)

    def _make_readonly(self, widget):
        target = getattr(widget, "_textbox", widget)
        def on_key(event):
            is_ctrl = bool(event.state & 0x0004)
            if is_ctrl and event.keysym.lower() in ("c", "a"):
                return None
            if event.keysym in ("Up", "Down", "Left", "Right", "Prior", "Next", "Home", "End"):
                return None
            return "break"

        target.bind("<Key>", on_key)
        target.bind("<KeyPress>", on_key)
        target.bind("<<Paste>>", lambda e: "break")
        target.bind("<<Cut>>", lambda e: "break")
        target.bind("<<Clear>>", lambda e: "break")

    def _refresh_status_ui(self):
        """Actualiza la interfaz según el estado del servidor."""
        if self.runner.is_running:
            self.badge_status.configure(
                text=f"[ ✔ SERVIDOR EN LÍNEA: {FISH_URL} ]",
                fg_color="#15803d",
                text_color="#dcfce7"
            )
            self.btn_start.configure(state="disabled")
            self.btn_stop.configure(state="normal")
            self.btn_open_gen.configure(state="normal")
        elif self.runner.is_starting:
            self.badge_status.configure(
                text="[ ⚡ CARGANDO MODELOS EN GPU (RTX 4060)... ]",
                fg_color="#854d0e",
                text_color="#fef08a"
            )
            self.btn_start.configure(state="disabled")
            self.btn_stop.configure(state="normal")
            self.btn_open_gen.configure(state="disabled")
        else:
            self.badge_status.configure(
                text="[ ● SERVIDOR DETENIDO ]",
                fg_color="#334155",
                text_color="#94a3b8"
            )
            self.btn_start.configure(state="normal")
            self.btn_stop.configure(state="disabled")
            self.btn_open_gen.configure(state="disabled")

    def append_log(self, text: str):
        """Añade texto a la consola de logs en vivo."""
        def do_append():
            self.txt_log.insert("end", text)
            self.txt_log.see("end")
        self.after(0, do_append)

    def _clear_log(self):
        self.txt_log.delete("1.0", "end")

    def _on_start_clicked(self):
        chk = self.runner.check_installed()
        if not chk["has_python"]:
            messagebox.showerror(
                "Error de Entorno",
                f"No se encontró el ejecutable de Python en:\n{chk['python_bin']}\n\n"
                "Verifica la pestaña 'Diagnóstico de Entorno' para auto-reparar el sistema.",
                parent=self,
            )
            return

        if not chk["has_models"]:
            messagebox.showwarning(
                "Modelos Incompletos",
                "Faltan los archivos de modelo en fish-speech/checkpoints/openaudio-s1-mini/\n"
                "Verifica que contenga 'model.pth' y 'codec.pth'.",
                parent=self,
            )

        self.runner.start_server(
            log_callback=self.append_log,
            ready_callback=self._on_server_ready,
            exit_callback=self._on_server_exit
        )
        self._refresh_status_ui()

    def _on_server_ready(self, url: str):
        def ui_update():
            self._refresh_status_ui()
            # Abrir automáticamente el estudio de generación a pantalla completa
            self.runner.open_ui()
        self.after(0, ui_update)

    def _on_server_exit(self, code: int):
        self.after(0, self._refresh_status_ui)

    def _on_stop_clicked(self):
        self.runner.stop_server()
        self.append_log("[Fish Speech] Servidor detenido por el usuario.\n")
        self._refresh_status_ui()

    def _on_open_gen_clicked(self):
        self.runner.open_ui()

    def _on_open_folder_clicked(self):
        if FISH_DIR.exists():
            os.startfile(str(FISH_DIR))
        else:
            messagebox.showwarning("Atención", f"No se encontró la carpeta: {FISH_DIR}")

    def _on_back_clicked(self):
        self.withdraw()
