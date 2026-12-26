"""
Piper Voice Studio - Eskandalo System
Ventana de Generación Autónoma de Datasets por Lotes con Fish Speech 1.4.
Permite ingresar el audio de referencia, pegar o cargar las 300 frases en un cajón de texto,
generar secuencialmente los audios y metadata.csv, y enviarlos directamente a Piper Studio.
"""

import os
import time
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox
import customtkinter as ctk

from core.fish_batch_runner import FishBatchRunner, ENGINE_MODELS
from core.sound_notifier import play_victory_fanfare

DEFAULT_WORKSPACE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class FishBatchStudioWindow(ctk.CTkToplevel):
    """Ventana independiente a pantalla completa para generación de datasets."""

    def __init__(self, parent, initial_voice_name: str = "nueva_voz", on_dataset_ready=None, initial_language: str = "Spanish"):
        super().__init__(parent)
        self.qwen_language = initial_language or "Spanish"

        self.parent = parent
        self.runner = FishBatchRunner()
        self.on_dataset_ready = on_dataset_ready

        self.title("Qwen3-TTS Studio • Generador Autónomo de Dataset de Voces")
        self.geometry("1200x850")
        self.minsize(980, 680)

        # Vincular como ventana hija modal/transitoria para que permanezca SIEMPRE al frente
        try:
            self.transient(parent)
        except Exception:
            pass

        # Iniciar maximizado en pantalla completa directamente y capturar foco
        self.after(10, lambda: self.state("zoomed"))
        self.after(60, self._bring_to_front)

        # Variables de control
        self.engine_choice_var = tk.StringVar(value="Qwen3-TTS 1.7B (Máxima Calidad)")
        self.ref_audio_var = tk.StringVar(value="")
        self.ref_text_var = tk.StringVar(value="")
        self.voice_name_var = tk.StringVar(value=initial_voice_name if initial_voice_name else "nueva_voz")
        self.output_dir_var = tk.StringVar(
            value=f"{DEFAULT_WORKSPACE}\\Voz {self.voice_name_var.get()}"
        )
        self.overwrite_var = tk.BooleanVar(value=False)
        self.temperature_var = tk.DoubleVar(value=0.7)
        self.top_p_var = tk.DoubleVar(value=0.8)
        self.rep_penalty_var = tk.DoubleVar(value=1.05)

        # Variables de tiempo y estado
        self.start_time = 0.0
        self.total_target = 300
        self.current_completed_dir = ""

        # Detección automática de audio de referencia conocido si existe
        default_ref = Path(f"{DEFAULT_WORKSPACE}\\Voz chiquito\\1chiquito_referencia_limpio.wav")
        if default_ref.exists():
            self.ref_audio_var.set(str(default_ref))

        # Auto-actualizar carpeta de salida cuando cambia el nombre de la voz
        self.voice_name_var.trace_add("write", self._on_voice_name_change)

        self._build_ui()
        self._update_sentence_count()

        # Protocolo de cierre
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _on_voice_name_change(self, *args):
        vname = self.voice_name_var.get().strip()
        if vname:
            self.output_dir_var.set(f"{DEFAULT_WORKSPACE}\\Voz {vname}")

    def _build_ui(self):
        # 1. Encabezado principal
        header_frame = ctk.CTkFrame(self, corner_radius=10, fg_color="#181825")
        header_frame.pack(fill="x", padx=14, pady=(10, 6))

        title_box = ctk.CTkFrame(header_frame, fg_color="transparent")
        title_box.pack(side="left", padx=14, pady=10)

        lbl_title = ctk.CTkLabel(
            title_box,
            text="QWEN3-TTS STUDIO • GENERADOR AUTÓNOMO DE DATASETS",
            font=ctk.CTkFont(family="Segoe UI", size=21, weight="bold"),
            text_color="#818cf8",
        )
        lbl_title.pack(anchor="w")

        lbl_sub = ctk.CTkLabel(
            title_box,
            text="Clona la voz de referencia con Qwen3-TTS y genera automáticamente los 300 audios + metadata.csv en GPU NVIDIA",
            font=ctk.CTkFont(family="Segoe UI", size=13),
            text_color="#94a3b8",
        )
        lbl_sub.pack(anchor="w")

        self.status_badge = ctk.CTkLabel(
            header_frame,
            text="[ ● LISTO PARA GENERAR ]",
            font=ctk.CTkFont(family="Segoe UI", size=13, weight="bold"),
            fg_color="#334155",
            corner_radius=6,
            text_color="#cbd5e1",
            padx=14,
            pady=8,
        )
        self.status_badge.pack(side="right", padx=14, pady=10)

        # 2. Contenedor Central Dividido en 2 Columnas (Izquierda: Configuración / Derecha: Cajón de Frases)
        main_split = ctk.CTkFrame(self, fg_color="transparent")
        main_split.pack(fill="x", padx=14, pady=4)
        main_split.grid_columnconfigure(0, weight=5)  # Columna Izquierda (Config en 2 columnas)
        main_split.grid_columnconfigure(1, weight=5)  # Columna Derecha (Cajón de Frases)
        main_split.grid_rowconfigure(0, weight=1)

        self._build_left_config_panel(main_split)
        self._build_right_sentences_panel(main_split)

        # 3. Panel Inferior de Progreso, Métricas y Consola Amplia
        self._build_bottom_progress_panel()

    def _build_left_config_panel(self, parent):
        left_frame = ctk.CTkFrame(parent, corner_radius=10, fg_color="#1e1e2d")
        left_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 6), pady=0)

        ctk.CTkLabel(
            left_frame,
            text="1. Configuración de Voz y Salida",
            font=ctk.CTkFont(size=15, weight="bold"),
            text_color="#38bdf8",
        ).pack(anchor="w", padx=14, pady=(10, 6))

        # Grid de 2 columnas para compactar verticalmente la configuración
        grid_cfg = ctk.CTkFrame(left_frame, fg_color="transparent")
        grid_cfg.pack(fill="x", padx=14, pady=(0, 4))
        grid_cfg.grid_columnconfigure(0, weight=1, uniform="cfg_col")
        grid_cfg.grid_columnconfigure(1, weight=1, uniform="cfg_col")

        # --- Fila 0: Motor (izq) | Nombre identificador (der) ---
        col_engine = ctk.CTkFrame(grid_cfg, fg_color="transparent")
        col_engine.grid(row=0, column=0, sticky="ew", padx=(0, 6), pady=(0, 6))
        ctk.CTkLabel(
            col_engine,
            text="Motor de Generación de Voz:",
            font=ctk.CTkFont(weight="bold", size=12),
        ).pack(anchor="w", pady=(0, 2))
        self.menu_engine = ctk.CTkOptionMenu(
            col_engine,
            values=list(ENGINE_MODELS.keys()),
            variable=self.engine_choice_var,
            fg_color="#312e81",
            button_color="#4338ca",
            button_hover_color="#3730a3",
        )
        self.menu_engine.pack(fill="x")

        col_voice = ctk.CTkFrame(grid_cfg, fg_color="transparent")
        col_voice.grid(row=0, column=1, sticky="ew", padx=(6, 0), pady=(0, 6))
        ctk.CTkLabel(
            col_voice,
            text="Nombre identificador (minúsculas, ej: chiquito):",
            font=ctk.CTkFont(weight="bold", size=12),
        ).pack(anchor="w", pady=(0, 2))
        self.entry_voice_name = ctk.CTkEntry(
            col_voice,
            textvariable=self.voice_name_var,
            placeholder_text="chiquito",
        )
        self.entry_voice_name.pack(fill="x")

        # --- Fila 1: Audio de referencia (izq) | Carpeta de salida (der) ---
        col_ref = ctk.CTkFrame(grid_cfg, fg_color="transparent")
        col_ref.grid(row=1, column=0, sticky="ew", padx=(0, 6), pady=(0, 6))
        ctk.CTkLabel(
            col_ref,
            text="Audio WAV de Referencia (10-20s):",
            font=ctk.CTkFont(weight="bold", size=12),
        ).pack(anchor="w", pady=(0, 2))
        ref_box = ctk.CTkFrame(col_ref, fg_color="transparent")
        ref_box.pack(fill="x")
        self.entry_ref_audio = ctk.CTkEntry(
            ref_box,
            textvariable=self.ref_audio_var,
            placeholder_text="D:\\Ruta\\a\\tu_audio_referencia.wav",
        )
        self.entry_ref_audio.pack(side="left", fill="x", expand=True, padx=(0, 4))
        ctk.CTkButton(
            ref_box,
            text="Examinar...",
            width=82,
            command=self._on_browse_ref_audio,
        ).pack(side="right")

        col_out = ctk.CTkFrame(grid_cfg, fg_color="transparent")
        col_out.grid(row=1, column=1, sticky="ew", padx=(6, 0), pady=(0, 6))
        ctk.CTkLabel(
            col_out,
            text="Carpeta de Salida (300 Audios + metadata):",
            font=ctk.CTkFont(weight="bold", size=12),
        ).pack(anchor="w", pady=(0, 2))
        out_box = ctk.CTkFrame(col_out, fg_color="transparent")
        out_box.pack(fill="x")
        self.entry_output_dir = ctk.CTkEntry(
            out_box,
            textvariable=self.output_dir_var,
            placeholder_text="D:\\Proyectos\\Voz chiquito",
        )
        self.entry_output_dir.pack(side="left", fill="x", expand=True, padx=(0, 4))
        ctk.CTkButton(
            out_box,
            text="Examinar...",
            width=82,
            command=self._on_browse_output_dir,
        ).pack(side="right")

        # --- Fila 2 (ancho completo): Texto de referencia + Sobreescribir ---
        row_ref_text = ctk.CTkFrame(grid_cfg, fg_color="transparent")
        row_ref_text.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(0, 6))
        ctk.CTkLabel(
            row_ref_text,
            text="Texto dicho en el Audio de Referencia (Opcional pero recomendado):",
            font=ctk.CTkFont(weight="bold", size=12),
        ).pack(anchor="w", pady=(0, 2))
        self.entry_ref_text = ctk.CTkEntry(
            row_ref_text,
            textvariable=self.ref_text_var,
            placeholder_text="Escribe exactamente lo que dice el audio de referencia...",
        )
        self.entry_ref_text.pack(fill="x")

        chk_box = ctk.CTkFrame(grid_cfg, fg_color="transparent")
        chk_box.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(2, 6))
        self.chk_overwrite = ctk.CTkCheckBox(
            chk_box,
            text="Sobreescribir audios existentes (Desmarcado permite reanudar si se interrumpió)",
            variable=self.overwrite_var,
            font=ctk.CTkFont(size=11),
        )
        self.chk_overwrite.pack(anchor="w")

        # --- Fila 4 (ancho completo): Botones de Acción en fila horizontal ---
        actions_box = ctk.CTkFrame(left_frame, fg_color="transparent")
        actions_box.pack(fill="x", padx=14, pady=(4, 10))
        actions_box.grid_columnconfigure(0, weight=2)
        actions_box.grid_columnconfigure(1, weight=1)
        actions_box.grid_columnconfigure(2, weight=2)

        self.btn_generate = ctk.CTkButton(
            actions_box,
            text="🚀 Iniciar Generación",
            font=ctk.CTkFont(weight="bold", size=13),
            fg_color="#16a34a",
            hover_color="#15803d",
            height=38,
            command=self._on_start_generation,
        )
        self.btn_generate.grid(row=0, column=0, sticky="ew", padx=(0, 6))

        self.btn_cancel = ctk.CTkButton(
            actions_box,
            text="🛑 Cancelar",
            font=ctk.CTkFont(weight="bold", size=13),
            fg_color="#dc2626",
            hover_color="#b91c1c",
            height=38,
            state="disabled",
            command=self._on_cancel_generation,
        )
        self.btn_cancel.grid(row=0, column=1, sticky="ew", padx=3)

        self.btn_load_to_piper = ctk.CTkButton(
            actions_box,
            text="➡️ Cargar en Piper Studio",
            font=ctk.CTkFont(weight="bold", size=13),
            fg_color="#0284c7",
            hover_color="#0369a1",
            height=38,
            state="disabled",
            command=self._on_load_to_piper_clicked,
        )
        self.btn_load_to_piper.grid(row=0, column=2, sticky="ew", padx=(6, 0))

    def _build_right_sentences_panel(self, parent):
        right_frame = ctk.CTkFrame(parent, corner_radius=10, fg_color="#1e1e2d")
        right_frame.grid(row=0, column=1, sticky="nsew", padx=(6, 0), pady=0)

        # Header del panel derecho
        header_bar = ctk.CTkFrame(right_frame, fg_color="transparent")
        header_bar.pack(fill="x", padx=14, pady=(12, 4))

        ctk.CTkLabel(
            header_bar,
            text="2. Cajón de Frases (300 frases recomendadas)",
            font=ctk.CTkFont(size=15, weight="bold"),
            text_color="#a78bfa",
        ).pack(side="left")

        self.badge_count = ctk.CTkLabel(
            header_bar,
            text="0 frases detectadas",
            font=ctk.CTkFont(size=12, weight="bold"),
            fg_color="#334155",
            corner_radius=6,
            text_color="#cbd5e1",
            padx=10,
            pady=4,
        )
        self.badge_count.pack(side="right")

        # Barra de herramientas para el texto
        toolbar = ctk.CTkFrame(right_frame, fg_color="transparent")
        toolbar.pack(fill="x", padx=14, pady=(0, 6))

        ctk.CTkButton(
            toolbar,
            text="📂 Cargar archivo .txt",
            width=150,
            height=30,
            fg_color="#475569",
            hover_color="#334155",
            command=self._on_load_txt_file,
        ).pack(side="left", padx=(0, 6))

        ctk.CTkButton(
            toolbar,
            text="📋 Pegar del Portapapeles",
            width=170,
            height=30,
            fg_color="#6366f1",
            hover_color="#4f46e5",
            command=self._on_paste_clipboard,
        ).pack(side="left", padx=6)

        ctk.CTkButton(
            toolbar,
            text="🗑️ Limpiar",
            width=90,
            height=30,
            fg_color="#991b1b",
            hover_color="#7f1d1d",
            command=self._on_clear_text,
        ).pack(side="right")

        # Cajón multilínea de texto (altura compacta para dar más espacio al visor de comandos)
        self.txt_sentences = ctk.CTkTextbox(
            right_frame,
            height=195,
            font=ctk.CTkFont(family="Segoe UI", size=12),
            wrap="word",
        )
        self.txt_sentences.pack(fill="both", expand=True, padx=14, pady=(0, 10))

        # Enlazar eventos para conteo en tiempo real
        self.txt_sentences.bind("<KeyRelease>", lambda e: self._update_sentence_count())

    def _build_bottom_progress_panel(self):
        bottom_frame = ctk.CTkFrame(self, corner_radius=10, fg_color="#181825")
        bottom_frame.pack(fill="both", expand=True, padx=14, pady=(6, 12))

        # 1. Barra de progreso visual
        self.progress_bar = ctk.CTkProgressBar(bottom_frame, height=14, corner_radius=6)
        self.progress_bar.pack(fill="x", padx=14, pady=(10, 4))
        self.progress_bar.set(0.0)

        # 2. Métricas y estadísticas
        stats_frame = ctk.CTkFrame(bottom_frame, fg_color="transparent")
        stats_frame.pack(fill="x", padx=14, pady=(0, 6))

        self.lbl_progress_num = ctk.CTkLabel(
            stats_frame,
            text="Progreso: 0 / 300 (0%)",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="#e2e8f0",
        )
        self.lbl_progress_num.pack(side="left", padx=(0, 20))

        self.lbl_current_file = ctk.CTkLabel(
            stats_frame,
            text="Archivo actual: Ninguno",
            font=ctk.CTkFont(size=12),
            text_color="#94a3b8",
        )
        self.lbl_current_file.pack(side="left", padx=20)

        self.lbl_speed = ctk.CTkLabel(
            stats_frame,
            text="Velocidad: -",
            font=ctk.CTkFont(size=12),
            text_color="#94a3b8",
        )
        self.lbl_speed.pack(side="left", padx=20)

        self.lbl_eta = ctk.CTkLabel(
            stats_frame,
            text="Tiempo transcurrido: 00:00 • ETA: -",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="#38bdf8",
        )
        self.lbl_eta.pack(side="right")

        # 3. Log de consola en vivo (expandido para máxima visibilidad)
        self.log_box = ctk.CTkTextbox(
            bottom_frame,
            height=220,
            font=ctk.CTkFont(family="Consolas", size=11),
            wrap="word",
            fg_color="#0f0f17",
            text_color="#a5f3fc",
        )
        self.log_box.pack(fill="both", expand=True, padx=14, pady=(0, 10))
        self._make_readonly(self.log_box)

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

    # ==========================================
    # Lógica de Interfaz y Utilidades
    # ==========================================
    def _get_clean_sentences(self) -> list:
        raw_text = self.txt_sentences.get("1.0", "end")
        lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
        return lines

    def _update_sentence_count(self):
        sentences = self._get_clean_sentences()
        count = len(sentences)

        if count >= 300:
            badge_text = f"✓ {count} / 300 frases listas"
            badge_color = "#065f46"  # Verde oscuro
            text_color = "#6ee7b7"
        elif count > 0:
            badge_text = f"{count} / 300 frases"
            badge_color = "#854d0e"  # Amarillo oscuro
            text_color = "#fde047"
        else:
            badge_text = "0 frases detectadas"
            badge_color = "#334155"  # Gris
            text_color = "#cbd5e1"

        self.badge_count.configure(
            text=badge_text,
            fg_color=badge_color,
            text_color=text_color,
        )

    def _bring_to_front(self):
        """Asegura que la ventana permanezca al frente con foco activo."""
        try:
            self.lift()
            self.focus_force()
            self.after(50, lambda: (self.lift(), self.focus_force()))
        except Exception:
            pass

    def _on_browse_ref_audio(self):
        f = filedialog.askopenfilename(
            parent=self,
            title="Seleccionar Audio WAV de Referencia",
            filetypes=[("Archivos WAV", "*.wav"), ("Todos los archivos", "*.*")],
        )
        if f:
            self.ref_audio_var.set(os.path.normpath(f))
        self._bring_to_front()

    def _on_browse_output_dir(self):
        d = filedialog.askdirectory(parent=self, title="Seleccionar Carpeta de Salida")
        if d:
            self.output_dir_var.set(os.path.normpath(d))
        self._bring_to_front()

    def _on_load_txt_file(self):
        f = filedialog.askopenfilename(
            parent=self,
            title="Cargar archivo TXT con las frases",
            filetypes=[("Archivos de Texto", "*.txt"), ("Todos los archivos", "*.*")],
        )
        if not f:
            self._bring_to_front()
            return

        try:
            with open(f, "r", encoding="utf-8") as file:
                content = file.read()
        except UnicodeDecodeError:
            try:
                with open(f, "r", encoding="latin-1") as file:
                    content = file.read()
            except Exception as e:
                messagebox.showerror("Error", f"No se pudo leer el archivo: {e}", parent=self)
                self._bring_to_front()
                return

        self.txt_sentences.delete("1.0", "end")
        self.txt_sentences.insert("1.0", content)
        self._update_sentence_count()
        self._append_log(f"[INFO] Archivo de frases cargado: {f}")
        self._bring_to_front()

    def _on_paste_clipboard(self):
        try:
            clip = self.clipboard_get()
            if clip:
                self.txt_sentences.insert("insert", clip)
                self._update_sentence_count()
                self._append_log("[INFO] Texto pegado desde el portapapeles.")
        except Exception as e:
            messagebox.showwarning("Portapapeles", f"No se pudo obtener texto del portapapeles: {e}", parent=self)
        self._bring_to_front()

    def _on_clear_text(self):
        if messagebox.askyesno("Limpiar", "¿Deseas borrar todo el texto del cajón de frases?", parent=self):
            self.txt_sentences.delete("1.0", "end")
            self._update_sentence_count()
        self._bring_to_front()

    def _append_log(self, text: str):
        self.after(0, self._append_log_main_thread, text)

    def _append_log_main_thread(self, text: str):
        self.log_box.insert("end", text + "\n")
        self.log_box.see("end")

    # ==========================================
    # Ejecución por Lotes de Fish Speech
    # ==========================================
    def _on_start_generation(self):
        ref_audio = self.ref_audio_var.get().strip()
        ref_text = self.ref_text_var.get().strip()
        voice_name = self.voice_name_var.get().strip().lower()
        output_dir = self.output_dir_var.get().strip()
        sentences = self._get_clean_sentences()

        # Validaciones previas
        if not ref_audio or not os.path.isfile(ref_audio):
            messagebox.showerror(
                "Audio de Referencia Requerido",
                "Por favor selecciona un archivo de audio WAV de referencia válido.",
                parent=self,
            )
            self._bring_to_front()
            return

        if not voice_name:
            messagebox.showerror(
                "Nombre Requerido",
                "Por favor especifica un nombre identificador para la voz (ej: chiquito).",
                parent=self,
            )
            self._bring_to_front()
            return

        if not sentences:
            messagebox.showerror(
                "Frases Requeridas",
                "El cajón de frases está vacío. Pega tus 300 frases o carga un archivo .txt.",
                parent=self,
            )
            self._bring_to_front()
            return

        if len(sentences) < 300:
            if not messagebox.askyesno(
                "Cantidad de Frases",
                f"Has ingresado {len(sentences)} frases (se recomiendan exactamente 300 para Piper TTS).\n\n"
                "¿Deseas continuar generando solo con estas frases?",
                parent=self,
            ):
                self._bring_to_front()
                return

        self.total_target = len(sentences)
        self.start_time = time.time()

        # Actualizar UI a estado ejecutando
        self.btn_generate.configure(state="disabled")
        self.btn_cancel.configure(state="normal")
        self.btn_load_to_piper.configure(state="disabled")
        self.status_badge.configure(
            text="[ ⚙️ GENERANDO AUDIOS EN GPU ]",
            fg_color="#0369a1",
            text_color="#e0f2fe",
        )
        engine_label = self.engine_choice_var.get()
        engine, model_id = ENGINE_MODELS.get(
            engine_label, ("qwen", "Qwen/Qwen3-TTS-12Hz-1.7B-Base")
        )

        self.progress_bar.set(0.0)
        self.log_box.delete("1.0", "end")
        self._append_log(f"=== INICIANDO GENERACIÓN DE {len(sentences)} AUDIOS ({engine_label}) ===")
        self._append_log(f"Voz: {voice_name}")
        self._append_log(f"Referencia: {ref_audio}")
        self._append_log(f"Destino: {output_dir}")

        started = self.runner.start(
            ref_audio=ref_audio,
            ref_text=ref_text,
            sentences=sentences,
            output_dir=output_dir,
            voice_name=voice_name,
            overwrite=self.overwrite_var.get(),
            temperature=self.temperature_var.get(),
            top_p=self.top_p_var.get(),
            repetition_penalty=self.rep_penalty_var.get(),
            engine=engine,
            model_id=model_id,
            language=self.qwen_language,
            on_progress=self._on_batch_progress,
            on_log=self._append_log,
            on_finish=self._on_batch_finished,
        )

        if not started:
            self._reset_buttons()
            self.status_badge.configure(
                text="[ ✕ ERROR AL INICIAR ]",
                fg_color="#991b1b",
                text_color="#fecaca",
            )
        self._bring_to_front()

    def _on_batch_progress(self, current: int, total: int, filename: str, speed_str: str, elapsed_sec: float):
        self.after(0, self._update_progress_ui, current, total, filename, speed_str, elapsed_sec)

    def _update_progress_ui(self, current: int, total: int, filename: str, speed_str: str, elapsed_sec: float):
        frac = current / total if total > 0 else 0.0
        self.progress_bar.set(frac)

        pct = int(frac * 100)
        self.lbl_progress_num.configure(text=f"Progreso: {current} / {total} ({pct}%)")
        self.lbl_current_file.configure(text=f"Archivo: {filename}")
        self.lbl_speed.configure(text=f"Velocidad: {speed_str}")

        # Formatear tiempo transcurrido
        elap_min = int(elapsed_sec // 60)
        elap_sec = int(elapsed_sec % 60)
        elap_str = f"{elap_min:02d}:{elap_sec:02d}"

        # Calcular tiempo restante estimado (ETA)
        if current > 0 and current < total:
            time_per_item = elapsed_sec / current
            rem_sec = time_per_item * (total - current)
            rem_min = int(rem_sec // 60)
            rem_s = int(rem_sec % 60)
            eta_str = f"ETA: ~{rem_min:02d}:{rem_s:02d}"
        elif current >= total:
            eta_str = "¡Completado!"
        else:
            eta_str = "ETA: Calculando..."

        self.lbl_eta.configure(text=f"Transcurrido: {elap_str} • {eta_str}")
        self.status_badge.configure(text=f"[ ⚙️ GENERANDO {current}/{total} ({pct}%) ]")

    def _on_batch_finished(self, success: bool, message: str, output_dir: str):
        self.after(0, self._finish_ui_main_thread, success, message, output_dir)

    def _finish_ui_main_thread(self, success: bool, message: str, output_dir: str):
        self._reset_buttons()

        if success and output_dir:
            self.current_completed_dir = output_dir
            self.progress_bar.set(1.0)
            self.status_badge.configure(
                text="[ ✓ DATASET GENERADO CON ÉXITO ]",
                fg_color="#15803d",
                text_color="#dcfce7",
            )
            self.btn_load_to_piper.configure(state="normal")

            self._append_log("=" * 60)
            self._append_log(f"✓ GENERACIÓN EXITOSA: {message}")
            self._append_log(f"Archivos y metadata.csv listos en: {output_dir}")
            self._append_log("=" * 60)

            play_victory_fanfare()

            # Notificar al usuario y preguntar si desea cargar directamente en Piper Studio
            resp = messagebox.askyesno(
                "¡Generación Completada!",
                f"Se han generado correctamente los audios y el archivo metadata.csv en:\n{output_dir}\n\n"
                "¿Deseas cargar este dataset automáticamente en Piper Studio para verificarlo y limpiarlo?",
                parent=self,
            )
            if resp:
                self._load_dataset_into_piper()
            else:
                self._bring_to_front()
        else:
            self.status_badge.configure(
                text="[ ✕ GENERACIÓN DETENIDA/ERROR ]",
                fg_color="#991b1b",
                text_color="#fecaca",
            )
            self._append_log(f"[INFO] Proceso finalizado: {message}")
            if not self.runner._cancel_requested:
                messagebox.showerror("Error en Generación", f"No se pudo completar el lote:\n{message}", parent=self)
            self._bring_to_front()

    def _on_cancel_generation(self):
        if messagebox.askyesno("Cancelar", "¿Estás seguro de que deseas detener la generación en curso?", parent=self):
            self._append_log("[INFO] Cancelando generación...")
            self.runner.cancel()
            self._reset_buttons()
        self._bring_to_front()

    def _reset_buttons(self):
        self.btn_generate.configure(state="normal")
        self.btn_cancel.configure(state="disabled")

    def _on_load_to_piper_clicked(self):
        self._load_dataset_into_piper()

    def _load_dataset_into_piper(self):
        out_dir = self.current_completed_dir or self.output_dir_var.get().strip()
        vname = self.voice_name_var.get().strip().lower()

        if self.on_dataset_ready and callable(self.on_dataset_ready):
            self.on_dataset_ready(out_dir, vname)

        # Minimizar esta ventana para ver la ventana principal de Piper Studio
        self.state("iconic")

    def _on_close(self):
        if self.runner.is_running:
            if not messagebox.askyesno(
                "Generador en Ejecución",
                "Hay una generación de audios en curso. Si cierras la ventana, el proceso se detendrá.\n¿Deseas salir?",
                parent=self,
            ):
                self._bring_to_front()
                return
            self.runner.cancel()

        self.destroy()
