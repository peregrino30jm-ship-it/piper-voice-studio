"""
Piper Voice Studio - Eskandalo System
Aplicación de escritorio para la preparación de datasets, verificación de entorno,
entrenamiento neuronal (Fine-Tuning) y síntesis/exportación con Piper TTS.
"""

import os
import sys
import re
import json
import threading
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox
import customtkinter as ctk

from core.audio_cleaner import AudioCleaner, find_ffmpeg_executable
from core.dataset_validator import validate_dataset, TARGET_AUDIO_COUNT
from core.env_checker import EnvironmentChecker
from core.env_installer import EnvironmentInstaller
from core.hardware_scanner import HardwareScanner, HardwareProfile
from core.exporter import (
    PiperExporter,
    DEFAULT_LENGTH_SCALE,
    DEFAULT_NOISE_W,
    DEFAULT_SENTENCE_SILENCE
)
from core.fish_runner import FishSpeechRunner, FISH_URL, FISH_DIR
from core.fish_dialog import FishSpeechStudioWindow
from core.fish_batch_window import FishBatchStudioWindow
from core.gpu_monitor import GpuMonitor
from core.trainer import PiperTrainer
from core.train_animation import TrainingAnimationWidget
from core.wsl_bridge import WSLCommandRunner, PIPER_TRAIN_DIR_WSL, wsl_to_win_path
from core.i18n import (
    t,
    LANGUAGES,
    CODE_BY_LABEL,
    get_language,
    set_language,
    get_language_label,
)
from core.voice_languages import (
    VOICE_LANG_BY_LABEL,
    get_voice_lang,
    get_voice_lang_labels,
)

SESSION_CONFIG_FILE = Path(__file__).resolve().parent / "session_config.json"


def make_textbox_readonly(textbox):
    """Bloquea la escritura y edición manual en una terminal/caja de texto pero permite copiar y navegar."""
    target = getattr(textbox, "_textbox", textbox)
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


# Configuración estética global
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")


class PiperStudioApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("Piper Voice Studio • Eskandalo System")
        self.geometry("1100x820")
        self.minsize(980, 720)

        # Iniciar maximizado en pantalla completa directamente
        self.after(10, lambda: self.state("zoomed"))

        # Módulos del Core
        self.wsl_runner = WSLCommandRunner()
        self.audio_cleaner = AudioCleaner()
        self.env_checker = EnvironmentChecker(self.wsl_runner)
        self.env_installer = EnvironmentInstaller(self.wsl_runner)
        self.trainer = PiperTrainer(self.wsl_runner)
        self.exporter = PiperExporter(self.wsl_runner)
        self.fish_runner = FishSpeechRunner()
        self.fish_window = None
        self.gpu_monitor = GpuMonitor()
        self.hardware_profile: Optional[HardwareProfile] = None
        self.has_prompted_auto_setup = False

        # Protocolo de cierre seguro
        self.protocol("WM_DELETE_WINDOW", self._on_app_close)

        # Variables de estado y persistencia de sesión
        self.active_onnx_path = tk.StringVar(value="")
        self.test_text_var = tk.StringVar(
            value="¡Hola chavales! Esta es una prueba de locución para comprobar la naturalidad de la nueva voz entrenada."
        )

        # Sliders de síntesis
        self.length_scale_var = tk.DoubleVar(value=DEFAULT_LENGTH_SCALE)
        self.noise_w_var = tk.DoubleVar(value=DEFAULT_NOISE_W)
        self.sentence_silence_var = tk.DoubleVar(value=DEFAULT_SENTENCE_SILENCE)

        # Cargar última sesión guardada (voz activa, rutas, épocas, batch size)
        self._load_session_config()

        # Construir Interfaz
        self._build_header()
        self._build_tabs()
        self._build_footer()

        # Sincronizar estado inicial de checkpoints para la voz seleccionada
        self._on_voice_selected()

        # Iniciar monitorización continua de GPU CUDA
        self._update_gpu_stats()

    # ==========================================
    # Persistencia de Sesión y Detección de Voces
    # ==========================================
    def _scan_available_voices(self) -> list:
        """Escanea los datasets procesados y modelos existentes en piper-entrenamiento."""
        voices = set()
        base_dir = Path(wsl_to_win_path(PIPER_TRAIN_DIR_WSL))
        if base_dir.exists():
            try:
                for entry in base_dir.iterdir():
                    if entry.is_dir() and entry.name.startswith("dataset_") and entry.name.endswith("_procesado"):
                        vname = entry.name[len("dataset_"):-len("_procesado")].strip()
                        if vname:
                            voices.add(vname)
            except Exception:
                pass

        if not voices:
            voices.update(["nueva-chiquito", "chiquito", "nueva"])

        vlist = sorted(list(voices))
        # Priorizar nueva-chiquito al inicio si existe
        if "nueva-chiquito" in vlist:
            vlist.remove("nueva-chiquito")
            vlist.insert(0, "nueva-chiquito")
        return vlist

    def _load_session_config(self):
        """Carga la última sesión guardada (voz activa, rutas, etc.)."""
        available = self._scan_available_voices()
        default_voice = available[0] if available else "nueva-chiquito"

        self.current_dataset_path = tk.StringVar(value="")
        self.current_clean_path = tk.StringVar(value="")
        self.current_voice_name = tk.StringVar(value=default_voice)
        self.max_epochs_var = tk.StringVar(value="16000")
        self.batch_size_var = tk.StringVar(value="8")
        self.voice_lang_var = tk.StringVar(value="es")

        if SESSION_CONFIG_FILE.exists():
            try:
                with open(SESSION_CONFIG_FILE, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    saved_voice = data.get("last_voice_name", "").strip()
                    if saved_voice:
                        self.current_voice_name.set(saved_voice)
                    if data.get("dataset_path"):
                        self.current_dataset_path.set(data["dataset_path"])
                    if data.get("clean_path"):
                        self.current_clean_path.set(data["clean_path"])
                    if data.get("max_epochs"):
                        self.max_epochs_var.set(str(data["max_epochs"]))
                    if data.get("batch_size"):
                        self.batch_size_var.set(str(data["batch_size"]))
                    saved_lang = data.get("language", "es")
                    set_language(saved_lang)
                    if data.get("voice_lang"):
                        self.voice_lang_var.set(data["voice_lang"])
            except Exception:
                pass

    def _save_session_config(self):
        """Guarda la configuración de la sesión actual."""
        try:
            data = {
                "last_voice_name": self.current_voice_name.get().strip(),
                "dataset_path": self.current_dataset_path.get().strip(),
                "clean_path": self.current_clean_path.get().strip(),
                "max_epochs": self.max_epochs_var.get().strip(),
                "batch_size": self.batch_size_var.get().strip(),
                "language": get_language(),
                "voice_lang": self.voice_lang_var.get().strip() or "es",
            }
            with open(SESSION_CONFIG_FILE, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
        except Exception:
            pass

    def _on_voice_selected(self, choice=None):
        """Reacciona a la selección o cambio de voz activa."""
        if choice and choice.strip():
            self.current_voice_name.set(choice.strip())
        voice = self.current_voice_name.get().strip()
        self._update_checkpoint_info_for_voice(voice)
        self._save_session_config()
        if hasattr(self, "combo_voice") and self.combo_voice.get() != voice:
            self.combo_voice.set(voice)
        if hasattr(self, "combo_voice_tab1") and self.combo_voice_tab1.get() != voice:
            self.combo_voice_tab1.set(voice)
        # Actualizar lista de checkpoints en pestaña 4 si está disponible
        if hasattr(self, "_on_search_checkpoints"):
            try:
                self._on_search_checkpoints()
            except Exception:
                pass

    def _refresh_voice_list(self):
        """Refresca la lista de modelos detectados en disco."""
        voices = self._scan_available_voices()
        curr = self.current_voice_name.get().strip()
        if hasattr(self, "combo_voice"):
            self.combo_voice.configure(values=voices)
            if curr in voices:
                self.combo_voice.set(curr)
        if hasattr(self, "combo_voice_tab1"):
            self.combo_voice_tab1.configure(values=voices)
            if curr in voices:
                self.combo_voice_tab1.set(curr)
        self._on_voice_selected()
        self.set_status(f"Lista de voces actualizada. {len(voices)} modelo(s) detectado(s).")

    def _update_checkpoint_info_for_voice(self, voice: str):
        """Comprueba y muestra en pantalla los checkpoints disponibles para la voz."""
        if not voice or not hasattr(self, "lbl_train_info"):
            return
        ckpts = self.trainer.find_all_checkpoints(voice)
        max_ep = self.max_epochs_var.get().strip()
        if ckpts:
            latest = ckpts[-1]
            self.lbl_train_info.configure(
                text=t("ckpt_ready_resume", epoch=latest.epoch, max_ep=max_ep),
                text_color="#10b981"
            )
        else:
            self.lbl_train_info.configure(
                text=t("ckpt_none"),
                text_color="#94a3b8"
            )

    # ==========================================
    # Construcción de la Interfaz
    # ==========================================
    def _build_header(self):
        self.header_frame = ctk.CTkFrame(self, corner_radius=10, fg_color="#1a1c23")
        self.header_frame.pack(fill="x", padx=15, pady=(12, 6))

        title_label = ctk.CTkLabel(
            self.header_frame,
            text="PIPER VOICE STUDIO",
            font=ctk.CTkFont(family="Segoe UI", size=22, weight="bold"),
            text_color="#38bdf8"
        )
        title_label.pack(side="left", padx=15, pady=8)

        subtitle_label = ctk.CTkLabel(
            self.header_frame,
            text=t("app_subtitle"),
            font=ctk.CTkFont(family="Segoe UI", size=13),
            text_color="#94a3b8"
        )
        subtitle_label.pack(side="left", padx=5, pady=8)

        # Badge GPU / Estado
        self.gpu_badge = ctk.CTkLabel(
            self.header_frame,
            text=t("gpu_ready"),
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
            fg_color="#0f766e",
            corner_radius=6,
            text_color="#ccfbf1",
            padx=10,
            pady=4
        )
        self.gpu_badge.pack(side="right", padx=(6, 15), pady=8)

        # Selector de Idioma
        self.lang_var = tk.StringVar(value=get_language_label())
        self.lang_menu = ctk.CTkOptionMenu(
            self.header_frame,
            variable=self.lang_var,
            values=list(LANGUAGES.values()),
            width=135,
            height=28,
            fg_color="#1e293b",
            button_color="#334155",
            button_hover_color="#475569",
            command=self._on_language_selected
        )
        self.lang_menu.pack(side="right", padx=(6, 4), pady=8)

        ctk.CTkLabel(
            self.header_frame,
            text=t("lang_label"),
            font=ctk.CTkFont(family="Segoe UI", size=12),
            text_color="#94a3b8"
        ).pack(side="right", padx=(8, 2), pady=8)

    def _on_language_selected(self, choice: str):
        code = CODE_BY_LABEL.get(choice, "es")
        if code == get_language():
            return
        set_language(code)
        self._save_session_config()
        # Si la ventana de Qwen3-TTS Studio está abierta e inactiva, cerrarla para que al reabrirse cargue el nuevo idioma
        fw = getattr(self, "fish_window", None)
        if fw is not None:
            try:
                if fw.winfo_exists() and not fw.runner.is_running:
                    fw.destroy()
                    self.fish_window = None
            except Exception:
                pass
        # Guardar pestaña activa y reconstruir UI con el nuevo idioma
        tab_names = [self._tab_names[i] for i in range(4)] if hasattr(self, "_tab_names") else []
        current_name = self.tabview.get() if hasattr(self, "tabview") else ""
        active_idx = tab_names.index(current_name) if current_name in tab_names else 0

        for attr in ("header_frame", "tabview", "footer_frame"):
            w = getattr(self, attr, None)
            if w is not None:
                w.destroy()

        self._build_header()
        self._build_tabs()
        self._build_footer()
        self._on_voice_selected()
        if hasattr(self, "_tab_names") and 0 <= active_idx < len(self._tab_names):
            self.tabview.set(self._tab_names[active_idx])

    def _build_tabs(self):
        self.tabview = ctk.CTkTabview(self, corner_radius=10)
        self.tabview.pack(fill="both", expand=True, padx=15, pady=6)

        self._tab_names = [t("tab_env"), t("tab_dataset"), t("tab_train"), t("tab_export")]
        self.tab_env = self.tabview.add(self._tab_names[0])
        self.tab_dataset = self.tabview.add(self._tab_names[1])
        self.tab_train = self.tabview.add(self._tab_names[2])
        self.tab_export = self.tabview.add(self._tab_names[3])

        self._setup_env_tab()
        self._setup_dataset_tab()
        self._setup_train_tab()
        self._setup_export_tab()

    def _build_footer(self):
        self.footer_frame = ctk.CTkFrame(self, height=28, fg_color="transparent")
        self.footer_frame.pack(fill="x", padx=15, pady=(0, 6))

        self.status_label = ctk.CTkLabel(
            self.footer_frame,
            text=t("status_ready"),
            font=ctk.CTkFont(size=12),
            text_color="#64748b"
        )
        self.status_label.pack(side="left")

    def set_status(self, text: str):
        self.status_label.configure(text=text)

    # ==========================================
    # PESTAÑA 1: DATASET Y LIMPIEZA
    # ==========================================
    def _setup_dataset_tab(self):
        parent = self.tab_dataset

        # 1. Banner superior: Crear audios con Fish Speech si no se tienen
        fish_banner = ctk.CTkFrame(parent, fg_color="#1e1b4b", corner_radius=8, border_width=1, border_color="#4338ca")
        fish_banner.pack(fill="x", padx=10, pady=(8, 4))

        fish_text_box = ctk.CTkFrame(fish_banner, fg_color="transparent")
        fish_text_box.pack(side="left", padx=12, pady=8)

        ctk.CTkLabel(
            fish_text_box,
            text=t("qwen_card_title"),
            font=ctk.CTkFont(weight="bold", size=13),
            text_color="#c7d2fe"
        ).pack(anchor="w")

        ctk.CTkLabel(
            fish_text_box,
            text=t("qwen_card_desc"),
            font=ctk.CTkFont(size=11),
            text_color="#94a3b8"
        ).pack(anchor="w")

        btn_open_fish = ctk.CTkButton(
            fish_banner,
            text=t("btn_open_generator"),
            font=ctk.CTkFont(weight="bold", size=13),
            fg_color="#6366f1",
            hover_color="#4f46e5",
            height=36,
            command=self._on_open_fish_studio
        )
        btn_open_fish.pack(side="right", padx=12, pady=8)

        # 2. Selector de carpeta del Dataset (Vista original exacta)
        folder_frame = ctk.CTkFrame(parent)
        folder_frame.pack(fill="x", padx=10, pady=6)

        ctk.CTkLabel(
            folder_frame,
            text=t("dataset_folder_lbl"),
            font=ctk.CTkFont(weight="bold")
        ).grid(row=0, column=0, columnspan=3, sticky="w", padx=10, pady=(8, 4))

        self.entry_dataset = ctk.CTkEntry(
            folder_frame,
            textvariable=self.current_dataset_path,
            placeholder_text="D:\\Proyectos\\Voz chiquito",
            width=550
        )
        self.entry_dataset.grid(row=1, column=0, padx=(10, 6), pady=6, sticky="ew")

        btn_browse = ctk.CTkButton(
            folder_frame,
            text=t("btn_browse"),
            width=110,
            command=self._on_browse_dataset
        )
        btn_browse.grid(row=1, column=1, padx=6, pady=6)

        btn_validate = ctk.CTkButton(
            folder_frame,
            text=t("btn_verify_dataset"),
            fg_color="#0284c7",
            hover_color="#0369a1",
            width=140,
            command=self._on_validate_dataset
        )
        btn_validate.grid(row=1, column=2, padx=(6, 10), pady=6)

        folder_frame.grid_columnconfigure(0, weight=1)

        # 3. Nombre de la voz con selector de modelos existentes
        voice_frame = ctk.CTkFrame(parent)
        voice_frame.pack(fill="x", padx=10, pady=4)

        ctk.CTkLabel(
            voice_frame,
            text=t("voice_id_lbl"),
            font=ctk.CTkFont(size=12, weight="bold")
        ).pack(side="left", padx=10, pady=6)

        self.combo_voice_tab1 = ctk.CTkComboBox(
            voice_frame,
            variable=self.current_voice_name,
            values=self._scan_available_voices(),
            width=220,
            command=self._on_voice_selected
        )
        self.combo_voice_tab1.pack(side="left", padx=10, pady=6)

        btn_refresh_v1 = ctk.CTkButton(
            voice_frame,
            text=t("btn_refresh_models"),
            width=140,
            fg_color="#334155",
            hover_color="#475569",
            command=self._refresh_voice_list
        )
        btn_refresh_v1.pack(side="left", padx=6, pady=6)

        # 4. Cuadro de diagnóstico del dataset (Vista amplia completa)
        diag_frame = ctk.CTkFrame(parent)
        diag_frame.pack(fill="both", expand=True, padx=10, pady=6)

        ctk.CTkLabel(
            diag_frame,
            text=t("validation_report_lbl"),
            font=ctk.CTkFont(weight="bold")
        ).pack(anchor="w", padx=10, pady=(6, 2))

        self.txt_dataset_diag = ctk.CTkTextbox(diag_frame, font=ctk.CTkFont(family="Consolas", size=12))
        self.txt_dataset_diag.pack(fill="both", expand=True, padx=10, pady=(2, 6))
        make_textbox_readonly(self.txt_dataset_diag)

        # 5. Sección de Limpieza con FFmpeg (Normalización 22.050 Hz Mono)
        clean_frame = ctk.CTkFrame(parent)
        clean_frame.pack(fill="x", padx=10, pady=8)

        clean_header = ctk.CTkFrame(clean_frame, fg_color="transparent")
        clean_header.pack(fill="x", padx=10, pady=4)

        ctk.CTkLabel(
            clean_header,
            text=t("cleaning_title"),
            font=ctk.CTkFont(weight="bold")
        ).pack(side="left")

        self.btn_clean_audios = ctk.CTkButton(
            clean_header,
            text=t("btn_start_clean"),
            fg_color="#16a34a",
            hover_color="#15803d",
            command=self._on_start_clean_audios
        )
        self.btn_clean_audios.pack(side="right", padx=6)

        self.btn_cancel_clean = ctk.CTkButton(
            clean_header,
            text=t("btn_cancel"),
            fg_color="#dc2626",
            hover_color="#b91c1c",
            width=80,
            state="disabled",
            command=self._on_cancel_clean_audios
        )
        self.btn_cancel_clean.pack(side="right")

        self.clean_progress_bar = ctk.CTkProgressBar(clean_frame)
        self.clean_progress_bar.pack(fill="x", padx=10, pady=(4, 2))
        self.clean_progress_bar.set(0)

        self.lbl_clean_status = ctk.CTkLabel(
            clean_frame,
            text=t("dest_clean_lbl"),
            font=ctk.CTkFont(size=11),
            text_color="#94a3b8"
        )
        self.lbl_clean_status.pack(anchor="w", padx=10, pady=(2, 6))

    def _on_browse_dataset(self):
        folder = filedialog.askdirectory(title="Seleccionar carpeta con audios y metadata.csv")
        if folder:
            self.current_dataset_path.set(folder)
            self._on_validate_dataset()

    def _on_validate_dataset(self):
        path = self.current_dataset_path.get().strip()
        if not path:
            messagebox.showwarning(t("msg_warn"), t("msg_select_folder"))
            return

        report = validate_dataset(path)
        self.txt_dataset_diag.delete("1.0", "end")
        self.txt_dataset_diag.insert("end", report.summary())

        if report.voice_name_guess and self.current_voice_name.get() in ("nueva_voz", ""):
            self.current_voice_name.set(report.voice_name_guess)

        limpios_dir = os.path.join(path, "limpios")
        if os.path.isdir(limpios_dir):
            wavs_in_limpios = len([f for f in os.listdir(limpios_dir) if f.lower().endswith(".wav")])
            if wavs_in_limpios >= TARGET_AUDIO_COUNT:
                self.current_clean_path.set(limpios_dir)
                self.lbl_clean_status.configure(text=f"Carpeta limpios/ con {wavs_in_limpios} audios detectada.")
            else:
                self.current_clean_path.set(path)
                self.lbl_clean_status.configure(text=f"Carpeta limpios/ tiene {wavs_in_limpios} audios. Si deseas limpiarlos, pulsa el botón verde.")
        else:
            self.current_clean_path.set(path)
            self.lbl_clean_status.configure(text=f"Destino para audios limpios: {limpios_dir}")

        if report.is_valid:
            self.set_status("Dataset validado con éxito.")
        else:
            self.set_status("Se encontraron errores en el dataset.")

    def _on_start_clean_audios(self):
        in_dir = self.current_dataset_path.get().strip()
        if not in_dir or not os.path.isdir(in_dir):
            messagebox.showerror(t("msg_error"), t("msg_select_valid_folder"))
            return

        out_dir = os.path.join(in_dir, "limpios")
        self.current_clean_path.set(out_dir)

        self.btn_clean_audios.configure(state="disabled")
        self.btn_cancel_clean.configure(state="normal")
        self.clean_progress_bar.set(0)

        def worker():
            def progress_cb(current, total, filename):
                frac = current / max(total, 1)
                self.after(0, lambda: self._update_clean_progress(frac, current, total, filename))

            def log_cb(msg):
                self.after(0, lambda: self._append_dataset_log(msg))

            success, msg = self.audio_cleaner.process_dataset(
                input_dir=in_dir,
                output_dir=out_dir,
                on_progress=progress_cb,
                on_log=log_cb
            )

            self.after(0, lambda: self._on_clean_finished(success, msg))

        threading.Thread(target=worker, daemon=True).start()

    def _update_clean_progress(self, frac, current, total, filename):
        self.clean_progress_bar.set(frac)
        self.lbl_clean_status.configure(text=f"Procesando [{current}/{total}]: {filename}")

    def _append_dataset_log(self, text):
        self.txt_dataset_diag.insert("end", f"\n[FFmpeg] {text}")
        self.txt_dataset_diag.see("end")

    def _on_cancel_clean_audios(self):
        self.audio_cleaner.cancel()
        self.set_status("Cancelación solicitada...")

    def _on_clean_finished(self, success: bool, msg: str):
        self.btn_clean_audios.configure(state="normal")
        self.btn_cancel_clean.configure(state="disabled")
        self.lbl_clean_status.configure(text=msg)
        self.set_status(msg)
        if success:
            try:
                from core.sound_notifier import play_victory_fanfare
                play_victory_fanfare()
            except Exception:
                pass
            messagebox.showinfo("Limpieza Completada", msg)
        else:
            messagebox.showwarning("Aviso", msg)

    # ==========================================
    # PESTAÑA 2: DIAGNÓSTICO DE ENTORNO
    # ==========================================
    def _setup_env_tab(self):
        parent = self.tab_env

        # 1. Ficha de Hardware Gráfico y Sistema Detectado (Exclusivo NVIDIA)
        self.hw_card = ctk.CTkFrame(parent, fg_color="#0f172a", border_width=1, border_color="#334155", corner_radius=10)
        self.hw_card.pack(fill="x", padx=10, pady=(8, 4))

        hw_header = ctk.CTkFrame(self.hw_card, fg_color="transparent")
        hw_header.pack(fill="x", padx=12, pady=(8, 4))

        ctk.CTkLabel(
            hw_header,
            text=t("hw_profile_title"),
            font=ctk.CTkFont(family="Segoe UI", size=13, weight="bold"),
            text_color="#38bdf8"
        ).pack(side="left")

        self.lbl_hw_badge = ctk.CTkLabel(
            hw_header,
            text=t("hw_scanning"),
            font=ctk.CTkFont(family="Segoe UI", size=11, weight="bold"),
            fg_color="#334155",
            text_color="#ffffff",
            corner_radius=6,
            width=160,
            height=26
        )
        self.lbl_hw_badge.pack(side="right")

        # Filas de información de hardware
        hw_info_frame = ctk.CTkFrame(self.hw_card, fg_color="transparent")
        hw_info_frame.pack(fill="x", padx=12, pady=(0, 8))

        row1 = ctk.CTkFrame(hw_info_frame, fg_color="transparent")
        row1.pack(fill="x", pady=2)
        self.lbl_hw_gpu = ctk.CTkLabel(
            row1,
            text=t("hw_gpu_detecting"),
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
            text_color="#f8fafc"
        )
        self.lbl_hw_gpu.pack(side="left")

        self.lbl_hw_arch = ctk.CTkLabel(
            row1,
            text="",
            font=ctk.CTkFont(family="Segoe UI", size=11),
            text_color="#94a3b8"
        )
        self.lbl_hw_arch.pack(side="right")

        row2 = ctk.CTkFrame(hw_info_frame, fg_color="transparent")
        row2.pack(fill="x", pady=2)
        self.lbl_hw_cuda = ctk.CTkLabel(
            row2,
            text=t("hw_cuda_eval"),
            font=ctk.CTkFont(family="Segoe UI", size=11),
            text_color="#38bdf8"
        )
        self.lbl_hw_cuda.pack(side="left")

        self.lbl_hw_specs = ctk.CTkLabel(
            row2,
            text=t("hw_ram_calc"),
            font=ctk.CTkFont(family="Segoe UI", size=11),
            text_color="#94a3b8"
        )
        self.lbl_hw_specs.pack(side="right")

        row3 = ctk.CTkFrame(hw_info_frame, fg_color="transparent")
        row3.pack(fill="x", pady=(4, 0))
        self.lbl_hw_batch = ctk.CTkLabel(
            row3,
            text="",
            font=ctk.CTkFont(family="Segoe UI", size=11),
            text_color="#a7f3d0"
        )
        self.lbl_hw_batch.pack(side="left")

        self.btn_apply_batch = ctk.CTkButton(
            row3,
            text=t("btn_apply_batch"),
            width=140,
            height=24,
            font=ctk.CTkFont(size=11),
            fg_color="#0284c7",
            hover_color="#0369a1",
            command=self._on_apply_recommended_batch
        )

        # 2. Barra de acciones y diagnóstico de módulos
        top_frame = ctk.CTkFrame(parent, fg_color="transparent")
        top_frame.pack(fill="x", padx=10, pady=(6, 4))

        ctk.CTkLabel(
            top_frame,
            text=t("deps_status_title"),
            font=ctk.CTkFont(weight="bold")
        ).pack(side="left")

        self.btn_repair_env = ctk.CTkButton(
            top_frame,
            text=t("btn_install_all"),
            fg_color="#ea580c",
            hover_color="#c2410c",
            command=self._on_repair_env
        )
        self.btn_repair_env.pack(side="right", padx=(8, 0))

        btn_run_env = ctk.CTkButton(
            top_frame,
            text=t("btn_rescan"),
            width=130,
            fg_color="#334155",
            hover_color="#475569",
            command=self._on_run_env_checks
        )
        btn_run_env.pack(side="right")

        # 3. Contenedor de dos paneles (Izquierda: checks / Derecha: terminal en vivo)
        diag_split = ctk.CTkFrame(parent, fg_color="transparent")
        diag_split.pack(fill="both", expand=True, padx=10, pady=4)
        diag_split.grid_columnconfigure(0, weight=1, uniform="diag")
        diag_split.grid_columnconfigure(1, weight=1, uniform="diag")
        diag_split.grid_rowconfigure(0, weight=1)

        # Panel izquierdo: Lista desplazable de tarjetas de estado
        self.scroll_env_results = ctk.CTkScrollableFrame(diag_split)
        self.scroll_env_results.grid(row=0, column=0, sticky="nsew", padx=(0, 6))

        # Panel derecho: Progreso y Terminal en Vivo
        self.repair_log_frame = ctk.CTkFrame(diag_split, fg_color="#090d16", border_width=1, border_color="#334155")
        self.repair_log_frame.grid(row=0, column=1, sticky="nsew", padx=(6, 0))

        step_header = ctk.CTkFrame(self.repair_log_frame, fg_color="transparent")
        step_header.pack(fill="x", padx=10, pady=(8, 2))

        self.repair_step_lbl = ctk.CTkLabel(
            step_header,
            text=t("terminal_diag_title"),
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
            text_color="#f8fafc",
            anchor="w"
        )
        self.repair_step_lbl.pack(fill="x", anchor="w")

        self.repair_pulse_lbl = ctk.CTkLabel(
            step_header,
            text=t("terminal_diag_idle"),
            font=ctk.CTkFont(family="Segoe UI", size=11),
            text_color="#38bdf8",
            anchor="w"
        )
        self.repair_pulse_lbl.pack(fill="x", anchor="w", pady=(2, 0))

        self.repair_progress_bar = ctk.CTkProgressBar(
            self.repair_log_frame,
            height=12,
            progress_color="#10b981",
            fg_color="#1e293b"
        )
        self.repair_progress_bar.pack(fill="x", padx=10, pady=(4, 6))
        self.repair_progress_bar.set(0.0)

        self.repair_log_txt = ctk.CTkTextbox(
            self.repair_log_frame,
            font=ctk.CTkFont(family="Consolas", size=11),
            fg_color="#050811",
            text_color="#f59e0b"
        )
        self.repair_log_txt.pack(fill="both", expand=True, padx=10, pady=(0, 8))
        self.repair_log_txt.insert("end", t("terminal_diag_wait") + "\n")
        make_textbox_readonly(self.repair_log_txt)

        # Ejecutar chequeo inicial
        self.after(500, self._on_run_env_checks)

    def _on_apply_recommended_batch(self):
        """Aplica el batch size óptimo calculado según la VRAM detectada."""
        if self.hardware_profile and hasattr(self, "batch_size_var"):
            rec = str(self.hardware_profile.recommended_batch_size)
            self.batch_size_var.set(rec)
            self._save_session_config()
            self.set_status(f"Batch Size óptimo configurado en {rec} para {self.hardware_profile.gpu_name}.")
            messagebox.showinfo("Configuración Óptima", f"Batch Size ajustado automáticamente a {rec}.\nOptimizado para tus {self.hardware_profile.vram_gb} GB de VRAM.")

    def _on_run_env_checks(self):
        for widget in self.scroll_env_results.winfo_children():
            widget.destroy()

        loading_lbl = ctk.CTkLabel(
            self.scroll_env_results,
            text="Escaneando tarjeta gráfica NVIDIA, recursos de hardware y ecosistema de clonación...",
            font=ctk.CTkFont(size=13)
        )
        loading_lbl.pack(pady=20)

        def worker():
            hw, results = self.env_checker.run_all_checks()
            self.after(0, lambda: self._render_env_results(hw, results))

        threading.Thread(target=worker, daemon=True).start()

    def _render_env_results(self, hw: HardwareProfile, results):
        self.hardware_profile = hw

        # Actualizar Ficha de Hardware
        if hw.has_nvidia:
            self.lbl_hw_badge.configure(
                text=f"✔ NVIDIA {hw.gpu_arch.split()[0]} CUDA",
                fg_color="#0f766e"
            )
            self.lbl_hw_gpu.configure(
                text=t("hw_gpu_line", name=hw.gpu_name, vram=hw.vram_gb),
                text_color="#4ade80"
            )
            self.lbl_hw_arch.configure(
                text=t("hw_arch_line", arch=hw.gpu_arch, gtype=hw.gpu_type)
            )
            self.lbl_hw_cuda.configure(
                text=t("hw_cuda_line", fish=hw.cuda_wheel_fish, piper=hw.cuda_wheel_piper, drv=hw.driver_version)
            )
            self.lbl_hw_specs.configure(
                text=t("hw_specs_line", ram_a=hw.ram_avail_gb, ram_t=hw.ram_total_gb, disk=hw.disk_free_gb)
            )
            self.lbl_hw_batch.configure(
                text=t("hw_batch_line", vram=hw.vram_gb, batch=hw.recommended_batch_size)
            )
            self.btn_apply_batch.pack(side="right")
        else:
            self.lbl_hw_badge.configure(
                text=t("hw_no_nvidia"),
                fg_color="#b91c1c"
            )
            self.lbl_hw_gpu.configure(
                text=t("hw_incompat_gpu"),
                text_color="#f87171"
            )
            self.lbl_hw_arch.configure(
                text=t("hw_req_nvidia")
            )
            self.lbl_hw_cuda.configure(
                text=hw.status_message,
                text_color="#fca5a5"
            )
            self.lbl_hw_specs.configure(
                text=t("hw_specs_line", ram_a=hw.ram_avail_gb, ram_t=hw.ram_total_gb, disk=hw.disk_free_gb)
            )
            self.btn_apply_batch.pack_forget()

        # Renderizar lista de comprobaciones
        for widget in self.scroll_env_results.winfo_children():
            widget.destroy()

        all_ok = True
        for r in results:
            if not r.status:
                all_ok = False

            badge_text = t("check_ok") if r.status else t("check_missing")
            badge_bg = "#15803d" if r.status else "#b91c1c"
            badge_fg = "#ffffff"
            title_color = "#4ade80" if r.status else "#f87171"
            msg_color = "#cbd5e1" if r.status else "#fca5a5"
            border_col = "#166534" if r.status else "#991b1b"
            card_bg = "#131b24" if r.status else "#261313"

            row = ctk.CTkFrame(
                self.scroll_env_results,
                fg_color=card_bg,
                border_width=1,
                border_color=border_col,
                corner_radius=8
            )
            row.pack(fill="x", padx=6, pady=4)

            lbl_badge = ctk.CTkLabel(
                row,
                text=badge_text,
                font=ctk.CTkFont(family="Segoe UI", size=11, weight="bold"),
                fg_color=badge_bg,
                text_color=badge_fg,
                corner_radius=6,
                width=65,
                height=26
            )
            lbl_badge.pack(side="left", padx=(10, 8), pady=8)

            info_box = ctk.CTkFrame(row, fg_color="transparent")
            info_box.pack(side="left", fill="x", expand=True, padx=4, pady=4)

            ctk.CTkLabel(
                info_box,
                text=r.name,
                font=ctk.CTkFont(family="Segoe UI", weight="bold", size=13),
                text_color=title_color
            ).pack(anchor="w")

            ctk.CTkLabel(
                info_box,
                text=r.message,
                font=ctk.CTkFont(size=12),
                text_color=msg_color
            ).pack(anchor="w")

            if r.details:
                ctk.CTkLabel(
                    info_box,
                    text=r.details[:140],
                    font=ctk.CTkFont(family="Consolas", size=10),
                    text_color="#94a3b8" if r.status else "#f87171"
                ).pack(anchor="w")

        # Estado global
        if all_ok:
            self.gpu_badge.configure(text=t("badge_ready"), fg_color="#0f766e")
            self.btn_repair_env.configure(
                text=t("btn_reinstall_all"),
                fg_color="#334155",
                hover_color="#475569"
            )
            if not self.env_installer.is_installing:
                self.repair_pulse_lbl.configure(text=t("terminal_diag_all_ok"), text_color="#4ade80")
                self.repair_progress_bar.set(1.0)
                cur_log = self.repair_log_txt.get("1.0", "end").strip()
                if not cur_log or cur_log == t("terminal_diag_wait"):
                    self.repair_log_txt.configure(state="normal")
                    self.repair_log_txt.delete("1.0", "end")
                    self.repair_log_txt.insert("end", t("terminal_diag_log_ok", total=len(results)) + "\n")
                    self.repair_log_txt.configure(state="disabled")
        else:
            self.gpu_badge.configure(text=t("badge_missing"), fg_color="#ea580c")
            self.btn_repair_env.configure(
                text=t("btn_install_all"),
                fg_color="#ea580c",
                hover_color="#c2410c"
            )
            missing_items = [r.name for r in results if not r.status]
            if not self.env_installer.is_installing:
                self.repair_pulse_lbl.configure(text=t("terminal_diag_idle"), text_color="#38bdf8")
                self.repair_progress_bar.set(0.0)
                cur_log = self.repair_log_txt.get("1.0", "end").strip()
                if not cur_log or cur_log == t("terminal_diag_wait"):
                    self.repair_log_txt.configure(state="normal")
                    self.repair_log_txt.delete("1.0", "end")
                    self.repair_log_txt.insert(
                        "end",
                        t("terminal_diag_log_missing", count=len(missing_items), items="\n• ".join(missing_items)) + "\n"
                    )
                    self.repair_log_txt.configure(state="disabled")

            # Si es el primer arranque y faltan componentes, asistir amablemente al usuario
            if not self.has_prompted_auto_setup:
                self.has_prompted_auto_setup = True
                prompt_text = (
                    f"¡Bienvenido a Piper Voice Studio!\n\n"
                    f"Se ha detectado tu tarjeta gráfica:\n"
                    f"• {hw.gpu_name} ({hw.vram_gb} GB VRAM)\n"
                    f"• Arquitectura: {hw.gpu_arch} ({hw.gpu_type})\n\n"
                    f"Para que el paquete sea ligero (ZIP de pocos MB), los repositorios y librerías neuronales "
                    f"se descargarán y configurarán automáticamente a medida de tu tarjeta gráfica.\n\n"
                    f"Componentes pendientes ({len(missing_items)}):\n• " +
                    "\n• ".join(missing_items[:6]) +
                    ("\n• ..." if len(missing_items) > 6 else "") +
                    "\n\n¿Deseas iniciar la descarga e instalación automática a medida ahora mismo?"
                )
                if messagebox.askyesno("Asistente de Puesta a Punto", prompt_text, parent=self):
                    self.tabview.set(t("tab_env"))
                    has_base = any("Modelo Base" in r.name and r.status for r in results)
                    chosen_lang = None if has_base else self._ask_base_model_dialog()
                    self._on_repair_env(voice_lang_code=chosen_lang)

    def _ask_base_model_dialog(self) -> str:
        """Diálogo inicial para elegir qué modelo base de idioma descargar bajo demanda."""
        result = {"code": self.voice_lang_var.get() or "es"}
        dlg = ctk.CTkToplevel(self)
        dlg.title(t("dlg_first_base_title"))
        dlg.geometry("460x240")
        dlg.resizable(False, False)
        dlg.transient(self)
        dlg.grab_set()

        ctk.CTkLabel(
            dlg,
            text=t("dlg_first_base_desc"),
            font=ctk.CTkFont(size=13, weight="bold"),
            justify="center",
        ).pack(padx=16, pady=(16, 6))

        ctk.CTkLabel(
            dlg,
            text=t("dlg_first_base_time"),
            font=ctk.CTkFont(size=11),
            text_color="#94a3b8",
            wraplength=420,
            justify="center",
        ).pack(padx=16, pady=(0, 6))

        labels = get_voice_lang_labels()
        cur_label = get_voice_lang(result["code"])["label"]
        sel_var = tk.StringVar(value=cur_label)
        ctk.CTkOptionMenu(dlg, variable=sel_var, values=labels, width=360).pack(padx=16, pady=8)

        def confirm():
            cfg = VOICE_LANG_BY_LABEL.get(sel_var.get())
            if cfg:
                result["code"] = cfg["code"]
                self.voice_lang_var.set(cfg["code"])
                self._save_session_config()
            dlg.destroy()

        def skip():
            result["code"] = None
            dlg.destroy()

        btns = ctk.CTkFrame(dlg, fg_color="transparent")
        btns.pack(pady=14)
        ctk.CTkButton(btns, text=t("btn_dl_this_base"), fg_color="#0284c7", command=confirm).pack(side="left", padx=6)
        ctk.CTkButton(btns, text=t("btn_skip_now"), fg_color="#475569", command=skip).pack(side="left", padx=6)

        self.wait_window(dlg)
        return result["code"]

    def _on_repair_env(self, voice_lang_code: str = None):
        self.btn_repair_env.configure(state="disabled")
        self.repair_log_txt.delete("1.0", "end")
        self.repair_progress_bar.set(0.0)
        self.repair_step_lbl.configure(text=t("repair_starting"))
        self.repair_pulse_lbl.configure(text=t("repair_connecting"))
        self.set_status("Descargando e instalando componentes a medida de tu GPU...")

        def progress_cb(step, total, title):
            pct = step / total
            self.after(0, lambda: self._update_repair_progress(step, total, pct, title))

        def log_cb(line):
            self.after(0, lambda: self._append_repair_log(line))

        def finish_cb(success, msg):
            self.after(0, lambda: self._on_repair_finish(success, msg))

        self.env_installer.install_or_repair_all(
            hw_profile=self.hardware_profile,
            on_progress=progress_cb,
            on_log=log_cb,
            on_finish=finish_cb,
            voice_lang_code=voice_lang_code,
        )

    def _update_repair_progress(self, step: int, total: int, pct: float, title: str):
        self.repair_progress_bar.set(pct)
        self.repair_step_lbl.configure(text=t("repair_step", step=step, total=total, pct=int(pct * 100), title=title))
        self.repair_pulse_lbl.configure(text=t("repair_active"))

    def _append_repair_log(self, text):
        self.repair_log_txt.insert("end", text + "\n")
        self.repair_log_txt.see("end")

    def _on_repair_finish(self, success: bool, msg: str):
        self.btn_repair_env.configure(state="normal")
        self.repair_progress_bar.set(1.0 if success else 0.0)
        self.repair_step_lbl.configure(text=t("repair_done_title") if success else t("repair_stopped_title"))
        self.repair_pulse_lbl.configure(text=t("repair_pulse_ok") if success else t("repair_pulse_err"))
        self.set_status(msg)
        if success:
            try:
                from core.sound_notifier import play_victory_fanfare
                play_victory_fanfare()
            except Exception:
                pass
            messagebox.showinfo(
                "Puesta a Punto Completada",
                "¡Todo listo!\n\n"
                "Se han descargado y configurado con éxito todas las librerías, repositorios y modelos a medida de tu GPU.\n"
                "Ya puedes generar tus 300 audios con Fish Speech e iniciar el entrenamiento neuronal.",
                parent=self
            )
        else:
            messagebox.showerror("Aviso de Puesta a Punto", msg, parent=self)
        self._on_run_env_checks()

    # ==========================================
    # PESTAÑA 3: ENTRENAMIENTO
    # ==========================================
    def _setup_train_tab(self):
        parent = self.tab_train

        # Panel superior de configuración
        cfg_frame = ctk.CTkFrame(parent)
        cfg_frame.pack(fill="x", padx=10, pady=8)

        # Voz activa con selector desplegable de modelos existentes + botón refrescar
        ctk.CTkLabel(cfg_frame, text=t("active_voice_lbl"), font=ctk.CTkFont(weight="bold")).grid(row=0, column=0, padx=8, pady=6, sticky="w")

        voice_box = ctk.CTkFrame(cfg_frame, fg_color="transparent")
        voice_box.grid(row=0, column=1, padx=6, pady=6, sticky="w")

        self.combo_voice = ctk.CTkComboBox(
            voice_box,
            variable=self.current_voice_name,
            values=self._scan_available_voices(),
            width=165,
            command=self._on_voice_selected
        )
        self.combo_voice.pack(side="left", padx=(0, 4))

        btn_refresh_voices = ctk.CTkButton(
            voice_box,
            text="🔄",
            width=28,
            height=28,
            fg_color="#334155",
            hover_color="#475569",
            command=self._refresh_voice_list
        )
        btn_refresh_voices.pack(side="left")

        # Épocas máximas
        ctk.CTkLabel(cfg_frame, text=t("max_epochs_lbl"), font=ctk.CTkFont(weight="bold")).grid(row=0, column=2, padx=8, pady=6, sticky="w")
        ctk.CTkEntry(cfg_frame, textvariable=self.max_epochs_var, width=110).grid(row=0, column=3, padx=6, pady=6)

        # Batch size
        ctk.CTkLabel(cfg_frame, text=t("batch_size_lbl"), font=ctk.CTkFont(weight="bold")).grid(row=0, column=4, padx=8, pady=6, sticky="w")
        ctk.CTkOptionMenu(cfg_frame, variable=self.batch_size_var, values=["4", "8", "16"], width=90).grid(row=0, column=5, padx=6, pady=6)

        # Idioma de la voz / Modelo Base (bajo demanda)
        ctk.CTkLabel(cfg_frame, text=t("voice_lang_lbl"), font=ctk.CTkFont(weight="bold")).grid(row=1, column=0, padx=8, pady=(0, 6), sticky="w")
        self.voice_lang_label_var = tk.StringVar(value=get_voice_lang(self.voice_lang_var.get())["label"])
        ctk.CTkOptionMenu(
            cfg_frame,
            variable=self.voice_lang_label_var,
            values=get_voice_lang_labels(),
            width=310,
            command=self._on_voice_lang_changed,
        ).grid(row=1, column=1, columnspan=3, padx=6, pady=(0, 6), sticky="w")

        self.btn_download_base = ctk.CTkButton(
            cfg_frame,
            text=t("btn_download_base"),
            width=185,
            fg_color="#0284c7",
            hover_color="#0369a1",
            command=self._on_download_base_model,
        )
        self.btn_download_base.grid(row=1, column=4, columnspan=2, padx=6, pady=(0, 6), sticky="w")
        self.after(100, self._refresh_base_model_btn_state)

        # Espaciador para alinear el monitor de GPU a la derecha bajo la pestaña 'Exportar'
        cfg_frame.grid_columnconfigure(6, weight=1)

        # Animación de entrenamiento (oculta hasta iniciar entrenamiento)
        self.train_anim_widget = TrainingAnimationWidget(cfg_frame)
        self.train_anim_widget.grid(row=0, column=6, rowspan=2, padx=10, pady=4, sticky="ew")
        self.train_anim_widget.grid_remove()

        # Tarjeta Monitor de GPU CUDA en tiempo real
        gpu_card = ctk.CTkFrame(cfg_frame, fg_color="#181825", corner_radius=8, border_width=1, border_color="#334155")
        gpu_card.grid(row=0, column=7, rowspan=2, padx=(10, 8), pady=4, sticky="e")

        gpu_inner = ctk.CTkFrame(gpu_card, fg_color="transparent")
        gpu_inner.pack(padx=12, pady=4)

        top_row = ctk.CTkFrame(gpu_inner, fg_color="transparent")
        top_row.pack(fill="x")

        ctk.CTkLabel(top_row, text="⚡", font=ctk.CTkFont(size=14)).pack(side="left", padx=(0, 4))
        ctk.CTkLabel(top_row, text="GPU CUDA:", font=ctk.CTkFont(weight="bold", size=12), text_color="#cbd5e1").pack(side="left")

        self.lbl_cuda_pct = ctk.CTkLabel(
            top_row,
            text="0%",
            font=ctk.CTkFont(family="Segoe UI", size=14, weight="bold"),
            text_color="#38bdf8"
        )
        self.lbl_cuda_pct.pack(side="right", padx=(10, 0))

        self.gpu_bar = ctk.CTkProgressBar(gpu_inner, width=150, height=8, corner_radius=4)
        self.gpu_bar.pack(fill="x", pady=(2, 2))
        self.gpu_bar.set(0.0)

        self.lbl_gpu_details = ctk.CTkLabel(
            gpu_inner,
            text="VRAM: 0.0 / 8.0 GB • --°C",
            font=ctk.CTkFont(family="Segoe UI", size=10),
            text_color="#94a3b8"
        )
        self.lbl_gpu_details.pack(anchor="w")

        # Botonera de acciones
        actions_frame = ctk.CTkFrame(parent)
        actions_frame.pack(fill="x", padx=10, pady=4)

        self.btn_preprocess = ctk.CTkButton(
            actions_frame,
            text=t("btn_preprocess"),
            fg_color="#0284c7",
            hover_color="#0369a1",
            command=self._on_run_preprocess
        )
        self.btn_preprocess.pack(side="left", padx=8, pady=8)

        self.btn_start_train = ctk.CTkButton(
            actions_frame,
            text=t("btn_start_train"),
            fg_color="#16a34a",
            hover_color="#15803d",
            command=self._on_start_train
        )
        self.btn_start_train.pack(side="left", padx=8, pady=8)

        self.btn_stop_train = ctk.CTkButton(
            actions_frame,
            text=t("btn_stop_train"),
            fg_color="#dc2626",
            hover_color="#b91c1c",
            state="disabled",
            command=self._on_stop_train
        )
        self.btn_stop_train.pack(side="left", padx=8, pady=8)

        self.lbl_train_info = ctk.CTkLabel(
            actions_frame,
            text=t("train_waiting"),
            font=ctk.CTkFont(size=12),
            text_color="#94a3b8"
        )
        self.lbl_train_info.pack(side="right", padx=15)

        # Terminal de Logs en Vivo
        log_frame = ctk.CTkFrame(parent)
        log_frame.pack(fill="both", expand=True, padx=10, pady=6)

        log_top = ctk.CTkFrame(log_frame, fg_color="transparent")
        log_top.pack(fill="x", padx=8, pady=(6, 2))

        ctk.CTkLabel(log_top, text=t("train_terminal_lbl"), font=ctk.CTkFont(weight="bold")).pack(side="left")

        btn_clear_log = ctk.CTkButton(
            log_top,
            text=t("btn_clear_log"),
            width=90,
            command=lambda: self.txt_train_log.delete("1.0", "end")
        )
        btn_clear_log.pack(side="right")

        self.btn_reset_gpu = ctk.CTkButton(
            log_top,
            text=t("btn_reset_wsl"),
            width=165,
            fg_color="#334155",
            hover_color="#475569",
            command=self._on_manual_reset_gpu
        )
        self.btn_reset_gpu.pack(side="right", padx=(0, 8))

        self.txt_train_log = ctk.CTkTextbox(
            log_frame,
            font=ctk.CTkFont(family="Consolas", size=11),
            fg_color="#090d16",
            text_color="#38bdf8"
        )
        self.txt_train_log.pack(fill="both", expand=True, padx=8, pady=6)
        make_textbox_readonly(self.txt_train_log)

    def _on_run_preprocess(self):
        voice = self.current_voice_name.get().strip()
        clean_dir = self.current_clean_path.get().strip()
        d_path = self.current_dataset_path.get().strip()

        # Comprobar si clean_dir tiene archivos .wav reales
        has_wavs = False
        if clean_dir and os.path.isdir(clean_dir):
            if len([f for f in os.listdir(clean_dir) if f.lower().endswith(".wav")]) > 0:
                has_wavs = True

        # Si no tiene wavs, usar d_path si tiene wavs
        if not has_wavs:
            if d_path and os.path.isdir(d_path):
                if len([f for f in os.listdir(d_path) if f.lower().endswith(".wav")]) > 0:
                    clean_dir = d_path
                    self.current_clean_path.set(d_path)
                    has_wavs = True

        if not clean_dir or not os.path.isdir(clean_dir) or not has_wavs:
            messagebox.showerror(
                "Error",
                "No se encontraron archivos de audio .wav.\n"
                "Asegúrate de haber seleccionado la carpeta con los audios en la Pestaña 1."
            )
            return

        # Protección 1: Si ya existen checkpoints entrenados para esta voz, avisar antes de re-preprocesar
        existing_ckpts = self.trainer.find_all_checkpoints(voice)
        if existing_ckpts:
            latest = existing_ckpts[-1]
            if not messagebox.askyesno(
                "Modelo Ya Entrenado",
                f"La voz '{voice}' ya tiene un entrenamiento avanzado (Época {latest.epoch}).\n\n"
                "Si preprocesas de nuevo con otra carpeta de audios, se reiniciará la base del dataset.\n\n"
                "• Si solo quieres continuar entrenando, pulsa 'No' y haz clic directamente en '2. Iniciar / Reanudar Entrenamiento'.\n\n"
                "¿Deseas volver a preprocesar de todas formas?",
            ):
                return

        # Protección 2: Comprobar concordancia básica del nombre de los audios en disco
        wav_files = [f for f in os.listdir(clean_dir) if f.lower().endswith(".wav")]
        if wav_files:
            first_wav = sorted(wav_files)[0]
            prefix_match = re.match(r"^([a-zA-Z0-9_\-]+?)[_\-\d]", first_wav)
            if prefix_match:
                inferred = prefix_match.group(1).lower().strip("_-")
                clean_v = voice.lower().replace("-", "_").strip()
                if inferred and clean_v and inferred not in clean_v and clean_v not in inferred:
                    if not messagebox.askyesno(
                        "Posible Discrepancia de Voz",
                        f"Los audios de la carpeta seleccionada tienen prefijo '{inferred}' (ej: {first_wav}),\n"
                        f"pero el modelo seleccionado en 'Voz Activa' es '{voice}'.\n\n"
                        f"¿Estás seguro de que quieres preprocesar estos audios para el modelo '{voice}'?",
                    ):
                        return

        self.btn_preprocess.configure(state="disabled")
        self.lbl_train_info.configure(text=t("preproc_running"))

        def log_cb(line):
            self.after(0, lambda: self._append_train_log(line))

        def finish_cb(success, msg):
            self.after(0, lambda: self._on_preprocess_finish(success, msg))

        cfg = get_voice_lang(self.voice_lang_var.get())
        self.trainer.run_preprocessing(
            voice_name=voice,
            clean_dataset_win_dir=clean_dir,
            on_log=log_cb,
            on_finish=finish_cb,
            language=cfg["piper_lang"],
        )

    def _on_preprocess_finish(self, success, msg):
        self.btn_preprocess.configure(state="normal")
        self.lbl_train_info.configure(text=msg)
        self.set_status(msg)
        if success:
            try:
                from core.sound_notifier import play_victory_fanfare
                play_victory_fanfare()
            except Exception:
                pass
            messagebox.showinfo(t("btn_preprocess"), t("msg_preproc_done"))
        else:
            messagebox.showerror(t("msg_error"), msg)

    def _on_start_train(self):
        voice = self.current_voice_name.get().strip()
        try:
            max_epochs = int(self.max_epochs_var.get().strip())
        except ValueError:
            messagebox.showerror(t("msg_error"), t("msg_epochs_int"))
            return

        try:
            batch_size = int(self.batch_size_var.get().strip())
        except ValueError:
            batch_size = 8

        self.btn_start_train.configure(state="disabled")
        self.btn_stop_train.configure(state="normal")
        self.btn_preprocess.configure(state="disabled")
        self.lbl_train_info.configure(text=t("train_running"))
        if hasattr(self, "train_anim_widget"):
            self.train_anim_widget.start()

        def log_cb(line):
            self.after(0, lambda: self._append_train_log(line))

        def epoch_cb(ep):
            self.after(0, lambda: self.lbl_train_info.configure(text=t("train_epoch_saved", ep=ep, max_ep=max_epochs)))

        def finish_cb(success, msg, error_type=None, latest_epoch=None):
            self.after(0, lambda: self._on_train_finished(success, msg, error_type, latest_epoch))

        cfg = get_voice_lang(self.voice_lang_var.get())
        base_ckpt = cfg["ckpt_filename"]

        def _launch_with_base_check():
            try:
                if not self.trainer.get_latest_checkpoint(voice):
                    base_win = Path(wsl_to_win_path(f"{PIPER_TRAIN_DIR_WSL}/{base_ckpt}"))
                    if not base_win.is_file():
                        self.after(0, lambda: self.lbl_train_info.configure(
                            text=t("downloading_base_status", ckpt=base_ckpt)
                        ))
                        log_cb(f"⏳ {t('downloading_base_status', ckpt=base_ckpt)}")
                    self.env_installer.download_base_checkpoint(cfg["code"], log_cb)
                    self.after(0, self._refresh_base_model_btn_state)
                self.after(0, lambda: self.trainer.start_training(
                    voice_name=voice,
                    max_epochs=max_epochs,
                    batch_size=batch_size,
                    on_log=log_cb,
                    on_epoch_update=epoch_cb,
                    on_finish=finish_cb,
                    base_ckpt_name=base_ckpt,
                ))
            except Exception as exc:
                self.after(0, lambda: finish_cb(False, str(exc)))

        threading.Thread(target=_launch_with_base_check, daemon=True).start()

    def _refresh_base_model_btn_state(self):
        if not hasattr(self, "btn_download_base"):
            return
        cfg = get_voice_lang(self.voice_lang_var.get())
        base_win = Path(wsl_to_win_path(f"{PIPER_TRAIN_DIR_WSL}/{cfg['ckpt_filename']}"))
        if base_win.is_file():
            self.btn_download_base.configure(
                text=t("btn_base_ready"),
                fg_color="#15803d",
                hover_color="#166534",
            )
        else:
            self.btn_download_base.configure(
                text=t("btn_download_base"),
                fg_color="#0284c7",
                hover_color="#0369a1",
            )

    def _on_download_base_model(self):
        cfg = get_voice_lang(self.voice_lang_var.get())
        ckpt_name = cfg["ckpt_filename"]
        base_win = Path(wsl_to_win_path(f"{PIPER_TRAIN_DIR_WSL}/{ckpt_name}"))
        if base_win.is_file():
            messagebox.showinfo(
                t("dlg_base_available_title"),
                t("dlg_base_available_msg", ckpt=ckpt_name, label=cfg["label"], path=base_win),
                parent=self,
            )
            self._refresh_base_model_btn_state()
            return

        if not messagebox.askyesno(
            t("dlg_base_title"),
            t("dlg_base_confirm_msg", label=cfg["label"], ckpt=ckpt_name),
            parent=self,
        ):
            return

        self.btn_download_base.configure(state="disabled", text=t("btn_downloading_base"))
        self.lbl_train_info.configure(text=t("downloading_base_status", ckpt=ckpt_name))
        self._append_train_log(f"⏳ {t('downloading_base_status', ckpt=ckpt_name)}")

        def log_cb(line):
            self.after(0, lambda: self._append_train_log(line))

        def _worker():
            try:
                self.env_installer.download_base_checkpoint(cfg["code"], log_cb)
                def _ok():
                    self.btn_download_base.configure(state="normal")
                    self._refresh_base_model_btn_state()
                    self.lbl_train_info.configure(text=t("dlg_base_done_msg", ckpt=ckpt_name))
                    try:
                        from core.sound_notifier import play_victory_fanfare
                        play_victory_fanfare()
                    except Exception:
                        pass
                    messagebox.showinfo(t("dlg_base_done_title"), t("dlg_base_done_msg", ckpt=ckpt_name), parent=self)
                self.after(0, _ok)
            except Exception as exc:
                def _err():
                    self.btn_download_base.configure(state="normal")
                    self._refresh_base_model_btn_state()
                    self.lbl_train_info.configure(text=t("dlg_base_err_title"))
                    messagebox.showerror(t("dlg_base_err_title"), str(exc), parent=self)
                self.after(0, _err)

        threading.Thread(target=_worker, daemon=True).start()

    def _on_voice_lang_changed(self, label: str):
        cfg = VOICE_LANG_BY_LABEL.get(label)
        if cfg:
            self.voice_lang_var.set(cfg["code"])
            self._save_session_config()
            self._refresh_base_model_btn_state()

    def _on_manual_reset_gpu(self):
        """Permite al usuario reiniciar manualmente el subsistema WSL2 y la GPU si sospecha bloqueo o desincronización."""
        if self.trainer.is_training:
            if not messagebox.askyesno(
                "Entrenamiento en curso",
                "Hay un entrenamiento ejecutándose actualmente.\n\n"
                "Para reiniciar el subsistema de forma segura, primero debes detener el entrenamiento.\n"
                "¿Deseas enviar la señal de detención segura (Ctrl+C) ahora?",
                parent=self
            ):
                return
            self._on_stop_train()
            return

        self.btn_reset_gpu.configure(state="disabled")
        self.set_status("Restableciendo subsistema WSL2 y GPU...")
        self._append_train_log("\n[SISTEMA] Restableciendo subsistema WSL2 y controlador de GPU...")

        def worker():
            ok, msg = self.trainer.auto_recover_gpu()
            def done():
                self.btn_reset_gpu.configure(state="normal")
                self.set_status("WSL2 y GPU restablecidos con éxito." if ok else "Aviso al reiniciar WSL2.")
                self._append_train_log(f"[SISTEMA] ✓ {msg}\n")
                messagebox.showinfo("Entorno GPU / WSL2", f"{msg}\n\nPuedes continuar o iniciar el entrenamiento con normalidad.", parent=self)
            self.after(0, done)

        threading.Thread(target=worker, daemon=True).start()

    def _on_stop_train(self):
        self.btn_stop_train.configure(state="disabled")
        self.lbl_train_info.configure(text=t("train_stopping"))
        ok, msg = self.trainer.stop_training()
        self._append_train_log(f"\n[CONTROL] {msg}")

    def _on_train_finished(self, success, msg, error_type=None, latest_epoch=None):
        if hasattr(self, "train_anim_widget"):
            self.train_anim_widget.stop()
        self.btn_start_train.configure(state="normal")
        self.btn_stop_train.configure(state="disabled")
        self.btn_preprocess.configure(state="normal")
        self.lbl_train_info.configure(text=msg)
        self.set_status(msg)
        self._on_refresh_checkpoints()

        # Si el usuario detuvo el entrenamiento manualmente o completó el objetivo, terminar
        if success or self.trainer.was_stopped_by_user:
            return

        voice = self.current_voice_name.get().strip()
        last_ckpt = self.trainer.get_latest_checkpoint(voice)
        ckpt_str = f"Época {last_ckpt.epoch}" if last_ckpt else "modelo inicial"

        # CASO 1: Desincronización de GPU / CUDA tras suspensión o reposo de Windows
        if error_type == "CUDA_DESYNC":
            self._append_train_log("\n" + "=" * 72)
            self._append_train_log("[AUTORRECUPERACIÓN] Interrupción de GPU detectada (CUDA error: unknown error).")
            self._append_train_log("[AUTORRECUPERACIÓN] Causa: El equipo entró en suspensión/reposo mientras WSL2 usaba la gráfica.")
            self._append_train_log(f"[AUTORRECUPERACIÓN] ✓ Tu modelo y progreso están 100% INTACTOS ({ckpt_str}).")
            self._append_train_log("[AUTORRECUPERACIÓN] Ejecutando reinicio y restablecimiento automático de WSL2 y GPU...")
            self._append_train_log("=" * 72)

            self.set_status("Autorrecuperación: Restableciendo entorno GPU en segundo plano...")
            self.btn_start_train.configure(state="disabled")

            def recover_worker():
                ok, rec_msg = self.trainer.auto_recover_gpu()
                def post_recover():
                    self.btn_start_train.configure(state="normal")
                    self._append_train_log(f"[AUTORRECUPERACIÓN] ✓ {rec_msg}")
                    self._append_train_log("[AUTORRECUPERACIÓN] ✓ GPU y entorno WSL2 listos para continuar.\n")
                    self.set_status("Entorno GPU restablecido con éxito.")

                    resume = messagebox.askyesno(
                        "Recuperación Automática de GPU Completada",
                        "Se detectó una desconexión temporal de la GPU (CUDA error: unknown error).\n\n"
                        "Esto ocurre cuando Windows entra en modo suspensión o reposo de pantalla mientras se entrena en WSL2.\n\n"
                        f"• ESTADO DE TU MODELO: 100% INTACTO Y SEGURO.\n"
                        f"  Tu progreso está guardado en el checkpoint: {ckpt_str}.\n\n"
                        "• ACCIÓN REALIZADA AUTOMÁTICAMENTE:\n"
                        "  El programa ha reiniciado el subsistema WSL2 y restaurado la conexión con tu tarjeta NVIDIA GeForce RTX.\n\n"
                        "¿Deseas que el programa REANUDE el entrenamiento ahora mismo?",
                        parent=self
                    )
                    if resume:
                        self._append_train_log("[AUTORRECUPERACIÓN] Reanudando entrenamiento automáticamente a petición del usuario...\n")
                        self._on_start_train()
                    else:
                        self.lbl_train_info.configure(
                            text=f"✓ GPU lista. Haz clic en '2. Iniciar / Reanudar' para continuar ({ckpt_str})",
                            text_color="#10b981"
                        )
                self.after(0, post_recover)

            threading.Thread(target=recover_worker, daemon=True).start()

        # CASO 2: Memoria de GPU agotada (CUDA OOM)
        elif error_type == "CUDA_OOM":
            self._append_train_log("\n[AVISO GPU] Memoria VRAM agotada. Reduce el Batch Size y reanuda.")
            messagebox.showwarning(
                "Memoria VRAM Insuficiente (CUDA OOM)",
                "El entrenamiento se ha detenido porque la tarjeta gráfica se ha quedado sin memoria VRAM.\n\n"
                f"• Tu progreso previo está completamente a salvo ({ckpt_str}).\n\n"
                "QUÉ DEBES HACER DENTRO DEL PROGRAMA:\n"
                "1. En el selector 'Batch Size', reduce el valor (por ejemplo de 8 a 4).\n"
                "2. Haz clic de nuevo en '2. Iniciar / Reanudar Entrenamiento' para continuar.",
                parent=self
            )

        # CASO 3: Otro error inesperado
        else:
            self._append_train_log(f"\n[AVISO] El proceso se detuvo. Detalle: {msg}")
            messagebox.showwarning(
                "Entrenamiento Interrumpido",
                f"El entrenamiento se ha detenido inesperadamente.\n\n"
                f"• Detalle: {msg}\n"
                f"• Tu último punto de control guardado está a salvo ({ckpt_str}).\n\n"
                "Si la GPU quedó desincronizada, puedes pulsar 'Restablecer GPU / WSL2' y luego '2. Iniciar / Reanudar Entrenamiento'.",
                parent=self
            )

    def _append_train_log(self, line):
        self.txt_train_log.insert("end", line + "\n")
        self.txt_train_log.see("end")

    # ==========================================
    # PESTAÑA 4: EXPORTACIÓN Y PRUEBAS
    # ==========================================
    def _setup_export_tab(self):
        parent = self.tab_export

        # Panel de Checkpoints
        ckpt_frame = ctk.CTkFrame(parent)
        ckpt_frame.pack(fill="x", padx=10, pady=8)

        ctk.CTkLabel(ckpt_frame, text=t("avail_ckpt_lbl"), font=ctk.CTkFont(weight="bold")).grid(
            row=0, column=0, columnspan=3, padx=10, pady=(8, 4), sticky="w"
        )

        self.ckpt_dropdown_var = tk.StringVar(value=t("ckpt_none_found"))
        self.ckpt_dropdown = ctk.CTkOptionMenu(
            ckpt_frame,
            variable=self.ckpt_dropdown_var,
            values=[t("ckpt_none_found")],
            width=500
        )
        self.ckpt_dropdown.grid(row=1, column=0, padx=(10, 6), pady=6, sticky="ew")

        btn_refresh_ckpts = ctk.CTkButton(
            ckpt_frame,
            text=t("btn_search_ckpt"),
            width=140,
            command=self._on_refresh_checkpoints
        )
        btn_refresh_ckpts.grid(row=1, column=1, padx=6, pady=6)

        self.btn_export_onnx = ctk.CTkButton(
            ckpt_frame,
            text=t("btn_export_onnx"),
            fg_color="#16a34a",
            hover_color="#15803d",
            width=140,
            command=self._on_export_onnx
        )
        self.btn_export_onnx.grid(row=1, column=2, padx=(6, 10), pady=6)

        ckpt_frame.grid_columnconfigure(0, weight=1)

        # Sección de Prueba de Locución
        test_frame = ctk.CTkFrame(parent)
        test_frame.pack(fill="both", expand=True, padx=10, pady=6)

        ctk.CTkLabel(test_frame, text=t("active_onnx_lbl"), font=ctk.CTkFont(weight="bold")).pack(anchor="w", padx=10, pady=(8, 2))

        onnx_row = ctk.CTkFrame(test_frame, fg_color="transparent")
        onnx_row.pack(fill="x", padx=10, pady=2)

        self.entry_onnx_path = ctk.CTkEntry(onnx_row, textvariable=self.active_onnx_path, width=600)
        self.entry_onnx_path.pack(side="left", fill="x", expand=True, padx=(0, 6))

        btn_browse_onnx = ctk.CTkButton(onnx_row, text=t("btn_select_onnx"), width=140, command=self._on_browse_onnx)
        btn_browse_onnx.pack(side="right")

        # Texto para sintetizar
        ctk.CTkLabel(test_frame, text=t("text_to_synth_lbl"), font=ctk.CTkFont(weight="bold")).pack(anchor="w", padx=10, pady=(8, 2))

        self.entry_test_text = ctk.CTkTextbox(test_frame, height=80, font=ctk.CTkFont(size=12))
        self.entry_test_text.pack(fill="x", padx=10, pady=4)
        self.entry_test_text.insert("1.0", t("sample_synth_text"))

        # Sliders de calibración de voz
        sliders_frame = ctk.CTkFrame(test_frame)
        sliders_frame.pack(fill="x", padx=10, pady=8)

        # Header con botón restablecer
        sliders_header = ctk.CTkFrame(sliders_frame, fg_color="transparent")
        sliders_header.grid(row=0, column=0, columnspan=3, sticky="ew", padx=8, pady=(4, 2))

        ctk.CTkLabel(
            sliders_header,
            text=t("acoustic_params_lbl"),
            font=ctk.CTkFont(weight="bold", size=12)
        ).pack(side="left")

        btn_reset_sliders = ctk.CTkButton(
            sliders_header,
            text=t("btn_defaults"),
            width=150,
            height=24,
            font=ctk.CTkFont(size=11),
            fg_color="#334155",
            hover_color="#475569",
            command=self._reset_sliders_default
        )
        btn_reset_sliders.pack(side="right")

        init_len = self.length_scale_var.get()
        init_noise = self.noise_w_var.get()
        init_pause = self.sentence_silence_var.get()

        # Length scale (velocidad)
        self.lbl_length = ctk.CTkLabel(
            sliders_frame,
            text=t("slider_length", val=init_len),
            font=ctk.CTkFont(size=12)
        )
        self.lbl_length.grid(row=1, column=0, padx=8, pady=4, sticky="w")
        self.slider_length = ctk.CTkSlider(
            sliders_frame,
            from_=0.5,
            to=2.0,
            variable=self.length_scale_var,
            command=self._on_slider_length_change
        )
        self.slider_length.grid(row=1, column=1, padx=8, pady=4, sticky="ew")
        self.lbl_length_val = ctk.CTkLabel(
            sliders_frame,
            text=f"{init_len:.2f}",
            font=ctk.CTkFont(family="Consolas", size=12, weight="bold"),
            text_color="#38bdf8",
            width=55
        )
        self.lbl_length_val.grid(row=1, column=2, padx=(4, 10), pady=4, sticky="w")

        # Noise-w (articulación)
        self.lbl_noise = ctk.CTkLabel(
            sliders_frame,
            text=t("slider_noise", val=init_noise),
            font=ctk.CTkFont(size=12)
        )
        self.lbl_noise.grid(row=2, column=0, padx=8, pady=4, sticky="w")
        self.slider_noise = ctk.CTkSlider(
            sliders_frame,
            from_=0.2,
            to=1.5,
            variable=self.noise_w_var,
            command=self._on_slider_noise_change
        )
        self.slider_noise.grid(row=2, column=1, padx=8, pady=4, sticky="ew")
        self.lbl_noise_val = ctk.CTkLabel(
            sliders_frame,
            text=f"{init_noise:.2f}",
            font=ctk.CTkFont(family="Consolas", size=12, weight="bold"),
            text_color="#38bdf8",
            width=55
        )
        self.lbl_noise_val.grid(row=2, column=2, padx=(4, 10), pady=4, sticky="w")

        # Sentence-silence (pausas)
        self.lbl_pause = ctk.CTkLabel(
            sliders_frame,
            text=t("slider_pause", val=init_pause),
            font=ctk.CTkFont(size=12)
        )
        self.lbl_pause.grid(row=3, column=0, padx=8, pady=4, sticky="w")
        self.slider_pause = ctk.CTkSlider(
            sliders_frame,
            from_=0.0,
            to=1.5,
            variable=self.sentence_silence_var,
            command=self._on_slider_pause_change
        )
        self.slider_pause.grid(row=3, column=1, padx=8, pady=4, sticky="ew")
        self.lbl_pause_val = ctk.CTkLabel(
            sliders_frame,
            text=f"{init_pause:.2f}s",
            font=ctk.CTkFont(family="Consolas", size=12, weight="bold"),
            text_color="#38bdf8",
            width=55
        )
        self.lbl_pause_val.grid(row=3, column=2, padx=(4, 10), pady=4, sticky="w")

        sliders_frame.grid_columnconfigure(1, weight=1)

        # Botonera de reproducción
        play_bar = ctk.CTkFrame(test_frame, fg_color="transparent")
        play_bar.pack(fill="x", padx=10, pady=10)

        self.btn_synth_play = ctk.CTkButton(
            play_bar,
            text=t("btn_synth_play"),
            fg_color="#0284c7",
            hover_color="#0369a1",
            font=ctk.CTkFont(size=14, weight="bold"),
            height=38,
            command=self._on_synthesize_and_play
        )
        self.btn_synth_play.pack(side="left", padx=8)

        btn_stop_audio = ctk.CTkButton(
            play_bar,
            text=t("btn_stop_audio"),
            fg_color="#475569",
            hover_color="#334155",
            height=38,
            command=self.exporter.stop_audio
        )
        btn_stop_audio.pack(side="left", padx=8)

        self.lbl_synth_status = ctk.CTkLabel(
            play_bar,
            text="",
            font=ctk.CTkFont(size=12),
            text_color="#38bdf8"
        )
        self.lbl_synth_status.pack(side="left", padx=15)

    def _on_refresh_checkpoints(self):
        voice = self.current_voice_name.get().strip()
        ckpts = self.trainer.find_all_checkpoints(voice)
        if not ckpts:
            self.ckpt_dropdown.configure(values=[t("ckpt_none_found")])
            self.ckpt_dropdown_var.set(t("ckpt_none_found"))
            self.set_status(f"No se encontraron checkpoints para '{voice}'.")
            return

        values = [f"{c.filename} ({c.version_dir}) - Época {c.epoch}" for c in reversed(ckpts)]
        self._current_ckpts = {val: c for val, c in zip(values, reversed(ckpts))}
        self.ckpt_dropdown.configure(values=values)
        self.ckpt_dropdown_var.set(values[0])
        self.set_status(f"{len(ckpts)} checkpoint(s) detectado(s).")

    def _on_browse_onnx(self):
        f = filedialog.askopenfilename(
            title="Seleccionar modelo ONNX",
            filetypes=[("Modelos ONNX", "*.onnx")]
        )
        if f:
            self.active_onnx_path.set(f)

    def _on_export_onnx(self):
        voice = self.current_voice_name.get().strip()
        selected_text = self.ckpt_dropdown_var.get()
        if not hasattr(self, "_current_ckpts") or selected_text not in self._current_ckpts:
            messagebox.showwarning(t("msg_warn"), t("msg_select_ckpt"))
            return

        ckpt_info = self._current_ckpts[selected_text]

        # Carpeta destino: raíz del proyecto o la carpeta de la voz
        target_dir = self.current_dataset_path.get().strip() or os.path.dirname(os.path.abspath(__file__))

        self.btn_export_onnx.configure(state="disabled")
        self.set_status("Exportando a ONNX en WSL2...")

        def worker():
            ok, msg, onnx_path = self.exporter.export_checkpoint_to_onnx(
                voice_name=voice,
                checkpoint_wsl_path=ckpt_info.wsl_path,
                output_win_dir=target_dir
            )
            self.after(0, lambda: self._on_export_finish(ok, msg, onnx_path))

        threading.Thread(target=worker, daemon=True).start()

    def _on_export_finish(self, ok, msg, onnx_path):
        self.btn_export_onnx.configure(state="normal")
        self.set_status(msg)
        if ok and onnx_path:
            self.active_onnx_path.set(onnx_path)
            messagebox.showinfo("Exportación Exitosa", f"Modelo ONNX generado:\n{onnx_path}")
        else:
            messagebox.showerror("Error de Exportación", msg)

    def _on_synthesize_and_play(self):
        onnx_model = self.active_onnx_path.get().strip()
        if not onnx_model or not os.path.isfile(onnx_model):
            # Intentar buscar tu_modelo.onnx existente
            alt = r"D:\Proyectos\piper-entrenamiento\tu_modelo.onnx"
            if os.path.isfile(alt):
                onnx_model = alt
                self.active_onnx_path.set(alt)
            else:
                messagebox.showerror(t("msg_error"), t("msg_select_onnx"))
                return

        text = self.entry_test_text.get("1.0", "end").strip()
        if not text:
            messagebox.showwarning(t("msg_warn"), t("msg_enter_text"))
            return

        self.lbl_synth_status.configure(text=t("synth_running"))
        self.btn_synth_play.configure(state="disabled")

        def worker():
            ok, msg, wav_path = self.exporter.synthesize_speech(
                text=text,
                onnx_model_path=onnx_model,
                length_scale=self.length_scale_var.get(),
                noise_w=self.noise_w_var.get(),
                sentence_silence=self.sentence_silence_var.get()
            )
            self.after(0, lambda: self._on_synth_finish(ok, msg, wav_path))

        threading.Thread(target=worker, daemon=True).start()

    def _on_synth_finish(self, ok, msg, wav_path):
        self.btn_synth_play.configure(state="normal")
        self.lbl_synth_status.configure(text=msg)
        if ok and wav_path:
            self.exporter.play_audio(wav_path)

    def _on_slider_length_change(self, val):
        fval = float(val)
        self.length_scale_var.set(fval)
        if hasattr(self, "lbl_length"):
            self.lbl_length.configure(text=t("slider_length", val=fval))
        if hasattr(self, "lbl_length_val"):
            self.lbl_length_val.configure(text=f"{fval:.2f}")

    def _on_slider_noise_change(self, val):
        fval = float(val)
        self.noise_w_var.set(fval)
        if hasattr(self, "lbl_noise"):
            self.lbl_noise.configure(text=t("slider_noise", val=fval))
        if hasattr(self, "lbl_noise_val"):
            self.lbl_noise_val.configure(text=f"{fval:.2f}")

    def _on_slider_pause_change(self, val):
        fval = float(val)
        self.sentence_silence_var.set(fval)
        if hasattr(self, "lbl_pause"):
            self.lbl_pause.configure(text=t("slider_pause", val=fval))
        if hasattr(self, "lbl_pause_val"):
            self.lbl_pause_val.configure(text=f"{fval:.2f}s")

    def _reset_sliders_default(self):
        self._on_slider_length_change(DEFAULT_LENGTH_SCALE)
        self.slider_length.set(DEFAULT_LENGTH_SCALE)
        self._on_slider_noise_change(DEFAULT_NOISE_W)
        self.slider_noise.set(DEFAULT_NOISE_W)
        self._on_slider_pause_change(DEFAULT_SENTENCE_SILENCE)
        self.slider_pause.set(DEFAULT_SENTENCE_SILENCE)

    def _on_open_fish_studio(self):
        """Abre la ventana dedicada a tamaño completo para el Generador por Lotes de Fish Speech 1.4."""
        if hasattr(self, "fish_window") and self.fish_window is not None and self.fish_window.winfo_exists():
            self.fish_window.deiconify()
            self.fish_window.state("zoomed")
            self.fish_window.lift()
            self.fish_window.focus_force()
        else:
            cfg = get_voice_lang(self.voice_lang_var.get())
            self.fish_window = FishBatchStudioWindow(
                self,
                initial_voice_name=self.current_voice_name.get(),
                on_dataset_ready=self._on_batch_dataset_ready,
                initial_language=cfg["qwen_lang"],
            )

    def _on_batch_dataset_ready(self, output_dir: str, voice_name: str):
        """Callback cuando se completa o carga el dataset generado por lotes."""
        if output_dir:
            self.current_dataset_path.set(output_dir)
        if voice_name:
            self.current_voice_name.set(voice_name)

        self.tabview.set(t("tab_dataset"))
        self.deiconify()
        self.lift()
        self.focus_force()

        # Validar automáticamente el dataset generado
        self._on_validate_dataset()
        self.set_status(f"Dataset de '{voice_name}' cargado y validado en Piper Studio.")

    def _update_gpu_stats(self):
        """Consulta y actualiza periódicamente el uso de la GPU (CUDA, VRAM y Temperatura)."""
        try:
            stats = self.gpu_monitor.get_stats()
            if stats["ok"]:
                pct = stats["cuda_pct"]
                vram_u = stats["vram_used_gb"]
                vram_t = stats["vram_total_gb"]
                temp = stats["temp_c"]

                # Dinámica de color según nivel de carga
                if pct < 35:
                    color = "#38bdf8"   # Cyan (reposo / carga ligera)
                    header_bg = "#0f766e"
                elif pct < 85:
                    color = "#10b981"   # Verde (activo / moderado)
                    header_bg = "#0d9488"
                else:
                    color = "#f59e0b"   # Naranja (entrenamiento a tope)
                    header_bg = "#b45309"

                if hasattr(self, "lbl_cuda_pct"):
                    self.lbl_cuda_pct.configure(text=f"{pct}%", text_color=color)
                    self.gpu_bar.set(min(max(pct / 100.0, 0.0), 1.0))
                    self.gpu_bar.configure(progress_color=color)
                    self.lbl_gpu_details.configure(
                        text=f"VRAM: {vram_u:.1f} / {vram_t:.1f} GB • {temp}°C"
                    )

                if hasattr(self, "gpu_badge"):
                    self.gpu_badge.configure(
                        text=f"CUDA: {pct}% • VRAM: {vram_u:.1f}GB",
                        fg_color=header_bg,
                        text_color="#ffffff"
                    )
        except Exception:
            pass

        # Reprogramar siguiente lectura cada 1.2 segundos
        self.after(1200, self._update_gpu_stats)

    def _on_app_close(self):
        """Cierre ordenado de la aplicación y apagado de subprocesos."""
        self._save_session_config()
        if self.fish_runner and (self.fish_runner.is_running or self.fish_runner.is_starting):
            try:
                self.fish_runner.stop_server()
            except Exception:
                pass
        self.destroy()


def main():
    app = PiperStudioApp()
    app.mainloop()


if __name__ == "__main__":
    main()
