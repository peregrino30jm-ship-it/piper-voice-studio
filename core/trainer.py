"""
Trainer Module
Gestiona el enlace simbólico, preprocesamiento y entrenamiento neuronal (Fine-Tuning)
dentro de WSL2, con detección de checkpoints, log en vivo y parada segura.
"""

import os
import re
import threading
import winsound
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

from core.wsl_bridge import (
    WSLCommandRunner,
    win_to_wsl_path,
    wsl_to_win_path,
    PIPER_TRAIN_DIR_WSL
)


@dataclass
class CheckpointInfo:
    filename: str
    epoch: int
    step: int
    wsl_path: str
    win_path: str
    version_dir: str


class PiperTrainer:
    def __init__(self, wsl_runner: Optional[WSLCommandRunner] = None):
        self.wsl = wsl_runner or WSLCommandRunner()
        self.current_training_thread: Optional[threading.Thread] = None
        self.is_training = False
        self.latest_detected_epoch: Optional[int] = None
        self.detected_error_type: Optional[str] = None
        self.detected_error_msg: Optional[str] = None
        self.was_stopped_by_user = False

    def run_preprocessing(
        self,
        voice_name: str,
        clean_dataset_win_dir: str,
        on_log: Optional[Callable[[str], None]] = None,
        on_finish: Optional[Callable[[bool, str], None]] = None,
        language: str = "es"
    ) -> threading.Thread:
        """
        Crea el enlace simbólico en WSL y ejecuta piper_train.preprocess.
        Asegura que metadata.csv esté presente en la carpeta destino.
        """
        import shutil

        # Validar y resolver la carpeta real que contiene los audios WAV
        if not os.path.isdir(clean_dataset_win_dir):
            if on_finish:
                on_finish(False, f"La carpeta de dataset no existe: {clean_dataset_win_dir}")
            return None

        wavs_in_dir = [f for f in os.listdir(clean_dataset_win_dir) if f.lower().endswith(".wav")]
        if len(wavs_in_dir) == 0:
            parent_dir = os.path.dirname(clean_dataset_win_dir)
            if os.path.isdir(parent_dir):
                parent_wavs = [f for f in os.listdir(parent_dir) if f.lower().endswith(".wav")]
                if len(parent_wavs) > 0:
                    if on_log:
                        on_log(
                            f"Aviso: '{os.path.basename(clean_dataset_win_dir)}' estaba vacía (0 audios). "
                            f"Usando automáticamente la carpeta de audios: '{parent_dir}' ({len(parent_wavs)} audios)."
                        )
                    clean_dataset_win_dir = parent_dir
                else:
                    if on_finish:
                        on_finish(False, "No se encontraron archivos .wav en la carpeta ni en su directorio superior.")
                    return None
            else:
                if on_finish:
                    on_finish(False, "No se encontraron archivos .wav en la carpeta seleccionada.")
                return None

        # Asegurar metadata.csv en la carpeta resuelta de audios
        target_meta = os.path.join(clean_dataset_win_dir, "metadata.csv")
        if not os.path.isfile(target_meta):
            parent_meta = os.path.join(os.path.dirname(clean_dataset_win_dir), "metadata.csv")
            if os.path.isfile(parent_meta):
                try:
                    shutil.copy2(parent_meta, target_meta)
                    if on_log:
                        on_log(f"metadata.csv copiado automáticamente a '{clean_dataset_win_dir}'.")
                except Exception as e:
                    if on_log:
                        on_log(f"Aviso: no se pudo copiar metadata.csv: {e}")

        wsl_dataset_path = win_to_wsl_path(clean_dataset_win_dir)
        symlink_name = f"dataset_{voice_name}"
        output_dir = f"dataset_{voice_name}_procesado"

        # Asegurar NumPy < 2 antes de arrancar entrenamiento (evita error np.Inf)
        code_np, out_np, _ = self.wsl.run_command_sync("python3 -c 'import numpy as np; print(np.__version__)'", with_env=True)
        if code_np == 0 and out_np.strip():
            try:
                if int(out_np.strip().split(".")[0]) >= 2:
                    if on_log:
                        on_log("Ajustando NumPy a versión compatible (< 2.0)...")
                    self.wsl.run_command_sync("pip install 'numpy<2'", with_env=True)
            except Exception:
                pass

        cmd = (
            f"ln -sfn '{wsl_dataset_path}' '{symlink_name}' && "
            f"python3 -m piper_train.preprocess "
            f"--language {language} "
            f"--input-dir '{symlink_name}' "
            f"--output-dir '{output_dir}' "
            f"--dataset-format ljspeech "
            f"--single-speaker "
            f"--sample-rate 22050"
        )

        if on_log:
            on_log(f"Iniciando preprocesamiento para la voz '{voice_name}'...")
            on_log(f"Enlace simbólico: {symlink_name} -> {wsl_dataset_path}")

        def handle_finish(ret_code: int):
            success = (ret_code == 0)
            msg = "Preprocesamiento finalizado con éxito." if success else f"Error en preprocesamiento (código {ret_code})."
            if on_log:
                on_log(msg)
            if on_finish:
                on_finish(success, msg)

        return self.wsl.run_command_stream(
            cmd,
            on_stdout_line=on_log,
            on_stderr_line=on_log,
            on_finish=handle_finish,
            with_env=True
        )

    def find_all_checkpoints(self, voice_name: str) -> List[CheckpointInfo]:
        """
        Busca todos los checkpoints guardados para la voz en su carpeta procesada.
        """
        output_dir = f"{PIPER_TRAIN_DIR_WSL}/dataset_{voice_name}_procesado"
        checkpoints: List[CheckpointInfo] = []

        # Listar vía comando WSL
        cmd = f"find '{output_dir}/lightning_logs' -name '*.ckpt' 2>/dev/null | sort"
        code, out, _ = self.wsl.run_command_sync(cmd, with_env=False)
        if code != 0 or not out.strip():
            return checkpoints

        for line in out.strip().splitlines():
            line = line.strip()
            if not line:
                continue
            fname = os.path.basename(line)
            # Ej: epoch=10149-step=1764700.ckpt
            match = re.match(r"epoch=(\d+)-step=(\d+)\.ckpt", fname)
            if match:
                epoch = int(match.group(1))
                step = int(match.group(2))
                win_path = wsl_to_win_path(line)
                version_dir = os.path.basename(os.path.dirname(os.path.dirname(line)))
                checkpoints.append(CheckpointInfo(
                    filename=fname,
                    epoch=epoch,
                    step=step,
                    wsl_path=line,
                    win_path=win_path,
                    version_dir=version_dir
                ))

        # Ordenar por época ascendente
        checkpoints.sort(key=lambda c: (c.epoch, c.step))
        return checkpoints

    def get_latest_checkpoint(self, voice_name: str) -> Optional[CheckpointInfo]:
        """Obtiene el checkpoint más reciente de la voz."""
        ckpts = self.find_all_checkpoints(voice_name)
        return ckpts[-1] if ckpts else None

    def start_training(
        self,
        voice_name: str,
        max_epochs: int = 16000,
        batch_size: int = 8,
        resume_checkpoint: Optional[str] = None,
        on_log: Optional[Callable[[str], None]] = None,
        on_epoch_update: Optional[Callable[[int], None]] = None,
        on_finish: Optional[Callable[[bool, str], None]] = None,
        base_ckpt_name: str = "modelo_base.ckpt"
    ) -> threading.Thread:
        """
        Inicia o reanuda el entrenamiento neuronal de Fine-Tuning.
        """
        output_dir = f"dataset_{voice_name}_procesado"
        
        # Determinar checkpoint de arranque
        ckpt_to_use = resume_checkpoint
        if not ckpt_to_use:
            latest = self.get_latest_checkpoint(voice_name)
            if latest:
                ckpt_to_use = latest.wsl_path
                if on_log:
                    on_log(f"Reanudando automáticamente desde el último checkpoint: {latest.filename}")
            else:
                ckpt_to_use = base_ckpt_name
                if on_log:
                    on_log(f"Iniciando entrenamiento desde '{base_ckpt_name}'.")

        # Asegurar NumPy < 2 antes de arrancar entrenamiento (evita error np.Inf)
        code_np, out_np, _ = self.wsl.run_command_sync("python3 -c 'import numpy as np; print(np.__version__)'", with_env=True)
        if code_np == 0 and out_np.strip():
            try:
                if int(out_np.strip().split(".")[0]) >= 2:
                    if on_log:
                        on_log("Ajustando NumPy a versión compatible (< 2.0)...")
                    self.wsl.run_command_sync("pip install 'numpy<2'", with_env=True)
            except Exception:
                pass

        cmd = (
            f"python3 -m piper_train "
            f"--dataset-dir '{output_dir}' "
            f"--accelerator gpu "
            f"--devices 1 "
            f"--batch-size {batch_size} "
            f"--validation-split 0.0 "
            f"--num-test-examples 0 "
            f"--max_epochs {max_epochs} "
            f"--resume_from_checkpoint '{ckpt_to_use}' "
            f"--checkpoint-epochs 50 "
            f"--precision 32"
        )

        self.is_training = True
        self.latest_detected_epoch = None
        self.detected_error_type = None
        self.detected_error_msg = None
        self.was_stopped_by_user = False

        def log_parser(line: str):
            if on_log:
                on_log(line)
            # Detectar checkpoints o épocas
            # Ej: open file: .../epoch=10149-step=1764700.ckpt
            match = re.search(r"epoch=(\d+)-step=(\d+)\.ckpt", line)
            if match:
                ep = int(match.group(1))
                self.latest_detected_epoch = ep
                if on_epoch_update:
                    on_epoch_update(ep)

            # Detección inteligente de fallos de hardware o entorno
            lower = line.lower()
            if "cuda error: unknown error" in lower or "cudaerrorunknown" in lower or "cuda kernel errors might be asynchronously reported" in lower:
                self.detected_error_type = "CUDA_DESYNC"
                self.detected_error_msg = line
            elif "cuda out of memory" in lower or "outofmemoryerror" in lower:
                self.detected_error_type = "CUDA_OOM"
                self.detected_error_msg = line
            elif "runtimeerror: cuda error" in lower:
                if not self.detected_error_type:
                    self.detected_error_type = "CUDA_ERROR"
                    self.detected_error_msg = line

        def handle_finish(ret_code: int):
            self.is_training = False
            success = (ret_code == 0)
            
            # Emitir sonido en Windows
            try:
                if success:
                    from core.sound_notifier import play_victory_fanfare
                    play_victory_fanfare()
                else:
                    winsound.MessageBeep(winsound.MB_ICONEXCLAMATION)
            except Exception:
                pass

            if success:
                msg = "Entrenamiento completado."
            elif self.was_stopped_by_user:
                msg = "Entrenamiento detenido de forma segura por el usuario."
            elif self.detected_error_type == "CUDA_DESYNC":
                msg = "Interrupción de GPU detectada: Desincronización de CUDA en WSL2 (habitual tras suspensión del equipo)."
            elif self.detected_error_type == "CUDA_OOM":
                msg = "Memoria VRAM insuficiente (CUDA Out Of Memory). Se recomienda reducir el Batch Size."
            else:
                msg = f"Entrenamiento finalizado o detenido (código {ret_code})."

            if on_log:
                on_log(msg)
            if on_finish:
                try:
                    on_finish(success, msg, self.detected_error_type, self.latest_detected_epoch)
                except TypeError:
                    on_finish(success, msg)

        self.current_training_thread = self.wsl.run_command_stream(
            cmd,
            on_stdout_line=log_parser,
            on_stderr_line=log_parser,
            on_finish=handle_finish,
            with_env=True
        )
        return self.current_training_thread

    def stop_training(self) -> Tuple[bool, str]:
        """Detiene el entrenamiento de manera segura (Ctrl+C en WSL)."""
        self.was_stopped_by_user = True
        return self.wsl.stop_training_gracefully()

    def auto_recover_gpu(self) -> Tuple[bool, str]:
        """
        Reinicia el subsistema WSL2 y controlador de GPU
        para solucionar desincronizaciones de CUDA provocadas por suspensión de Windows.
        """
        return self.wsl.restart_wsl()
