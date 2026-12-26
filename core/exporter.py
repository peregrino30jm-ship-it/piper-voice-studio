"""
Exporter & Testing Module
Exporta checkpoints de PyTorch (.ckpt) a formato ejecutable ONNX
y permite realizar pruebas de síntesis de voz inmediatas con Piper.
"""

import os
import shutil
import subprocess
import winsound
from typing import Callable, Optional, Tuple

from core.wsl_bridge import (
    WSLCommandRunner,
    win_to_wsl_path,
    wsl_to_win_path,
    PIPER_TRAIN_DIR_WSL
)


DEFAULT_LENGTH_SCALE = 1.20
DEFAULT_NOISE_W = 0.95
DEFAULT_SENTENCE_SILENCE = 0.35


class PiperExporter:
    def __init__(self, wsl_runner: Optional[WSLCommandRunner] = None):
        self.wsl = wsl_runner or WSLCommandRunner()
        self.project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.piper_exe = os.path.join(self.project_root, "piper_bin", "piper.exe")
        self.espeak_data = os.path.join(self.project_root, "piper_bin", "espeak-ng-data")

    def export_checkpoint_to_onnx(
        self,
        voice_name: str,
        checkpoint_wsl_path: str,
        output_win_dir: str,
        output_name: Optional[str] = None,
        on_log: Optional[Callable[[str], None]] = None
    ) -> Tuple[bool, str, Optional[str]]:
        """
        Exporta el checkpoint a ONNX en WSL y lo deposita en la carpeta de Windows especificada.
        Devuelve (éxito, mensaje, ruta_onnx_windows).
        """
        model_name = output_name or f"voz_{voice_name}.onnx"
        if not model_name.lower().endswith(".onnx"):
            model_name += ".onnx"

        wsl_dest_dir = win_to_wsl_path(output_win_dir)
        wsl_output_onnx = f"{wsl_dest_dir}/{model_name}"
        wsl_output_json = f"{wsl_dest_dir}/{model_name}.json"
        config_src = f"{PIPER_TRAIN_DIR_WSL}/dataset_{voice_name}_procesado/config.json"

        # Asegurar compatibilidad de ONNX con NumPy < 2 antes de exportar
        self.wsl.run_command_sync("python3 -c 'import onnx' 2>/dev/null || pip install 'onnx<1.16.0' 'numpy<2'", with_env=True)

        cmd = (
            f"python3 -m piper_train.export_onnx "
            f"'{checkpoint_wsl_path}' '{wsl_output_onnx}' && "
            f"cp '{config_src}' '{wsl_output_json}'"
        )

        if on_log:
            on_log(f"Exportando checkpoint a ONNX: {os.path.basename(checkpoint_wsl_path)} -> {model_name}")

        code, out, err = self.wsl.run_command_sync(cmd, with_env=True)
        if code != 0:
            err_msg = f"Error al exportar ONNX: {err or out}"
            if on_log:
                on_log(err_msg)
            return False, err_msg, None

        win_onnx_path = os.path.join(output_win_dir, model_name)
        if os.path.isfile(win_onnx_path):
            msg = f"Modelo ONNX generado con éxito: {win_onnx_path}"
            if on_log:
                on_log(msg)
            return True, msg, win_onnx_path
        else:
            return False, f"El comando terminó pero no se encontró el archivo: {win_onnx_path}", None

    def synthesize_speech(
        self,
        text: str,
        onnx_model_path: str,
        output_wav_path: Optional[str] = None,
        length_scale: float = DEFAULT_LENGTH_SCALE,
        noise_w: float = DEFAULT_NOISE_W,
        sentence_silence: float = DEFAULT_SENTENCE_SILENCE,
        on_log: Optional[Callable[[str], None]] = None
    ) -> Tuple[bool, str, Optional[str]]:
        """
        Sintetiza texto a voz usando el binario de Piper en Windows con los parámetros calibrados.
        Devuelve (éxito, mensaje, ruta_wav_generado).
        """
        if not text.strip():
            return False, "El texto a sintetizar no puede estar vacío.", None

        if not os.path.isfile(onnx_model_path):
            return False, f"No se encontró el modelo ONNX: {onnx_model_path}", None

        target_wav = output_wav_path or os.path.join(self.project_root, "piper_bin", "temp_prueba.wav")

        # Comprobar piper.exe nativo
        if os.path.isfile(self.piper_exe):
            cmd = [
                self.piper_exe,
                "--model", onnx_model_path,
                "--output_file", target_wav,
                "--length_scale", str(length_scale),
                "--noise_w", str(noise_w),
                "--sentence_silence", str(sentence_silence),
            ]
            if os.path.isdir(self.espeak_data):
                cmd.extend(["--espeak_data", self.espeak_data])

            try:
                proc = subprocess.run(
                    cmd,
                    input=text,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
                )

                if proc.returncode == 0 and os.path.isfile(target_wav):
                    if on_log:
                        on_log(f"Audio generado con éxito: {target_wav}")
                    return True, "Audio generado correctamente.", target_wav
                else:
                    return False, f"Error en piper.exe: {proc.stderr}", None
            except Exception as e:
                return False, f"Excepción al ejecutar piper: {str(e)}", None

        # Fallback vía WSL si no estuviera piper_bin
        wsl_model = win_to_wsl_path(onnx_model_path)
        wsl_out = win_to_wsl_path(target_wav)
        safe_text = text.replace("'", "'\"'\"'")
        wsl_cmd = (
            f"echo '{safe_text}' | piper "
            f"--model '{wsl_model}' "
            f"--length-scale {length_scale} "
            f"--noise-w {noise_w} "
            f"--sentence-silence {sentence_silence} "
            f"--output_file '{wsl_out}'"
        )
        code, out, err = self.wsl.run_command_sync(wsl_cmd, with_env=True)
        if code == 0 and os.path.isfile(target_wav):
            return True, "Audio generado mediante WSL.", target_wav
        return False, f"Error generando audio: {err or out}", None

    @staticmethod
    def play_audio(wav_path: str):
        """Reproduce un archivo WAV en Windows de forma asíncrona."""
        if os.path.isfile(wav_path):
            winsound.PlaySound(wav_path, winsound.SND_FILENAME | winsound.SND_ASYNC)

    @staticmethod
    def stop_audio():
        """Detiene la reproducción de cualquier audio activo."""
        winsound.PlaySound(None, 0)
