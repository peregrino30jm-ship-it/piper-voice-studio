"""
Audio Cleaner Module
Elimina silencios iniciales y finales y normaliza audios a WAV PCM 16-bit Mono 22050 Hz
utilizando FFmpeg según las especificaciones del manual.
"""

import os
import shutil
import subprocess
import threading
from typing import Callable, List, Optional, Tuple


FILTER_SILENCE_REMOVE = (
    "silenceremove=start_periods=1:start_silence=0.1:start_threshold=-40dB,"
    "areverse,"
    "silenceremove=start_periods=1:start_silence=0.1:start_threshold=-40dB,"
    "areverse"
)


def find_ffmpeg_executable() -> Optional[str]:
    """Busca ffmpeg.exe en el directorio del proyecto, directorios vecinos o PATH."""
    current_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    candidates = [
        os.path.join(current_dir, "ffmpeg.exe"),
        os.path.join(os.getcwd(), "ffmpeg.exe"),
        r"D:\Proyectos\Clonacion voz\ffmpeg.exe",
        r"D:\Proyectos\Eskandalo system\ffmpeg.exe",
        r"D:\Proyectos\calidad videos\ffmpeg.exe",
    ]
    for c in candidates:
        if os.path.isfile(c):
            return c

    in_path = shutil.which("ffmpeg") or shutil.which("ffmpeg.exe")
    if in_path:
        return in_path

    return None


def _load_metadata_audio_names(input_dir: str) -> Optional[set]:
    """Lee metadata.csv (o metadata.txt) y devuelve el conjunto de archivos .wav incluidos en el dataset."""
    for meta_name in ("metadata.csv", "metadata.txt"):
        meta_path = os.path.join(input_dir, meta_name)
        if os.path.isfile(meta_path):
            for enc in ("utf-8", "utf-8-sig", "latin-1"):
                try:
                    with open(meta_path, "r", encoding=enc) as f:
                        names = set()
                        for line in f:
                            line = line.strip()
                            if "|" in line:
                                fname = line.split("|", 1)[0].strip()
                                if fname.lower().endswith(".wav"):
                                    names.add(fname)
                        return names
                except UnicodeDecodeError:
                    continue
                except Exception:
                    break
    return None


class AudioCleaner:
    def __init__(self, ffmpeg_path: Optional[str] = None):
        self.ffmpeg_path = ffmpeg_path or find_ffmpeg_executable()
        self._cancel_requested = False

    def cancel(self):
        self._cancel_requested = True

    def process_dataset(
        self,
        input_dir: str,
        output_dir: Optional[str] = None,
        audio_list: Optional[List[str]] = None,
        on_progress: Optional[Callable[[int, int, str], None]] = None,
        on_log: Optional[Callable[[str], None]] = None,
    ) -> Tuple[bool, str]:
        """
        Limpia los silencios y convierte los audios a 22050Hz Mono PCM 16-bit.
        Copia también el archivo metadata.csv a la carpeta de salida.
        """
        self._cancel_requested = False

        if not self.ffmpeg_path or not os.path.isfile(self.ffmpeg_path):
            return False, f"No se encontró 'ffmpeg.exe'. Por favor coloca ffmpeg.exe en la raíz del proyecto."

        if not os.path.isdir(input_dir):
            return False, f"Directorio de entrada no válido: {input_dir}"

        target_out = output_dir or os.path.join(input_dir, "limpios")
        os.makedirs(target_out, exist_ok=True)

        # Si no se pasó lista explícita, buscar los .wav del dataset (excluyendo audios de referencia o fuera de metadata)
        if not audio_list:
            all_wavs = sorted([f for f in os.listdir(input_dir) if f.lower().endswith(".wav")])
            meta_names = _load_metadata_audio_names(input_dir)
            if meta_names is not None:
                audio_list = [f for f in all_wavs if f in meta_names]
                skipped = [f for f in all_wavs if f not in meta_names]
            else:
                audio_list = [f for f in all_wavs if "referencia" not in f.lower()]
                skipped = [f for f in all_wavs if "referencia" in f.lower()]

            if skipped and on_log:
                on_log(f"Omitidos {len(skipped)} audio(s) fuera del dataset/referencia: {', '.join(skipped[:5])}")

        total = len(audio_list)
        if total == 0:
            return False, "No hay archivos WAV para procesar."

        if on_log:
            on_log(f"Iniciando limpieza de {total} audios con FFmpeg...")
            on_log(f"Carpeta destino: {target_out}")

        processed_count = 0
        error_count = 0

        for idx, filename in enumerate(audio_list, start=1):
            if self._cancel_requested:
                if on_log:
                    on_log("Proceso de limpieza cancelado por el usuario.")
                return False, f"Limpieza cancelada ({processed_count}/{total} completados)."

            in_file = os.path.join(input_dir, filename)
            out_file = os.path.join(target_out, filename)

            cmd = [
                self.ffmpeg_path,
                "-y",
                "-i", in_file,
                "-af", FILTER_SILENCE_REMOVE,
                "-ar", "22050",
                "-ac", "1",
                "-c:a", "pcm_s16le",
                out_file
            ]

            try:
                proc = subprocess.run(
                    cmd,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
                )

                if proc.returncode == 0:
                    processed_count += 1
                else:
                    error_count += 1
                    if on_log:
                        on_log(f"Error procesando '{filename}': {proc.stderr[:100]}")
            except Exception as e:
                error_count += 1
                if on_log:
                    on_log(f"Excepción en '{filename}': {str(e)}")

            if on_progress:
                on_progress(idx, total, filename)

        # Copiar metadata.csv a la carpeta limpios si existe
        meta_src = os.path.join(input_dir, "metadata.csv")
        if os.path.isfile(meta_src):
            meta_dst = os.path.join(target_out, "metadata.csv")
            try:
                shutil.copy2(meta_src, meta_dst)
                if on_log:
                    on_log(f"Archivo metadata.csv copiado a {target_out}")
            except Exception as e:
                if on_log:
                    on_log(f"Aviso: no se pudo copiar metadata.csv a {target_out}: {str(e)}")

        msg = f"Limpieza completada: {processed_count} audios procesados correctamente"
        if error_count > 0:
            msg += f", {error_count} con error."
        else:
            msg += "."

        return (error_count == 0), msg
