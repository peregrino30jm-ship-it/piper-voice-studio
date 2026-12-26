"""
Dataset Validator Module
Valida de forma estricta los 300 audios y el archivo metadata.csv
según las especificaciones del manual de entrenamiento de Piper TTS.
"""

import os
import re
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Optional


TARGET_AUDIO_COUNT = 300


@dataclass
class ValidationReport:
    is_valid: bool = False
    total_audios: int = 0
    total_metadata_rows: int = 0
    voice_name_guess: str = "nueva_voz"
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    preview_rows: List[Tuple[str, str]] = field(default_factory=list)
    audio_files: List[str] = field(default_factory=list)

    def summary(self) -> str:
        status = "CORRECTO" if self.is_valid else "ERROR / NO VÁLIDO"
        lines = [
            f"=== Diagnóstico de Dataset: {status} ===",
            f"• Audios WAV encontrados: {self.total_audios} / {TARGET_AUDIO_COUNT}",
            f"• Filas válidas en metadata: {self.total_metadata_rows} / {TARGET_AUDIO_COUNT}",
            f"• Nombre inferido de la voz: {self.voice_name_guess}",
        ]
        if self.errors:
            lines.append(f"\n[ERRORES CRÍTICOS - {len(self.errors)}]:")
            for err in self.errors[:15]:
                lines.append(f"  - {err}")
            if len(self.errors) > 15:
                lines.append(f"  ... y {len(self.errors) - 15} errores más.")

        if self.warnings:
            lines.append(f"\n[ADVERTENCIAS - {len(self.warnings)}]:")
            for warn in self.warnings[:10]:
                lines.append(f"  - {warn}")

        return "\n".join(lines)


def validate_dataset(directory_path: str, metadata_filename: str = "metadata.csv") -> ValidationReport:
    """
    Ejecuta la validación exhaustiva de la carpeta con los 300 audios y el archivo de metadata.
    """
    report = ValidationReport()

    if not os.path.exists(directory_path):
        report.errors.append(f"El directorio no existe: {directory_path}")
        return report

    if not os.path.isdir(directory_path):
        report.errors.append(f"La ruta no es una carpeta: {directory_path}")
        return report

    # 1. Buscar metadata.csv
    metadata_path = os.path.join(directory_path, metadata_filename)
    if not os.path.isfile(metadata_path):
        # Intentar buscar metadata.txt si no existe .csv
        alt_meta = os.path.join(directory_path, "metadata.txt")
        if os.path.isfile(alt_meta):
            metadata_path = alt_meta
        else:
            report.errors.append(f"No se encontró el archivo '{metadata_filename}' en la carpeta.")
            return report

    # 2. Leer y validar metadata.csv
    try:
        with open(metadata_path, "r", encoding="utf-8") as f:
            lines = [line.strip() for line in f.readlines() if line.strip()]
    except UnicodeDecodeError:
        try:
            with open(metadata_path, "r", encoding="utf-8-sig") as f:
                lines = [line.strip() for line in f.readlines() if line.strip()]
            report.warnings.append("El archivo metadata.csv contiene marca de orden de bytes (BOM). Se recomienda UTF-8 puro.")
        except Exception as e:
            report.errors.append(f"Error de codificación en metadata.csv: debe ser UTF-8. Detalle: {str(e)}")
            return report
    except Exception as e:
        report.errors.append(f"Error al abrir {metadata_filename}: {str(e)}")
        return report

    report.total_metadata_rows = len(lines)
    metadata_entries: Dict[str, str] = {}
    csv_format_errors = 0

    for idx, line in enumerate(lines, start=1):
        if "|" not in line:
            if csv_format_errors < 5:
                report.errors.append(f"Línea {idx}: formato incorrecto (falta el separador '|'): '{line[:40]}...'")
            csv_format_errors += 1
            continue

        parts = line.split("|", 1)
        audio_name = parts[0].strip()
        text = parts[1].strip()

        if not audio_name.lower().endswith(".wav"):
            report.errors.append(f"Línea {idx}: '{audio_name}' no tiene extensión .wav")

        if not text:
            report.errors.append(f"Línea {idx}: texto vacío para '{audio_name}'")

        if (text.startswith('"') and text.endswith('"')) or (text.startswith("'") and text.endswith("'")):
            report.warnings.append(f"Línea {idx}: El texto tiene comillas. La guía pide sin comillas: {audio_name}")

        if audio_name in metadata_entries:
            report.errors.append(f"Línea {idx}: Audio duplicado en metadata: '{audio_name}'")
        else:
            metadata_entries[audio_name] = text

        if len(report.preview_rows) < 5:
            report.preview_rows.append((audio_name, text))

    if csv_format_errors > 5:
        report.errors.append(f"Total de líneas con formato inválido en metadata: {csv_format_errors}")

    # 3. Comprobar archivos WAV en la carpeta
    all_files = os.listdir(directory_path)
    wav_files = [f for f in all_files if f.lower().endswith(".wav") and not f.startswith(".")]
    report.total_audios = len(wav_files)
    report.audio_files = sorted(wav_files)

    # Inferencia del nombre de la voz
    if wav_files:
        first_wav = wav_files[0]
        # Ej: chiquito_001.wav -> chiquito
        name_match = re.match(r"^([a-zA-Z0-9_\-]+?)[_\-\d]+.*\.wav$", first_wav, re.IGNORECASE)
        if name_match:
            report.voice_name_guess = name_match.group(1).lower().strip("_-")
        else:
            report.voice_name_guess = os.path.splitext(first_wav)[0].lower()

    # 4. Verificación de conteo
    metadata_count_matches = (report.total_metadata_rows == TARGET_AUDIO_COUNT)
    wav_count_matches = (report.total_audios == TARGET_AUDIO_COUNT)

    if not metadata_count_matches:
        report.errors.append(
            f"El archivo metadata.csv debe tener exactamente {TARGET_AUDIO_COUNT} filas. Contiene {report.total_metadata_rows}."
        )

    # 5. Correspondencia biyectiva entre audios y metadata
    wav_set = set(wav_files)
    meta_set = set(metadata_entries.keys())

    missing_in_disk = meta_set - wav_set
    if missing_in_disk:
        report.errors.append(
            f"{len(missing_in_disk)} audios listados en metadata.csv NO existen en la carpeta "
            f"(Ej: {list(missing_in_disk)[:3]})"
        )

    extra_on_disk = wav_set - meta_set
    if extra_on_disk:
        # Si metadata tiene los 300 correctos pero hay archivos de referencia extra en la carpeta:
        if metadata_count_matches and len(missing_in_disk) == 0:
            report.warnings.append(
                f"Hay {len(extra_on_disk)} archivo(s) .wav extra en la carpeta que no están en metadata.csv "
                f"(Ej: {list(extra_on_disk)[:3]}). Serán ignorados durante el entrenamiento."
            )
        else:
            report.errors.append(
                f"{len(extra_on_disk)} audios en disco NO están listados en metadata.csv "
                f"(Ej: {list(extra_on_disk)[:3]})"
            )

    if not wav_count_matches and not (metadata_count_matches and len(missing_in_disk) == 0):
        report.errors.append(
            f"Se requieren exactamente {TARGET_AUDIO_COUNT} audios WAV. Se encontraron {report.total_audios}."
        )

    # Inferencia del nombre de la voz basada en los audios de metadata
    valid_audios = [w for w in metadata_entries.keys() if w.lower().endswith(".wav")]
    if valid_audios:
        first_valid = sorted(valid_audios)[0]
        name_match = re.match(r"^([a-zA-Z0-9_\-]+?)[_\-\d]+.*\.wav$", first_valid, re.IGNORECASE)
        if name_match:
            report.voice_name_guess = name_match.group(1).lower().strip("_-")
        else:
            report.voice_name_guess = os.path.splitext(first_valid)[0].lower()

    # 6. Comprobar secuencialidad (001 a 300) si sigue el patrón estándar
    num_matches = []
    for w in sorted(wav_files):
        m = re.search(r"(\d+)\.wav$", w, re.IGNORECASE)
        if m:
            num_matches.append(int(m.group(1)))

    if len(num_matches) == report.total_audios and report.total_audios == TARGET_AUDIO_COUNT:
        expected = list(range(1, TARGET_AUDIO_COUNT + 1))
        if num_matches != expected:
            missing_nums = set(expected) - set(num_matches)
            if missing_nums:
                report.warnings.append(
                    f"La numeración de audios no es continua del 1 al {TARGET_AUDIO_COUNT}. "
                    f"Números faltantes: {sorted(list(missing_nums))[:10]}"
                )

    report.is_valid = (len(report.errors) == 0)
    return report
