"""
Qwen3-TTS - Generador Autónomo de Datasets por Lotes
Genera automáticamente N audios a partir de un audio de referencia y una lista de frases,
guardando cada archivo con formato {voice_name}_{i:03d}.wav y creando/actualizando metadata.csv.
"""

import argparse
import os
import sys
import time
from pathlib import Path

QWEN_ROOT = Path(__file__).resolve().parent
HF_CACHE = QWEN_ROOT / "checkpoints"
HF_CACHE.mkdir(parents=True, exist_ok=True)
os.environ["HF_HOME"] = str(HF_CACHE)
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel


def parse_args():
    parser = argparse.ArgumentParser(description="Qwen3-TTS Batch Dataset Generator")
    parser.add_argument("--ref-audio", type=str, required=True, help="Ruta al audio WAV de referencia")
    parser.add_argument("--ref-text", type=str, default="", help="Texto del audio de referencia")
    parser.add_argument("--lines-file", type=str, required=True, help="Archivo TXT con las frases (una por línea)")
    parser.add_argument("--output-dir", type=str, required=True, help="Carpeta de salida para los audios y metadata.csv")
    parser.add_argument("--voice-name", type=str, default="voz", help="Prefijo para los nombres de los audios")
    parser.add_argument(
        "--model-id",
        type=str,
        default="Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        help="ID del modelo Qwen3-TTS en Hugging Face",
    )
    parser.add_argument("--language", type=str, default="Spanish", help="Idioma de síntesis")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.8)
    parser.add_argument("--repetition-penalty", type=float, default=1.05)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--overwrite", action="store_true", help="Sobreescribir audios y metadata existentes")
    return parser.parse_args()


def main():
    args = parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = output_dir / "metadata.csv"

    if not os.path.isfile(args.lines_file):
        print(f"ERROR|No se encontró el archivo de frases: {args.lines_file}", flush=True)
        sys.exit(1)

    with open(args.lines_file, "r", encoding="utf-8-sig") as f:
        lines = [line.strip() for line in f.readlines() if line.strip()]

    total_lines = len(lines)
    if total_lines == 0:
        print("ERROR|El archivo de frases está vacío.", flush=True)
        sys.exit(1)

    if not os.path.isfile(args.ref_audio):
        print(f"ERROR|No se encontró el archivo de referencia: {args.ref_audio}", flush=True)
        sys.exit(1)

    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        print("WARN|CUDA no disponible, usando CPU (será más lento).", flush=True)
        device = "cpu"
        dtype = torch.float32
    else:
        dtype = torch.bfloat16

    print(f"STATUS|Cargando {args.model_id} en {device.upper()} (sdpa)...", flush=True)
    try:
        model = Qwen3TTSModel.from_pretrained(
            args.model_id,
            device_map=device,
            dtype=dtype,
            attn_implementation="sdpa",
        )
    except Exception as e:
        print(f"ERROR|Error al cargar el modelo Qwen3-TTS: {str(e)}", flush=True)
        sys.exit(1)

    print("STATUS|Extrayendo perfil de voz del audio de referencia...", flush=True)
    try:
        ref_text_clean = (args.ref_text or "").strip()
        with torch.inference_mode():
            voice_prompt = model.create_voice_clone_prompt(
                ref_audio=str(args.ref_audio),
                ref_text=ref_text_clean,
                x_vector_only_mode=(len(ref_text_clean) == 0),
            )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception as e:
        print(f"ERROR|Error al codificar el audio de referencia: {str(e)}", flush=True)
        sys.exit(1)

    existing_audios = set()
    if args.overwrite:
        if metadata_path.exists():
            try:
                metadata_path.unlink()
            except Exception:
                pass
    elif metadata_path.exists():
        try:
            with open(metadata_path, "r", encoding="utf-8") as mf:
                for line in mf:
                    parts = line.strip().split("|")
                    if parts:
                        existing_audios.add(parts[0])
        except Exception:
            pass

    print(f"READY|Modelo {args.model_id} cargado. Iniciando lote de {total_lines} frases.", flush=True)

    start_batch_time = time.time()

    with open(metadata_path, "a", encoding="utf-8") as meta_file:
        for idx, text in enumerate(lines, start=1):
            audio_filename = f"{args.voice_name}_{idx:03d}.wav"
            audio_out_path = output_dir / audio_filename

            if not args.overwrite and audio_out_path.exists() and audio_out_path.stat().st_size > 1000:
                if audio_filename not in existing_audios:
                    meta_file.write(f"{audio_filename}|{text}\n")
                    meta_file.flush()
                    existing_audios.add(audio_filename)
                elapsed = time.time() - start_batch_time
                print(f"PROGRESS|{idx}|{total_lines}|{audio_filename}|SALTADO (ya existe)|{elapsed:.1f}", flush=True)
                continue

            item_start = time.time()
            try:
                with torch.inference_mode():
                    wavs, sr = model.generate_voice_clone(
                        text=text,
                        language=args.language,
                        voice_clone_prompt=voice_prompt,
                        temperature=args.temperature,
                        top_p=args.top_p,
                        repetition_penalty=args.repetition_penalty,
                    )
                sf.write(str(audio_out_path), wavs[0], sr)

                meta_file.write(f"{audio_filename}|{text}\n")
                meta_file.flush()
                existing_audios.add(audio_filename)

                item_time = time.time() - item_start
                total_elapsed = time.time() - start_batch_time
                print(f"PROGRESS|{idx}|{total_lines}|{audio_filename}|{item_time:.2f}s|{total_elapsed:.1f}", flush=True)
            except Exception as e:
                print(f"WARN|Error en frase {idx} ({text[:30]}...): {e}", flush=True)

    total_time = time.time() - start_batch_time
    print(f"SUCCESS|Lote completado: {total_lines} frases procesadas en {total_time:.1f} segundos.|{str(output_dir)}", flush=True)


if __name__ == "__main__":
    main()
