"""
Sound Notifier Module - Eskandalo System
Genera y reproduce una fanfarria de victoria (estilo ganador / llegada a meta)
al finalizar con éxito la generación de los 300 audios o el entrenamiento en Piper.
"""

import math
import os
import struct
import tempfile
import wave
import winsound
from pathlib import Path

_FANFARE_PATH = Path(tempfile.gettempdir()) / "piper_studio_victory_fanfare.wav"


def _synth_note(freq: float, duration: float, sr: int = 44100, gain: float = 0.35) -> list:
    """Sintetiza una nota con armónicos suaves y envolvente ADSR rápida."""
    n_samples = int(sr * duration)
    attack = max(1, int(sr * 0.012))
    release = max(1, int(sr * min(0.18, duration * 0.45)))
    samples = [0.0] * n_samples
    for i in range(n_samples):
        t = i / sr
        env = 1.0
        if i < attack:
            env = i / attack
        elif i > n_samples - release:
            env = max(0.0, (n_samples - i) / release)
        # Timbre cálido tipo trompeta/campana brillante
        val = (
            1.00 * math.sin(2.0 * math.pi * freq * t)
            + 0.45 * math.sin(2.0 * math.pi * (freq * 2.0) * t)
            + 0.20 * math.sin(2.0 * math.pi * (freq * 3.0) * t)
            + 0.08 * math.sin(2.0 * math.pi * (freq * 4.0) * t)
        ) / 1.73
        samples[i] = val * env * gain
    return samples


def _ensure_fanfare_wav() -> str:
    """Crea el WAV de la fanfarria en temp si no existe aún."""
    if _FANFARE_PATH.is_file() and _FANFARE_PATH.stat().st_size > 1000:
        return str(_FANFARE_PATH)

    sr = 44100
    # Arpegio ganador: Do5 - Mi5 - Sol5 - Do6, Sol5, acorde final triunfal (Do5+Mi5+Sol5+Do6)
    sequence = [
        ([523.25], 0.13, 0.32),   # C5
        ([659.25], 0.13, 0.32),   # E5
        ([783.99], 0.13, 0.34),   # G5
        ([1046.50], 0.24, 0.38),  # C6
        ([], 0.05, 0.0),          # breve respiro
        ([783.99], 0.14, 0.34),   # G5
        ([523.25, 659.25, 783.99, 1046.50], 0.95, 0.22),  # Acorde mayor final
    ]

    pcm_floats = []
    for freqs, dur, gain in sequence:
        n_samples = int(sr * dur)
        if not freqs:
            pcm_floats.extend([0.0] * n_samples)
            continue
        mix = [0.0] * n_samples
        for f in freqs:
            note = _synth_note(f, dur, sr=sr, gain=gain)
            for i in range(n_samples):
                mix[i] += note[i]
        pcm_floats.extend(mix)

    with wave.open(str(_FANFARE_PATH), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = bytearray()
        for s in pcm_floats:
            clamped = max(-0.98, min(0.98, s))
            frames.extend(struct.pack("<h", int(clamped * 32767)))
        wf.writeframes(bytes(frames))

    return str(_FANFARE_PATH)


def play_victory_fanfare():
    """Reproduce la fanfarria de victoria de forma asíncrona en Windows."""
    try:
        wav_path = _ensure_fanfare_wav()
        if os.path.isfile(wav_path):
            winsound.PlaySound(wav_path, winsound.SND_FILENAME | winsound.SND_ASYNC)
    except Exception:
        try:
            winsound.MessageBeep(winsound.MB_ICONASTERISK)
        except Exception:
            pass
