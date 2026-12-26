"""
Voice Languages & Base Checkpoints Registry - Piper Voice Studio
Enlaces verificados en rhasspy/piper-checkpoints (HuggingFace) para descarga bajo demanda.
"""

from typing import Dict, List, Optional

HF_BASE = "https://huggingface.co/datasets/rhasspy/piper-checkpoints/resolve/main"

VOICE_LANGUAGES: List[Dict[str, str]] = [
    {
        "code": "es",
        "label": "Español (es_ES • DaveFX Medium)",
        "piper_lang": "es",
        "qwen_lang": "Spanish",
        "ckpt_filename": "modelo_base.ckpt",
        "ckpt_url": f"{HF_BASE}/es/es_ES/davefx/medium/epoch=1999-step=92000.ckpt",
    },
    {
        "code": "en-us",
        "label": "English US (en_US • Lessac Medium)",
        "piper_lang": "en-us",
        "qwen_lang": "English",
        "ckpt_filename": "modelo_base_en-us.ckpt",
        "ckpt_url": f"{HF_BASE}/en/en_US/lessac/medium/epoch=2164-step=1355540.ckpt",
    },
    {
        "code": "en-gb",
        "label": "English UK (en_GB • Cori Medium)",
        "piper_lang": "en-gb",
        "qwen_lang": "English",
        "ckpt_filename": "modelo_base_en-gb.ckpt",
        "ckpt_url": f"{HF_BASE}/en/en_GB/cori/medium/epoch=149-step=167700.ckpt",
    },
    {
        "code": "pt-br",
        "label": "Português BR (pt_BR • Faber Medium)",
        "piper_lang": "pt-br",
        "qwen_lang": "Portuguese",
        "ckpt_filename": "modelo_base_pt-br.ckpt",
        "ckpt_url": f"{HF_BASE}/pt/pt_BR/faber/medium/epoch=1999-step=92000.ckpt",
    },
    {
        "code": "fr",
        "label": "Français (fr_FR • Siwis Medium)",
        "piper_lang": "fr",
        "qwen_lang": "French",
        "ckpt_filename": "modelo_base_fr.ckpt",
        "ckpt_url": f"{HF_BASE}/fr/fr_FR/siwis/medium/epoch=815-step=671824.ckpt",
    },
    {
        "code": "de",
        "label": "Deutsch (de_DE • Thorsten Medium)",
        "piper_lang": "de",
        "qwen_lang": "German",
        "ckpt_filename": "modelo_base_de.ckpt",
        "ckpt_url": f"{HF_BASE}/de/de_DE/thorsten/medium/epoch=666-step=677672.ckpt",
    },
    {
        "code": "it",
        "label": "Italiano (it_IT • Paola Medium)",
        "piper_lang": "it",
        "qwen_lang": "Italian",
        "ckpt_filename": "modelo_base_it.ckpt",
        "ckpt_url": f"{HF_BASE}/it/it_IT/paola/medium/epoch=1999-step=20000.ckpt",
    },
    {
        "code": "zh",
        "label": "中文 (zh_CN • Huayan Medium)",
        "piper_lang": "zh",
        "qwen_lang": "Chinese",
        "ckpt_filename": "modelo_base_zh.ckpt",
        "ckpt_url": f"{HF_BASE}/zh/zh_CN/huayan/medium/epoch=3269-step=2460540.ckpt",
    },
]

VOICE_LANG_BY_CODE: Dict[str, Dict[str, str]] = {item["code"]: item for item in VOICE_LANGUAGES}
VOICE_LANG_BY_LABEL: Dict[str, Dict[str, str]] = {item["label"]: item for item in VOICE_LANGUAGES}


def get_voice_lang(code: str) -> Dict[str, str]:
    """Devuelve la configuración del idioma de voz (fallback a 'es')."""
    return VOICE_LANG_BY_CODE.get(code, VOICE_LANGUAGES[0])


def get_voice_lang_labels() -> List[str]:
    return [item["label"] for item in VOICE_LANGUAGES]
