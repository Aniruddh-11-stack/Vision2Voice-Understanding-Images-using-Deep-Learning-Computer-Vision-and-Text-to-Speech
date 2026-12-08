"""Offline translation and speech, run on the local GPU when there is one.

- Translation: NLLB-200 distilled 600M (English -> the UI's languages)
- Speech: Meta MMS-TTS (one small VITS voice per language)

Models download from Hugging Face on first use, then run from the local cache with no network.
Note: MMS-TTS weights are licensed CC-BY-NC 4.0 (non-commercial use).
"""
from __future__ import annotations

import io
import os
import wave
from functools import lru_cache

import numpy as np

TRANSLATION_MODEL = os.getenv("TRANSLATION_MODEL", "facebook/nllb-200-distilled-600M")

NLLB_CODES = {"hi": "hin_Deva", "mr": "mar_Deva", "ta": "tam_Taml", "te": "tel_Telu", "bn": "ben_Beng",
              "gu": "guj_Gujr", "kn": "kan_Knda", "es": "spa_Latn", "fr": "fra_Latn", "de": "deu_Latn"}
MMS_CODES = {"en": "eng", "hi": "hin", "mr": "mar", "ta": "tam", "te": "tel", "bn": "ben",
             "gu": "guj", "kn": "kan", "es": "spa", "fr": "fra", "de": "deu"}


def device() -> str:
    """'cuda' when a GPU is usable, else 'cpu'. Override with V2V_DEVICE."""
    forced = os.getenv("V2V_DEVICE")
    if forced:
        return forced
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def device_name() -> str:
    if device().startswith("cuda"):
        import torch
        return f"GPU ({torch.cuda.get_device_name(0)})"
    return "CPU"


# ---------- translation ----------
@lru_cache(maxsize=1)
def _translator():
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    dev = device()
    dtype = torch.float16 if dev.startswith("cuda") else torch.float32
    tok = AutoTokenizer.from_pretrained(TRANSLATION_MODEL, src_lang="eng_Latn")
    model = AutoModelForSeq2SeqLM.from_pretrained(TRANSLATION_MODEL, dtype=dtype).to(dev).eval()
    model.generation_config.max_length = None  # we pass max_new_tokens instead
    return tok, model


def translate(text: str, lang: str) -> str:
    if lang == "en" or lang not in NLLB_CODES or not text:
        return text
    import torch
    tok, model = _translator()
    inputs = tok(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, forced_bos_token_id=tok.convert_tokens_to_ids(NLLB_CODES[lang]),
                             max_new_tokens=256, num_beams=4)
    return tok.batch_decode(out, skip_special_tokens=True)[0]


# ---------- speech ----------
@lru_cache(maxsize=3)  # keep a few voices loaded; each is ~150 MB
def _voice(lang: str):
    from transformers import AutoTokenizer, VitsModel
    name = f"facebook/mms-tts-{MMS_CODES[lang]}"
    return AutoTokenizer.from_pretrained(name), VitsModel.from_pretrained(name).to(device()).eval()


@lru_cache(maxsize=1)
def _uroman():
    import uroman
    return uroman.Uroman()


def synthesize(text: str, lang: str = "en", slow: bool = False) -> tuple[bytes, str]:
    """Returns (WAV bytes, 'audio/wav')."""
    import torch
    tok, model = _voice(lang if lang in MMS_CODES else "en")
    if getattr(tok, "is_uroman", False):  # some voices expect romanised input
        text = _uroman().romanize_string(text)
    inputs = tok(text, return_tensors="pt").to(model.device)
    model.speaking_rate = 0.8 if slow else 1.0
    with torch.no_grad():
        wav = model(**inputs).waveform[0].float().cpu().numpy()
    pcm = (np.clip(wav, -1, 1) * 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(model.config.sampling_rate)
        w.writeframes(pcm.tobytes())
    return buf.getvalue(), "audio/wav"
