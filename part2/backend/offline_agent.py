"""Offline voice agent: everything runs on the local GPU, nothing leaves the machine.

speech in  -> Whisper (small)              speech-to-text
image+text -> Qwen3-VL-2B-Instruct (4-bit) vision-language model, keeps a short conversation
text       -> Kokoro-82M                   text-to-speech (English, Hindi, Spanish, French)

Models download from Hugging Face on first use and are cached; after that no network is needed.
"""
from __future__ import annotations

import io
import os
import re
import threading
import time
import wave
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from PIL import Image

VLM_MODEL = os.getenv("VLM_MODEL", "Qwen/Qwen3-VL-2B-Instruct")
STT_MODEL = os.getenv("STT_MODEL", "openai/whisper-small")
MAX_TURNS = 4            # conversation turns kept as context
MAX_PIXELS = int(os.getenv("VLM_MAX_PIXELS", str(640 * 28 * 28)))  # caps image tokens to fit 4 GB

# UI language -> (Kokoro lang_code, default voice, NLLB code or None for English)
# The 2B model writes poor Hindi, so it always answers in English and NLLB-200 translates locally.
LANGS = {
    "en-us": ("a", "af_heart", None),
    "en-gb": ("b", "bf_emma", None),
    "hi": ("h", "hf_alpha", "hin_Deva"),
    "es": ("e", "ef_dora", "spa_Latn"),
    "fr": ("f", "ff_siwis", "fra_Latn"),
}
TRANSLATION_MODEL = os.getenv("TRANSLATION_MODEL", "facebook/nllb-200-distilled-600M")
TRANSLATION_DEVICE = os.getenv("TRANSLATION_DEVICE", "cpu")  # the GPU is full with the other three models

SYSTEM_PROMPT = (
    "You are Vision2Voice, a friendly assistant that describes what the camera sees for someone who may be "
    "blind or have low vision. Your answers are spoken aloud, so keep them to one or two short sentences "
    "unless the user asks for more detail. No lists, markdown or emojis. Say what matters first: people, "
    "actions, obstacles or hazards, and any readable text. If you are unsure, say so briefly."
)

_lock = threading.Lock()  # one GPU, serialise requests
# Small models can loop (seen in Hindi: the same phrase repeated); these stop that without hurting English.
GEN_KW = {"repetition_penalty": 1.12, "no_repeat_ngram_size": 4}


def _cuda() -> bool:
    import torch
    return torch.cuda.is_available()


# ---------- models (lazy, cached) ----------
@lru_cache(maxsize=1)
def _vlm():
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
    proc = AutoProcessor.from_pretrained(VLM_MODEL, min_pixels=256 * 28 * 28, max_pixels=MAX_PIXELS)
    kw = {}
    if _cuda():
        kw = {"quantization_config": BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                        bnb_4bit_compute_dtype=torch.float16),
              "device_map": "cuda"}
    model = AutoModelForImageTextToText.from_pretrained(VLM_MODEL, **kw).eval()
    return proc, model


@lru_cache(maxsize=1)
def _stt():
    import torch
    from transformers import pipeline
    return pipeline("automatic-speech-recognition", model=STT_MODEL,
                    dtype=torch.float16 if _cuda() else torch.float32,
                    device="cuda" if _cuda() else "cpu")


@lru_cache(maxsize=4)
def _tts(lang_code: str):
    from kokoro import KPipeline
    return KPipeline(lang_code=lang_code, repo_id="hexgrad/Kokoro-82M", device="cuda" if _cuda() else "cpu")


@lru_cache(maxsize=1)
def _translator():
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TRANSLATION_MODEL, src_lang="eng_Latn")
    model = AutoModelForSeq2SeqLM.from_pretrained(TRANSLATION_MODEL).to(TRANSLATION_DEVICE).eval()
    model.generation_config.max_length = None
    return tok, model


def translate(text: str, lang: str) -> str:
    target = LANGS.get(lang, LANGS["en-us"])[2]
    if not target or not text:
        return text
    import torch
    tok, model = _translator()
    inputs = tok(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, forced_bos_token_id=tok.convert_tokens_to_ids(target),
                             max_new_tokens=200, num_beams=3)
    return tok.batch_decode(out, skip_special_tokens=True)[0]


def preload() -> None:
    _vlm()
    _stt()
    _tts("a")


# ---------- helpers ----------
def wav_to_float(data: bytes) -> tuple[np.ndarray, int]:
    with wave.open(io.BytesIO(data)) as w:
        rate, ch, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if width != 2:
        raise ValueError("Expected 16-bit PCM WAV audio.")
    pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if ch > 1:
        pcm = pcm.reshape(-1, ch).mean(axis=1)
    return pcm, rate


def float_to_wav(audio: np.ndarray, rate: int) -> bytes:
    pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


# ---------- pipeline stages ----------
def transcribe(wav_bytes: bytes, lang: str = "en-us") -> str:
    audio, rate = wav_to_float(wav_bytes)
    if rate != 16000:  # Whisper expects 16 kHz
        n = int(len(audio) * 16000 / rate)
        audio = np.interp(np.linspace(0, len(audio), n, endpoint=False), np.arange(len(audio)), audio)
    language = {"hi": "hindi", "es": "spanish", "fr": "french"}.get(lang, "english")
    # Non-English speech: Whisper translates straight to English, the language the VLM reasons best in.
    task = "transcribe" if language == "english" else "translate"
    out = _stt()({"raw": audio.astype(np.float32), "sampling_rate": 16000},
                 generate_kwargs={"language": language, "task": task})
    return out["text"].strip()


def speak(text: str, lang: str = "en-us", voice: str | None = None, speed: float = 1.0) -> bytes:
    code, default_voice, _ = LANGS.get(lang, LANGS["en-us"])
    chunks = [a.cpu().numpy() if hasattr(a, "cpu") else np.asarray(a)
              for _, _, a in _tts(code)(text, voice=voice or default_voice, speed=speed)]
    audio = np.concatenate(chunks) if chunks else np.zeros(2400, dtype=np.float32)
    return float_to_wav(audio, 24000)


@dataclass
class Conversation:
    turns: list[dict] = field(default_factory=list)   # [{"role", "content"}] without images
    image: Image.Image | None = None                   # latest frame; only it is sent to the model


_sessions: dict[str, Conversation] = {}


def reset(session_id: str) -> None:
    _sessions.pop(session_id, None)


DETAIL_WORDS = re.compile(r"\b(detail|detailed|more|everything|describe all|elaborate|explain|read)\b", re.I)


def _first_sentences(text: str, n: int) -> str:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return " ".join(parts[:n])


def answer(session_id: str, question: str, image: Image.Image | None, max_new_tokens: int = 100) -> str:
    """English reply from the VLM, using the session's latest image and recent turns."""
    import torch
    conv = _sessions.setdefault(session_id, Conversation())
    if image is not None:
        conv.image = image.convert("RGB")
    proc, model = _vlm()
    msgs = [{"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]}]
    msgs += conv.turns[-2 * MAX_TURNS:]
    user = [{"type": "text", "text": question or "What do you see?"}]
    if conv.image is not None:
        user.insert(0, {"type": "image", "image": conv.image})
    msgs.append({"role": "user", "content": user})
    inputs = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True,
                                      return_tensors="pt").to(model.device)
    with torch.no_grad():
        detail = bool(DETAIL_WORDS.search(question or ""))
        out = model.generate(**inputs, max_new_tokens=max_new_tokens * (3 if detail else 1), do_sample=False, **GEN_KW)
    reply = proc.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()
    if not detail:
        reply = _first_sentences(reply, 2)  # spoken answers: the 2B model often ignores "be brief"
    elif reply and reply[-1] not in ".!?\"'" and re.search(r"[.!?]", reply):
        reply = reply[: max(reply.rfind(c) for c in ".!?") + 1]  # hit the token limit: drop the cut-off sentence
    conv.turns += [{"role": "user", "content": [{"type": "text", "text": question or "What do you see?"}]},
                   {"role": "assistant", "content": [{"type": "text", "text": reply}]}]
    return reply


def caption(image: Image.Image, prompt: str, max_new_tokens: int = 40) -> str:
    """Single-shot caption, no conversation state (used by the benchmark)."""
    import torch
    proc, model = _vlm()
    msgs = [{"role": "user", "content": [{"type": "image", "image": image.convert("RGB")},
                                         {"type": "text", "text": prompt}]}]
    inputs = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True,
                                      return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, **GEN_KW)
    return proc.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()


def ask(session_id: str, *, audio_wav: bytes | None = None, text: str | None = None,
        image: Image.Image | None = None, lang: str = "en-us", voice: str | None = None,
        speed: float = 1.0, speak_reply: bool = True) -> dict:
    """Full turn: (speech or text) + optional image -> reply text + reply speech."""
    timings = {}
    with _lock:
        t = time.perf_counter()
        question = text or ""
        if audio_wav:
            question = transcribe(audio_wav, lang)
            timings["stt_ms"] = int((time.perf_counter() - t) * 1000)
        t = time.perf_counter()
        reply_en = answer(session_id, question, image)
        timings["vlm_ms"] = int((time.perf_counter() - t) * 1000)
        reply = reply_en
        if LANGS.get(lang, LANGS["en-us"])[2]:
            t = time.perf_counter()
            reply = translate(reply_en, lang)
            timings["translate_ms"] = int((time.perf_counter() - t) * 1000)
        audio = None
        if speak_reply and reply:
            t = time.perf_counter()
            audio = speak(reply, lang, voice, speed)
            timings["tts_ms"] = int((time.perf_counter() - t) * 1000)
    return {"question": question, "reply": reply, "reply_en": reply_en, "audio_wav": audio, "timings_ms": timings}
