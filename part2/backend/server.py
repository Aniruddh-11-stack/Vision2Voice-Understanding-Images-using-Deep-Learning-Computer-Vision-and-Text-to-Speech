"""Vision2Voice Part 2 server: hybrid voice agent.

  Live mode    : browser <-> /ws/live <-> Azure OpenAI / OpenAI Realtime, or Gemini Live (voice + camera)
  Offline mode : POST /api/offline/ask -> Whisper -> Qwen3-VL -> Kokoro, all on the local GPU

Run from part2/backend:  uvicorn server:app --port 8010
"""
from __future__ import annotations

import asyncio
import base64
import io
import os
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

import gemini_live
import offline_agent
import openai_realtime


def live_backend() -> tuple[str | None, str | None]:
    """(provider, model) for Live mode. LIVE_PROVIDER=auto|azure|openai|gemini; auto prefers Azure OpenAI."""
    want = os.getenv("LIVE_PROVIDER", "auto").lower()
    rt = openai_realtime.provider()
    if want in ("auto", "azure", "openai") and rt and (want == "auto" or want == rt):
        return rt, openai_realtime.model_name()
    if want in ("auto", "gemini") and gemini_live.api_key_present():
        return "gemini", gemini_live.LIVE_MODEL
    return None, None

FRONTEND = Path(__file__).resolve().parent.parent / "frontend"
MAX_UPLOAD_MB = 10
_state = {"offline": "not loaded", "offline_error": None}


def _preload():
    _state["offline"] = "loading"
    try:
        offline_agent.preload()
        _state["offline"] = "ready"
    except Exception as e:
        _state["offline"], _state["offline_error"] = "error", f"{type(e).__name__}: {e}"
        print(f"[error] offline models failed to load: {e}")


@asynccontextmanager
async def lifespan(_app):
    if os.getenv("OFFLINE_PRELOAD", "1") == "1":
        asyncio.get_running_loop().run_in_executor(None, _preload)  # load in the background
    yield


app = FastAPI(title="Vision2Voice Part 2", version="1.0", lifespan=lifespan)


def _device() -> str:
    import torch
    return f"GPU ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else "CPU"


@app.get("/api/health")
def health():
    prov, model = live_backend()
    return {
        "live": {"available": prov is not None, "provider": prov, "model": model},
        "offline": {"status": _state["offline"], "error": _state["offline_error"], "device": _device(),
                    "models": {"stt": offline_agent.STT_MODEL, "vlm": offline_agent.VLM_MODEL,
                               "tts": "hexgrad/Kokoro-82M"}},
        "offline_languages": list(offline_agent.LANGS),
        "live_languages": list(gemini_live.LANGUAGE_CODES),
    }


async def _read_image(upload: UploadFile | None) -> Image.Image | None:
    if upload is None or not upload.filename:
        return None
    data = await upload.read()
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"Image is larger than {MAX_UPLOAD_MB} MB.")
    try:
        img = Image.open(io.BytesIO(data)).convert("RGB")
    except Exception:
        raise HTTPException(400, "That file couldn't be read as an image.")
    img.thumbnail((1280, 1280))
    return img


@app.post("/api/offline/ask")
async def offline_ask(
    session_id: str = Form(default_factory=lambda: uuid.uuid4().hex),
    text: str = Form(""),
    lang: str = Form("en-us"),
    speed: float = Form(1.0),
    speak: bool = Form(True),
    image: UploadFile | None = File(None),
    audio: UploadFile | None = File(None),
):
    img = await _read_image(image)
    wav = await audio.read() if audio is not None and audio.filename else None
    if not wav and not text.strip() and img is None:
        raise HTTPException(400, "Send a question (voice or text) or an image.")
    try:
        out = await asyncio.get_running_loop().run_in_executor(
            None, lambda: offline_agent.ask(session_id, audio_wav=wav, text=text.strip() or None, image=img,
                                            lang=lang, speed=speed, speak_reply=speak))
    except Exception as e:
        raise HTTPException(500, f"Offline agent failed: {type(e).__name__}: {e}")
    _state["offline"] = "ready"  # models are loaded now, even if they weren't preloaded
    audio_b64 = base64.b64encode(out["audio_wav"]).decode() if out["audio_wav"] else None
    return {"session_id": session_id, "question": out["question"], "reply": out["reply"], "reply_en": out["reply_en"],
            "audio_mime": "audio/wav" if audio_b64 else None, "audio_base64": audio_b64,
            "timings_ms": out["timings_ms"]}


@app.post("/api/offline/reset")
def offline_reset(session_id: str = Form(...)):
    offline_agent.reset(session_id)
    return {"ok": True}


@app.websocket("/ws/live")
async def ws_live(ws: WebSocket):
    prov, _ = live_backend()
    if prov == "gemini":
        await gemini_live.live_bridge(ws)
    else:  # azure / openai, or an explanatory error when nothing is configured
        await openai_realtime.live_bridge(ws)


@app.get("/")
def index():
    return FileResponse(FRONTEND / "index.html")


app.mount("/static", StaticFiles(directory=FRONTEND), name="static")
