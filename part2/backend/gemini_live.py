"""Bridge between the browser and the Gemini Live API.

Browser  --(WebSocket: mic PCM16 16 kHz + camera JPEG ~1 fps)-->  this server  --(google-genai)-->  Gemini Live
Browser  <--(WebSocket: speech PCM16 24 kHz + transcripts)------  this server  <------------------  Gemini Live

The API key stays on the server (GEMINI_API_KEY env var); the browser never sees it.

Browser -> server messages
  binary frame                       raw little-endian PCM16 mono at 16 kHz
  {"type": "image", "data": b64}     JPEG camera frame (send at most ~1 per second)
  {"type": "text", "text": "..."}    typed message
  {"type": "audio_end"}              mic paused (flushes Gemini's voice activity detection)
Server -> browser messages
  binary frame                       raw PCM16 mono at 24 kHz to play
  {"type": "ready" | "interrupted" | "turn_complete" | "reconnecting" | "error", ...}
  {"type": "transcript", "role": "user" | "model", "text": "..."}
"""
from __future__ import annotations

import asyncio
import base64
import json
import os

from fastapi import WebSocket, WebSocketDisconnect

LIVE_MODEL = os.getenv("GEMINI_LIVE_MODEL", "gemini-4-live")
LIVE_VOICE = os.getenv("GEMINI_LIVE_VOICE", "Kore")

LANGUAGE_CODES = {"en-us": "en-US", "en-gb": "en-GB", "en-in": "en-IN", "hi": "hi-IN", "mr": "mr-IN",
                  "ta": "ta-IN", "te": "te-IN", "bn": "bn-IN", "gu": "gu-IN", "kn": "kn-IN",
                  "es": "es-ES", "fr": "fr-FR", "de": "de-DE"}

SYSTEM_INSTRUCTION = (
    "You are Vision2Voice Live, a warm, concise assistant that helps people understand what their camera "
    "sees, including people who are blind or have low vision. You receive a live camera feed and the user's "
    "voice. Describe what matters first: people, actions, obstacles or hazards, and any readable text. Keep "
    "answers short and conversational (one to three sentences) unless asked for more detail. If the image "
    "is unclear, say so and suggest how to point the camera. Never invent details you cannot see."
)


def api_key_present() -> bool:
    return bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))


def _config(lang: str, handle: str | None):
    from google.genai import types
    speech = {"voice_config": {"prebuilt_voice_config": {"voice_name": LIVE_VOICE}}}
    if lang in LANGUAGE_CODES:
        speech["language_code"] = LANGUAGE_CODES[lang]
    return types.LiveConnectConfig(
        response_modalities=["AUDIO"],
        system_instruction=SYSTEM_INSTRUCTION,
        speech_config=speech,
        input_audio_transcription={},
        output_audio_transcription={},
        # Without compression, audio+video sessions end after 2 minutes.
        context_window_compression=types.ContextWindowCompressionConfig(sliding_window=types.SlidingWindow()),
        session_resumption=types.SessionResumptionConfig(handle=handle),
    )


async def live_bridge(ws: WebSocket) -> None:
    await ws.accept()
    if not api_key_present():
        await ws.send_json({"type": "error", "message": "GEMINI_API_KEY is not set on the server."})
        await ws.close()
        return

    from google import genai
    from google.genai import types

    lang = ws.query_params.get("lang", "en-us")
    client = genai.Client(http_options={"api_version": "v1beta"})
    inbox: asyncio.Queue = asyncio.Queue(maxsize=200)
    closed = asyncio.Event()
    state = {"handle": None}

    async def read_browser():
        try:
            while True:
                msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    break
                if msg.get("bytes") is not None:
                    item = ("audio", msg["bytes"])
                else:
                    data = json.loads(msg.get("text") or "{}")
                    item = (data.get("type"), data)
                if inbox.full():          # drop the oldest rather than block on a slow link
                    inbox.get_nowait()
                inbox.put_nowait(item)
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            closed.set()

    async def pump_to_gemini(session):
        while True:
            kind, data = await inbox.get()
            if kind == "audio":
                await session.send_realtime_input(audio=types.Blob(data=data, mime_type="audio/pcm;rate=16000"))
            elif kind == "image":
                await session.send_realtime_input(
                    video=types.Blob(data=base64.b64decode(data["data"]), mime_type="image/jpeg"))
            elif kind == "text" and data.get("text"):
                await session.send_realtime_input(text=data["text"])
            elif kind == "audio_end":
                await session.send_realtime_input(audio_stream_end=True)

    async def pump_to_browser(session) -> bool:
        """Forwards Gemini's output. Returns True if the server asked us to reconnect."""
        while True:
            async for msg in session.receive():
                if msg.session_resumption_update:
                    u = msg.session_resumption_update
                    if u.resumable and u.new_handle:
                        state["handle"] = u.new_handle
                if msg.go_away is not None:
                    return True
                sc = msg.server_content
                if not sc:
                    continue
                if sc.model_turn:
                    for part in sc.model_turn.parts or []:
                        if part.inline_data and part.inline_data.data:
                            await ws.send_bytes(part.inline_data.data)
                if sc.input_transcription and sc.input_transcription.text:
                    await ws.send_json({"type": "transcript", "role": "user", "text": sc.input_transcription.text})
                if sc.output_transcription and sc.output_transcription.text:
                    await ws.send_json({"type": "transcript", "role": "model", "text": sc.output_transcription.text})
                if sc.interrupted:
                    await ws.send_json({"type": "interrupted"})
                if sc.turn_complete:
                    await ws.send_json({"type": "turn_complete"})

    reader = asyncio.create_task(read_browser())
    try:
        first = True
        while not closed.is_set():
            async with client.aio.live.connect(model=LIVE_MODEL, config=_config(lang, state["handle"])) as session:
                await ws.send_json({"type": "ready" if first else "resumed", "model": f"{LIVE_MODEL} (gemini)",
                                    "input_rate": 16000, "output_rate": 24000})
                first = False
                tasks = [asyncio.create_task(pump_to_gemini(session)),
                         asyncio.create_task(pump_to_browser(session)),
                         asyncio.create_task(closed.wait())]
                done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                for t in pending:
                    t.cancel()
                for t in done:
                    if t.exception():
                        raise t.exception()
                reconnect = tasks[1] in done and tasks[1].result() is True
            if not reconnect:
                break
            await ws.send_json({"type": "reconnecting"})
    except Exception as e:  # surface API errors (bad key, quota, model name) to the UI
        try:
            await ws.send_json({"type": "error", "message": f"{type(e).__name__}: {e}"})
        except Exception:
            pass
    finally:
        reader.cancel()
        try:
            await ws.close()
        except Exception:
            pass
