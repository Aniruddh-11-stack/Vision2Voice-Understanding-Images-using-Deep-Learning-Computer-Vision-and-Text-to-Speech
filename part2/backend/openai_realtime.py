"""Bridge between the browser and the OpenAI Realtime API, on Azure OpenAI or on OpenAI directly.

Same browser protocol as gemini_live.py (binary frames = PCM16 audio, JSON for images/text/events), but
Realtime wants 24 kHz audio in both directions; the server says so in its "ready" message.

Realtime has no continuous video input, so the server keeps the latest camera frame from the browser and
adds it to the conversation as an `input_image` only when it matters: when the user starts speaking or
sends text, and only if the picture changed since the last one it sent. That keeps cost and context small.

Config (env):
  Azure:  AZURE_OPENAI_ENDPOINT   https://<resource>.openai.azure.com  (or *.cognitiveservices.azure.com)
          AZURE_OPENAI_API_KEY
          AZURE_OPENAI_REALTIME_DEPLOYMENT   name of your gpt-realtime deployment
  OpenAI: OPENAI_API_KEY, OPENAI_REALTIME_MODEL (default gpt-realtime-2.1)
  LIVE_VOICE (marin), LIVE_TRANSCRIBE_MODEL (whisper-1), LIVE_IMAGE_DETAIL (low|high|auto)
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os

from fastapi import WebSocket, WebSocketDisconnect

RATE = 24000
VOICE = os.getenv("LIVE_VOICE", "marin")
TRANSCRIBE_MODEL = os.getenv("LIVE_TRANSCRIBE_MODEL", "whisper-1")
IMAGE_DETAIL = os.getenv("LIVE_IMAGE_DETAIL", "low")

LANGUAGE_NAMES = {"en-us": "English", "en-gb": "British English", "en-in": "Indian English", "hi": "Hindi",
                  "mr": "Marathi", "ta": "Tamil", "te": "Telugu", "bn": "Bengali", "gu": "Gujarati",
                  "kn": "Kannada", "es": "Spanish", "fr": "French", "de": "German"}

INSTRUCTIONS = (
    "You are Vision2Voice Live, a warm, concise assistant that helps people understand what their camera "
    "sees, including people who are blind or have low vision. Camera snapshots are added to the conversation "
    "as images; always answer about the most recent image. Describe what matters first: people, actions, "
    "obstacles or hazards, and any readable text. Keep answers short and conversational (one to three "
    "sentences) unless asked for more. If there is no image yet or it is unclear, say so and suggest how to "
    "point the camera. Never invent details you cannot see. Speak {language}."
)


def provider() -> str | None:
    if os.getenv("AZURE_OPENAI_ENDPOINT") and os.getenv("AZURE_OPENAI_API_KEY") and \
            os.getenv("AZURE_OPENAI_REALTIME_DEPLOYMENT"):
        return "azure"
    if os.getenv("OPENAI_API_KEY"):
        return "openai"
    return None


def model_name() -> str:
    if provider() == "azure":
        return os.environ["AZURE_OPENAI_REALTIME_DEPLOYMENT"]
    return os.getenv("OPENAI_REALTIME_MODEL", "gpt-realtime-2.1")


def _connect_args() -> tuple[str, dict]:
    if provider() == "azure":
        base = os.environ["AZURE_OPENAI_ENDPOINT"].replace("https://", "wss://").rstrip("/")
        return f"{base}/openai/v1/realtime?model={model_name()}", {"api-key": os.environ["AZURE_OPENAI_API_KEY"]}
    return (f"wss://api.openai.com/v1/realtime?model={model_name()}",
            {"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"})


def _session(lang: str) -> dict:
    return {"type": "session.update", "session": {
        "type": "realtime",
        "instructions": INSTRUCTIONS.format(language=LANGUAGE_NAMES.get(lang, "English")),
        "output_modalities": ["audio"],
        "audio": {
            "input": {"format": {"type": "audio/pcm", "rate": RATE},
                      "transcription": {"model": TRANSCRIBE_MODEL},
                      "turn_detection": {"type": "server_vad", "silence_duration_ms": 600,
                                         "create_response": True, "interrupt_response": True}},
            "output": {"format": {"type": "audio/pcm", "rate": RATE}, "voice": VOICE},
        },
    }}


async def live_bridge(ws: WebSocket) -> None:
    import websockets

    await ws.accept()
    if provider() is None:
        await ws.send_json({"type": "error", "message": "No Azure OpenAI or OpenAI Realtime credentials are set "
                                                        "on the server (see part2/README.md)."})
        await ws.close()
        return
    lang = ws.query_params.get("lang", "en-us")
    url, headers = _connect_args()
    frame = {"b64": None, "hash": None, "sent_hash": None}
    reply = {"item_id": None, "audio_ms": 0}  # current assistant audio, for truncating on barge-in

    try:
        upstream = await websockets.connect(url, additional_headers=headers, max_size=None)
    except Exception as e:
        await ws.send_json({"type": "error", "message": f"Couldn't connect to {provider()} Realtime: {e}"})
        await ws.close()
        return

    async def send_up(event: dict):
        await upstream.send(json.dumps(event))

    async def send_frame_if_new():
        if frame["b64"] and frame["hash"] != frame["sent_hash"]:
            frame["sent_hash"] = frame["hash"]
            await send_up({"type": "conversation.item.create", "item": {
                "type": "message", "role": "user",
                "content": [{"type": "input_image", "image_url": f"data:image/jpeg;base64,{frame['b64']}",
                             "detail": IMAGE_DETAIL}]}})
            await ws.send_json({"type": "frame_used"})

    async def browser_to_upstream():
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                return
            if msg.get("bytes") is not None:
                await send_up({"type": "input_audio_buffer.append",
                               "audio": base64.b64encode(msg["bytes"]).decode()})
                continue
            data = json.loads(msg.get("text") or "{}")
            if data.get("type") == "image":
                frame["b64"] = data["data"]
                frame["hash"] = hashlib.md5(data["data"][:4096].encode() + data["data"][-4096:].encode()).hexdigest()
            elif data.get("type") == "text" and data.get("text"):
                await send_frame_if_new()
                await send_up({"type": "conversation.item.create", "item": {
                    "type": "message", "role": "user", "content": [{"type": "input_text", "text": data["text"]}]}})
                await send_up({"type": "response.create"})

    async def upstream_to_browser():
        ready = False
        async for raw in upstream:
            ev = json.loads(raw)
            t = ev.get("type", "")
            if t == "session.updated" and not ready:
                ready = True
                await ws.send_json({"type": "ready", "model": f"{model_name()} ({provider()})",
                                    "input_rate": RATE, "output_rate": RATE})
            elif t == "response.output_audio.delta":
                pcm = base64.b64decode(ev["delta"])
                if ev.get("item_id") != reply["item_id"]:
                    reply.update(item_id=ev.get("item_id"), audio_ms=0)
                reply["audio_ms"] += len(pcm) // 2 * 1000 // RATE
                await ws.send_bytes(pcm)
            elif t == "response.output_audio_transcript.delta":
                await ws.send_json({"type": "transcript", "role": "model", "text": ev.get("delta", "")})
            elif t == "conversation.item.input_audio_transcription.completed":
                text = (ev.get("transcript") or "").strip()
                if text:
                    await ws.send_json({"type": "transcript", "role": "user", "text": text})
            elif t == "input_audio_buffer.speech_started":
                await send_frame_if_new()           # show the model what the camera sees right now
                if reply["item_id"]:                # user talked over the answer: stop it everywhere
                    await ws.send_json({"type": "interrupted"})
                    await send_up({"type": "conversation.item.truncate", "item_id": reply["item_id"],
                                   "content_index": 0, "audio_end_ms": reply["audio_ms"]})
                    reply.update(item_id=None, audio_ms=0)
            elif t == "response.done":
                reply.update(item_id=None, audio_ms=0)
                await ws.send_json({"type": "turn_complete"})
            elif t == "error":
                err = ev.get("error") or {}
                if err.get("code") in ("response_cancel_not_active", "item_truncate_invalid_item_id"):
                    continue  # harmless races around barge-in
                await ws.send_json({"type": "error", "message": err.get("message") or json.dumps(err)})

    try:
        await send_up(_session(lang))
        tasks = [asyncio.create_task(browser_to_upstream()), asyncio.create_task(upstream_to_browser())]
        done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for t in pending:
            t.cancel()
        for t in done:
            if t.exception() and not isinstance(t.exception(), WebSocketDisconnect):
                raise t.exception()
    except Exception as e:
        try:
            await ws.send_json({"type": "error", "message": f"{type(e).__name__}: {e}"})
        except Exception:
            pass
    finally:
        await upstream.close()
        try:
            await ws.close()
        except Exception:
            pass
