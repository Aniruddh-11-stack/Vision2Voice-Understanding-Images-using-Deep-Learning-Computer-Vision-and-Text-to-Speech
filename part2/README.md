# Vision2Voice — Part 2: a voice agent that sees

![Vision2Voice Live, offline mode](docs/part2_laptop.png)

*Offline mode on an RTX 3050 laptop GPU: a Flickr8k test photo, a spoken description and a follow-up question, about 5 seconds per turn.*

Part 1 turned a photo into one spoken caption with a VGG16 + LSTM model trained on Flickr8k.
Part 2 replaces that pipeline with modern vision-language models and turns it into a **conversation**:
point the camera, ask a question out loud, interrupt, ask a follow-up.

It is a **hybrid**:

| Mode | How it works | Needs |
|---|---|---|
| **Live** (Azure OpenAI) | Mic audio streams to the **Azure OpenAI Realtime API** (`gpt-realtime-2.1-mini`) over a WebSocket; each time you start speaking, the latest camera frame is added as an image. The model answers with its own voice in real time, and you can talk over it. Also works with OpenAI directly, or Gemini Live as a fallback. | Internet + an Azure OpenAI realtime deployment |
| **Offline** (this GPU) | **Whisper small** (speech to text) → **Qwen3-VL-2B-Instruct**, 4-bit (sees the image, keeps the conversation) → **Kokoro-82M** (voice). Everything stays on the machine. | NVIDIA GPU with 4 GB+ |

[![Vision2Voice Live, Azure OpenAI Realtime. Click for the demo video with sound](docs/part2_live.png)](docs/part2_live_demo.mp4)

*Live mode with Azure OpenAI Realtime (`gpt-realtime-2.1-mini`) on a Flickr8k photo. The questions are spoken, not typed, and the answers come back as speech. **▶ [Watch the 47-second demo with sound](docs/part2_live_demo.mp4)**.*

```
 Browser (camera + mic)                         part2/backend (FastAPI, port 8010)
 ───────────────────────                        ──────────────────────────────────────────────────
 Live:    PCM16 24 kHz + JPEG frames ──ws──►   openai_realtime.py ──wss──►  Azure OpenAI Realtime
          PCM16 24 kHz + transcripts ◄─ws───   (gemini_live.py)  ◄──────   (voice + transcripts)

 Offline: WAV question + frame  ──POST──►       offline_agent.py
          WAV answer + text     ◄───────          Whisper ─► Qwen3-VL (4-bit) ─► Kokoro   [local GPU]
```

The browser never sees the endpoint or the API key. It talks only to the local server, which reads
them from `part2\.env` and opens the realtime session. Realtime has no continuous video input, so
the server keeps the newest camera frame and sends it as an `input_image` only when you start
speaking or type, and only if the picture changed. This keeps cost and context small.

<p align="center"><img src="docs/part2_phone.png" alt="Vision2Voice Live on a phone" width="260" /></p>

## Run it (Windows, from the repository root)

```powershell
# once: Python 3.11 venv with CUDA PyTorch (shared with Part 1)
py -3.11 -m venv .venv
.\.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python -m pip install -r part2\requirements.txt
.\.venv\Scripts\python -m spacy download en_core_web_sm

.\part2\run_part2.ps1        # open http://127.0.0.1:8010
```

**Live mode setup.** In Microsoft Foundry, deploy a realtime model such as `gpt-realtime-2.1-mini`.
Then create `part2\.env` (git-ignored, never commit it):

```ini
AZURE_OPENAI_ENDPOINT=https://<your-resource>.openai.azure.com
AZURE_OPENAI_API_KEY=<key from Keys and Endpoint>
AZURE_OPENAI_REALTIME_DEPLOYMENT=<your deployment name>
```

You can use `OPENAI_API_KEY=` (OpenAI directly) or `GEMINI_API_KEY=` (Gemini Live) instead.
`run_part2.ps1` loads the file at start-up.

The first start downloads the offline models once (about 3 GB). Camera and microphone need
`localhost` or HTTPS.

## Using it

- **Live**: press the orb, then just talk. Turn the camera on or drop in an image. A snapshot goes to
  the model when you start speaking ("snapshot sent" flashes). The red corners and the LIVE tag show
  that a session is open.
- **Offline**: hold the orb (or hold **Space**) while you speak, release to ask. Click works too:
  click to start, click again to ask. Follow-ups remember the conversation; **New chat** clears it.
- Or type, or tap a suggestion.

## Benchmark: Part 1 vs Part 2

`benchmark/run_benchmark.py` captions the same Flickr8k **test-split** images (never seen in
Part 1's training) with each system and scores them against the five human captions with the
COCO caption metrics (BLEU, CIDEr-D).

```powershell
.\.venv\Scripts\python part2\benchmark\run_benchmark.py --n 200 --systems lstm,qwen,gemini
```

Results are written to `benchmark/results/` (`report.md`, `metrics.json`, `captions.csv`).
Gemini is skipped when no key is set. See [benchmark/results/report.md](benchmark/results/report.md).

Results on 200 test images (RTX 3050 Laptop, 4 GB):

| System | BLEU-1 | BLEU-4 | CIDEr | Words | Median s/image |
|---|---|---|---|---|---|
| Part 1 · VGG16 + LSTM (trained on Flickr8k) | 0.404 | 0.076 | 0.256 | 9.5 | 0.14 |
| Part 2 · Qwen3-VL-2B, 4-bit, local (never saw Flickr8k) | **0.634** | **0.166** | **0.640** | 8.7 | 1.91 |
| Part 2 · Gemini | run with `GEMINI_API_KEY` set | | | | |

CIDEr is 2.5× higher and BLEU-4 2.2× higher, without any training on this dataset. Some examples:

| Human caption | Part 1 (LSTM) | Part 2 (Qwen3-VL, local) |
|---|---|---|
| a man and a woman in festive costumes dancing | words boy in red shirt is doing trick in his rollerskating | Two performers in vibrant costumes dance on the street. |
| a brown and white dog swimming towards some in the pool | dog with ball in its mouth is running in shallow marsh | A small dog swims in blue pool water with a person nearby. |
| a dog with its mouth opened | brown and white dog is laying on its hind legs | Brown and white dog yawns widely outdoors. |

BLEU and CIDEr reward matching the wording of the human captions, so they understate a model
whose phrasing differs from Flickr8k's style (Gemini and Qwen write fuller sentences).

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_REALTIME_DEPLOYMENT` | – | Live mode on Azure OpenAI Realtime (preferred) |
| `OPENAI_API_KEY`, `OPENAI_REALTIME_MODEL` | –, `gpt-realtime-2.1` | Live mode on OpenAI directly |
| `LIVE_PROVIDER` | `auto` | `auto` (Azure, then OpenAI, then Gemini), `azure`, `openai` or `gemini` |
| `LIVE_VOICE` | `marin` | Realtime voice |
| `LIVE_IMAGE_DETAIL` | `low` | Detail level for camera snapshots (`low`, `high`, `auto`) |
| `LIVE_TRANSCRIBE_MODEL` | `whisper-1` | Transcribes your speech for the chat log |
| `GEMINI_API_KEY` | – | Gemini Live fallback and the Gemini benchmark row |
| `GEMINI_LIVE_MODEL` | `gemini-4-live` | Live model |
| `GEMINI_LIVE_VOICE` | `Kore` | Gemini prebuilt voice |
| `GEMINI_CAPTION_MODEL` | `gemini-3.5-flash-lite` | Model used by the benchmark |
| `VLM_MODEL` | `Qwen/Qwen3-VL-2B-Instruct` | Offline vision-language model |
| `STT_MODEL` | `openai/whisper-small` | Offline speech-to-text |
| `VLM_MAX_PIXELS` | `501760` | Image size cap for the offline model (lower = less VRAM) |
| `OFFLINE_PRELOAD` | `1` | Load offline models at start-up (`0` = on first question) |

## Notes and limits

- **Privacy**: Live mode sends audio and camera snapshots to your Azure OpenAI resource (or to
  OpenAI or Google if you chose them). Offline mode sends nothing.
- **Barge-in**: when you talk over an answer, playback stops and the server truncates the
  assistant's audio on Azure, so the model only remembers the part you actually heard.
- **Gemini fallback**: uses context-window compression and session resumption, so long
  audio+video sessions are not cut off.
- **4 GB GPU**: the offline stack peaks at about 3.3 GB. Close Part 1's server before running Part 2.
- **Offline languages**: English (US/UK), Hindi, Spanish, French. The 2B model is much weaker
  outside English; Live mode is the better choice for Indian languages.
- **Licences**: Qwen3-VL (Apache-2.0), Whisper (MIT), Kokoro (Apache-2.0).
