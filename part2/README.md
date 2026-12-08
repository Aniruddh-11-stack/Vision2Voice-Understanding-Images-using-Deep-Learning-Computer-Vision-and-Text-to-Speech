# Vision2Voice — Part 2: a voice agent that sees

![Vision2Voice Live, offline mode](docs/part2_laptop.png)

*Offline mode on an RTX 3050 laptop GPU: a Flickr8k test photo, a spoken description and a follow-up question, about 5 seconds per turn.*

Part 1 turned a photo into one spoken caption with a VGG16 + LSTM model trained on Flickr8k.
Part 2 replaces that pipeline with modern vision-language models and turns it into a **conversation**:
point the camera, ask a question out loud, interrupt, ask a follow-up.

It is a **hybrid**:

| Mode | How it works | Needs |
|---|---|---|
| **Live** (Gemini) | Mic audio and one camera frame per second stream to the **Gemini Live API** (`gemini-4-live`) over a WebSocket; Gemini answers with its own voice in real time. You can talk over it. | Internet + `GEMINI_API_KEY` |
| **Offline** (this GPU) | **Whisper small** (speech to text) → **Qwen3-VL-2B-Instruct**, 4-bit (sees the image, keeps the conversation) → **Kokoro-82M** (voice). Everything stays on the machine. | NVIDIA GPU with 4 GB+ |

```
 Browser (camera + mic)                         part2/backend (FastAPI, port 8010)
 ───────────────────────                        ─────────────────────────────────────────────
 Live:    PCM16 16 kHz + JPEG 1 fps  ──ws──►   gemini_live.py  ──google-genai──►  Gemini Live API
          PCM16 24 kHz + transcripts ◄─ws───                   ◄────────────────  (voice + text)

 Offline: WAV question + frame  ──POST──►       offline_agent.py
          WAV answer + text     ◄───────          Whisper ─► Qwen3-VL (4-bit) ─► Kokoro   [local GPU]
```

The browser never sees the API key: it talks only to the local server, which holds the key and
opens the Gemini session.

<p align="center"><img src="docs/part2_phone.png" alt="Vision2Voice Live on a phone" width="260" /></p>

## Run it (Windows, from the repository root)

```powershell
# once: Python 3.11 venv with CUDA PyTorch (shared with Part 1)
py -3.11 -m venv .venv
.\.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python -m pip install -r part2\requirements.txt
.\.venv\Scripts\python -m spacy download en_core_web_sm

# optional, for Live mode: create part2\.env containing  GEMINI_API_KEY=your-key   (git-ignored)
.\part2\run_part2.ps1        # open http://127.0.0.1:8010
```

The first start downloads the offline models once (about 3 GB). Camera and microphone need
`localhost` or HTTPS.

## Using it

- **Live**: press the orb, then just talk. Turn the camera on or drop in an image. Frames go to Gemini
  once per second; the red corners and the LIVE tag show when it is streaming.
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
| `GEMINI_API_KEY` | – | Enables Live mode and the Gemini benchmark row |
| `GEMINI_LIVE_MODEL` | `gemini-4-live` | Live model |
| `GEMINI_LIVE_VOICE` | `Kore` | Gemini prebuilt voice |
| `GEMINI_CAPTION_MODEL` | `gemini-3.5-flash-lite` | Model used by the benchmark |
| `VLM_MODEL` | `Qwen/Qwen3-VL-2B-Instruct` | Offline vision-language model |
| `STT_MODEL` | `openai/whisper-small` | Offline speech-to-text |
| `VLM_MAX_PIXELS` | `501760` | Image size cap for the offline model (lower = less VRAM) |
| `OFFLINE_PRELOAD` | `1` | Load offline models at start-up (`0` = on first question) |

## Notes and limits

- **Privacy**: Live mode sends audio and camera frames to Google. Offline mode sends nothing.
- **Session length**: Live uses context-window compression, so audio+video sessions are not cut
  at the default 2 minutes; the server also reconnects with session resumption when Gemini asks.
- **4 GB GPU**: the offline stack peaks at about 3.3 GB. Close Part 1's server before running Part 2.
- **Offline languages**: English (US/UK), Hindi, Spanish, French. The 2B model is much weaker
  outside English; Live mode is the better choice for Indian languages.
- **Licences**: Qwen3-VL (Apache-2.0), Whisper (MIT), Kokoro (Apache-2.0).
