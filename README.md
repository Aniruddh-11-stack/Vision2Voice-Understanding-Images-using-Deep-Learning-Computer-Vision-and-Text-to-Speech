# Vision2Voice

> AI-powered image understanding pipeline that bridges visual perception and spoken language — combining deep CNNs, sequence models, object detection, and text-to-speech into a single cohesive system.

[![CI](https://github.com/Aniruddh-11-stack/Vision2Voice-Understanding-Images-using-Deep-Learning-Computer-Vision-and-Text-to-Speech/actions/workflows/ci.yml/badge.svg)](https://github.com/Aniruddh-11-stack/Vision2Voice-Understanding-Images-using-Deep-Learning-Computer-Vision-and-Text-to-Speech/actions/workflows/ci.yml)
[![Docker](https://github.com/Aniruddh-11-stack/Vision2Voice-Understanding-Images-using-Deep-Learning-Computer-Vision-and-Text-to-Speech/actions/workflows/docker-build.yml/badge.svg)](https://github.com/Aniruddh-11-stack/Vision2Voice-Understanding-Images-using-Deep-Learning-Computer-Vision-and-Text-to-Speech/actions/workflows/docker-build.yml)
[![Python](https://img.shields.io/badge/python-3.9%20%7C%203.10%20%7C%203.11-blue.svg)](https://www.python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

![Vision2Voice web app](webapp/docs/webapp_laptop.png)

*A real result from `modelConcat_1_89.h5` on `capstone_data_2/flickr8k/playing_soccer.jpg`. The raw caption "little boy in red shorts kicks soccer ball in grassy field" is spoken as "A little boy in red shorts kicks **a** soccer ball in **a** grassy field."*

## Part 2: Vision2Voice Live, a voice agent that sees

![Vision2Voice Live (Part 2)](part2/docs/part2_laptop.png)

*Offline mode on an RTX 3050 laptop GPU (4 GB). Same Flickr8k photo that Part 1 called "a man spraying upon drink in front of rocky mountains"; Part 2 recognises the bike on the snowy road and answers the follow-up "Is it safe to ride there?", in about 5 seconds per turn.*

[`part2/`](part2/) replaces Part 1's one-shot caption with a **conversation**: point the camera (or drop an image), ask a question out loud, interrupt, ask a follow-up. It is a hybrid of two agents:

| Mode | Pipeline | Runs on |
|---|---|---|
| **Live** | Mic audio streams to **Azure OpenAI Realtime** (`gpt-realtime-2.1-mini`), with a camera snapshot each time you speak. It answers by voice in real time (first audio in about 2 s) and can be interrupted. OpenAI direct or Gemini Live also work. | Azure OpenAI (keys in git-ignored `part2\.env`) |
| **Offline** | **Whisper small** (speech → text) → **Qwen3-VL-2B-Instruct**, 4-bit (vision-language reasoning with conversation memory) → **Kokoro-82M** (text → speech); NLLB-200 for Hindi, Spanish and French | Your GPU only, nothing leaves the machine |

On 200 Flickr8k **test** images, the offline vision-language model, with no training on Flickr8k, beats Part 1's model that was trained on it:

| System | BLEU-4 | CIDEr |
|---|---|---|
| Part 1 · VGG16 + LSTM | 0.076 | 0.256 |
| Part 2 · Qwen3-VL-2B (local, 4-bit) | **0.166** | **0.640** |

```powershell
.\.venv\Scripts\python -m pip install -r part2\requirements.txt
.\part2\run_part2.ps1        # open http://127.0.0.1:8010
```

See [part2/README.md](part2/README.md) for the architecture, setup, the benchmark and configuration.

[![Vision2Voice Live mode on Azure OpenAI Realtime. Click for the demo video with sound](part2/docs/part2_live.png)](part2/docs/part2_live_demo.mp4)

*Live mode on Azure OpenAI Realtime, answering two spoken questions about a Flickr8k photo by voice. **▶ [Watch the demo with sound](part2/docs/part2_live_demo.mp4)**.*

<p align="center"><img src="part2/docs/part2_phone.png" alt="Vision2Voice Live on a phone" width="260" /></p>

## Part 1 web app

[`webapp/`](webapp/) is a FastAPI backend and a responsive web interface (laptop and phone) for this project's trained VGG16 + LSTM model. It adds YOLOv8 object close-ups, a grammar-polishing step that turns raw LSTM output into natural sentences, live camera narration, and speech in several accents and Indian languages.

```bash
git lfs pull --include="capstone_data_2/Saved_Models3/modelConcat_1_89.h5,capstone_data_2/caption_train_tokenizer.pkl"
cd webapp/backend && pip install -r requirements.txt && uvicorn app:app --port 8000
# open http://localhost:8000
```

See [webapp/README.md](webapp/README.md) for how the pipeline and grammar rules work, the API and configuration.

## Model Architecture

The model uses a dual-input architecture combining:
- **Image encoder**: VGG16 (4096-dim features) -> Dense(256)
- **Language model**: Embedding + LSTM (256-dim)
- **Fusion**: Concatenate -> Dense(256) -> Dense(vocab_size, softmax)

![Model Architecture](docs/model_architecture.png)

## Features

- **Image Captioning** — VGG16 + LSTM generates natural language descriptions
- **Object Detection** — YOLOv8-nano detects and crops objects in the scene
- **Ensemble Captions** — Per-crop captions combined into a coherent narration
- **Text-to-Speech** — gTTS converts captions to spoken audio (MP3)
- **Web Interface** — Streamlit app with real-time inference and audio playback
- **Web App (new)** — FastAPI + responsive UI in `webapp/`: beam-search captions, YOLO close-ups, grammar polishing, live camera, multilingual speech
- **Docker Support** — Containerised deployment with a single command
- **CI/CD Pipeline** — GitHub Actions for linting, testing, and Docker builds

## Pipeline

```
Image Input
     |
     v
VGG16 Feature Extractor  -->  4096-dim feature vector
     |
     v
Dense(256)   +   LSTM Caption Model
     |               |
     +-------+-------+
             |
             v
       Concatenate(512)
             |
             v
       Dense(256) -> Dense(vocab_size, softmax)
             |
             v
     N Generated Captions
             |
             v
   YOLOv8 Object Detection
             |
             v
     Per-crop Captioning
             |
             v
   gTTS Text-to-Speech
             |
             v
     Audio Output (MP3)
```

## Quick Start

### Prerequisites

- Python 3.9, 3.10, or 3.11
- pip or conda

### Installation

```bash
git clone https://github.com/Aniruddh-11-stack/Vision2Voice-Understanding-Images-using-Deep-Learning-Computer-Vision-and-Text-to-Speech.git
cd Vision2Voice-Understanding-Images-using-Deep-Learning-Computer-Vision-and-Text-to-Speech
pip install -r requirements.txt
```

### Run the App

```bash
streamlit run src/app.py
```

### Run with Docker

```bash
docker build -t vision2voice .
docker run -p 8501:8501 vision2voice
```

## Project Structure

```
Vision2Voice/
|
+-- src/
|   +-- vision2voice/           # Core Python package
|   |   +-- __init__.py
|   |   +-- predictor.py        # Vision2VoicePredictor (VGG16 + LSTM + YOLO)
|   |   +-- audio.py            # TextToSpeechEngine (gTTS wrapper)
|   |   +-- utils/
|   |       +-- __init__.py
|   |       +-- image_utils.py  # Preprocessing helpers
|   +-- app.py                  # Streamlit entry point
|
+-- part2/                      # Part 2: hybrid voice agent (Azure OpenAI Realtime + local VLM)
|   +-- backend/                # server.py, gemini_live.py, offline_agent.py
|   +-- frontend/               # voice-first web UI
|   +-- benchmark/              # Part 1 vs Part 2 captioning benchmark + results
|   +-- docs/                   # Screenshots
|
+-- webapp/                     # Part 1 web app: FastAPI backend + responsive web UI
|   +-- backend/
|   |   +-- app.py              # API: /api/analyze, /api/tts, /api/health
|   |   +-- captioner.py        # VGG16 + LSTM beam search + YOLOv8 crops
|   |   +-- text_polish.py      # Grammar polishing of model captions
|   |   +-- test_*.py           # pytest suite
|   +-- frontend/               # index.html, styles.css, app.js
|   +-- docs/                   # Screenshots
|
+-- tests/
|   +-- unit/                   # Fast, dependency-free unit tests
|   |   +-- test_image_utils.py
|   |   +-- test_audio.py
|   |   +-- test_predictor.py
|   +-- integration/            # Full-pipeline tests (requires model weights)
|       +-- test_pipeline.py
|
+-- docs/
|   +-- model_architecture.png
|   +-- dataset.md
|
+-- data/
|   +-- descriptions.txt        # Flickr8k image captions (3,303 entries)
|   +-- README.md
|
+-- configs/
|   +-- default.yaml            # Runtime configuration
|
+-- scripts/
|   +-- run.sh                  # Linux/macOS launcher
|   +-- run.bat                 # Windows launcher
|
+-- .flake8                     # Linter config
+-- .gitignore
+-- .pre-commit-config.yaml     # Pre-commit hooks
+-- Dockerfile
+-- docker-compose.yml
+-- requirements.txt
+-- setup.py
+-- README.md
```

## Dataset

The model is trained on [Flickr8k](https://www.kaggle.com/datasets/adityajn105/flickr8k) — 8,091 images each with 5 human-written captions.

- Training captions: `data/descriptions.txt` (3,303 entries in this repo)
- Full dataset: available on Kaggle
- Model weights: stored externally (Hugging Face Hub / GitHub Releases)

## Configuration

Edit `configs/default.yaml` to adjust runtime behaviour:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `beam_width` | 10 | Beam search width for caption generation |
| `confidence` | 0.25 | YOLOv8 detection confidence threshold |
| `max_objects` | 20 | Maximum objects to detect per image |
| `language` | en | TTS language code |

## CI / CD

| Workflow | Trigger | Description |
|----------|---------|-------------|
| CI — Lint & Test | Push / PR to main | Runs flake8, black, isort, pytest |
| Docker — Build & Push | Release tag | Builds and pushes Docker image to registry |

## Contributing

1. Fork the repo
2. Create a feature branch: `git checkout -b feature/my-feature`
3. Commit your changes: `git commit -m "feat: add my feature"`
4. Push to the branch: `git push origin feature/my-feature`
5. Open a pull request

Please run `pre-commit install` before committing to ensure code quality checks pass.

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
