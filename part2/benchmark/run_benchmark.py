"""Part 1 vs Part 2 captioning benchmark on the Flickr8k test split.

Systems
  lstm    Part 1: VGG16 + LSTM (modelConcat_1_89.h5), beam search width 3, raw output
  qwen    Part 2 offline: Qwen3-VL-2B-Instruct (4-bit) on the local GPU
  gemini  Part 2 online: Gemini (generate_content), needs GEMINI_API_KEY

Metrics (COCO caption toolkit): BLEU-1..4 and CIDEr-D against the 5 human captions per image,
plus caption length and seconds per image. Predictions are cached in results/preds_<system>.jsonl,
so an interrupted run resumes where it stopped.

Usage (repo root):
  .venv\\Scripts\\python part2\\benchmark\\run_benchmark.py --n 200 --systems lstm,qwen,gemini
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "torch")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "results"
IMAGE_DIRS = [ROOT / "data/flickr8k/Images", ROOT / "capstone_data_2/flickr8k/Images", ROOT / "capstone_data_3/flickr8k/Images"]
TEST_IDS = ROOT / "data/flickr8k/Flickr8k_text/Flickr_8k.testImages.txt"
CAPTIONS = ROOT / "capstone_data_2/flickr8k/captions.txt"
PROMPT = ("Write one short caption for this photo in the style of a plain photo caption: a single sentence of "
          "about 8 to 14 words describing the main subject and action. No preamble, no quotes.")
GEMINI_MODEL = os.getenv("GEMINI_CAPTION_MODEL", "gemini-3.5-flash-lite")


def norm(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9' ]+", " ", text.lower()).split())


def load_data(n: int):
    refs = defaultdict(list)
    with open(CAPTIONS, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            refs[row["image"]].append(norm(row["caption"]))
    ids = [l.strip() for l in TEST_IDS.read_text().splitlines() if l.strip()]
    found = []
    for i in ids:
        p = next((d / i for d in IMAGE_DIRS if (d / i).exists()), None)
        if p and refs.get(i):
            found.append((i, p))
    return found[:n], refs


# ---------- systems ----------
def make_lstm():
    sys.path.insert(0, str(ROOT / "webapp/backend"))
    from captioner import Captioner
    cap = Captioner()
    return lambda img: cap.caption(img, beam_width=3)


def make_qwen():
    sys.path.insert(0, str(ROOT / "part2/backend"))
    import offline_agent
    return lambda img: offline_agent.caption(img, PROMPT)


def make_gemini():
    if not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
        raise RuntimeError("GEMINI_API_KEY is not set")
    import io
    from google import genai
    from google.genai import types
    client = genai.Client()

    def run(img):
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=90)
        for attempt in range(5):
            try:
                r = client.models.generate_content(
                    model=GEMINI_MODEL,
                    contents=[types.Part.from_bytes(data=buf.getvalue(), mime_type="image/jpeg"), PROMPT])
                return (r.text or "").strip()
            except Exception as e:  # back off on rate limits
                if attempt == 4:
                    raise
                print(f"  gemini retry {attempt + 1}: {e}")
                time.sleep(2 ** attempt * 3)
    return run


SYSTEMS = {"lstm": make_lstm, "qwen": make_qwen, "gemini": make_gemini}
LABELS = {"lstm": "Part 1 · VGG16 + LSTM", "qwen": "Part 2 · Qwen3-VL-2B (local, 4-bit)",
          "gemini": f"Part 2 · Gemini ({GEMINI_MODEL})"}


def predict(name: str, items) -> dict:
    from PIL import Image
    path = OUT / f"preds_{name}.jsonl"
    done = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            d = json.loads(line)
            done[d["image"]] = d
    todo = [(i, p) for i, p in items if i not in done]
    if todo:
        fn = SYSTEMS[name]()
        with open(path, "a", encoding="utf-8") as f:
            for k, (i, p) in enumerate(todo, 1):
                t = time.perf_counter()
                text = fn(Image.open(p).convert("RGB"))
                d = {"image": i, "caption": text, "seconds": round(time.perf_counter() - t, 3)}
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
                f.flush()
                done[i] = d
                if k % 10 == 0 or k == len(todo):
                    print(f"  {name}: {k}/{len(todo)}  last: {text!r}")
        del fn
        try:
            import gc, torch
            gc.collect()
            torch.cuda.empty_cache()
        except ImportError:
            pass
    return {i: done[i] for i, _ in items}


def score(preds: dict, refs: dict) -> dict:
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.cider.cider import Cider
    gts = {i: refs[i] for i in preds}
    res = {i: [norm(d["caption"]) or "empty"] for i, d in preds.items()}
    bleu, _ = Bleu(4).compute_score(gts, res, verbose=0)
    cider, _ = Cider().compute_score(gts, res)
    secs = sorted(d["seconds"] for d in preds.values())
    return {"BLEU-1": bleu[0], "BLEU-2": bleu[1], "BLEU-3": bleu[2], "BLEU-4": bleu[3], "CIDEr": cider,
            "words": sum(len(r[0].split()) for r in res.values()) / len(res),
            "median_s": secs[len(secs) // 2], "n": len(preds)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--systems", default="lstm,qwen,gemini")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    items, refs = load_data(args.n)
    print(f"{len(items)} Flickr8k test images")

    results, preds = {}, {}
    for name in [s.strip() for s in args.systems.split(",") if s.strip()]:
        print(f"[{name}] {LABELS[name]}")
        try:
            preds[name] = predict(name, items)
            results[name] = score(preds[name], refs)
        except Exception as e:
            print(f"  skipped {name}: {type(e).__name__}: {e}")

    (OUT / "metrics.json").write_text(json.dumps({"n_images": len(items), "prompt": PROMPT, "results": results}, indent=2))
    lines = [f"# Captioning benchmark: Flickr8k test split ({len(items)} images)", "",
             "| System | BLEU-1 | BLEU-4 | CIDEr | Words | Median s/image |", "|---|---|---|---|---|---|"]
    for name, r in results.items():
        lines.append(f"| {LABELS[name]} | {r['BLEU-1']:.3f} | {r['BLEU-4']:.3f} | {r['CIDEr']:.3f} | "
                     f"{r['words']:.1f} | {r['median_s']:.2f} |")
    lines += ["", "## Examples", ""]
    for i, _ in items[:8]:
        lines.append(f"**{i}**  ")
        lines.append(f"- Human: {refs[i][0]}  ")
        for name in preds:
            lines.append(f"- {LABELS[name]}: {preds[name][i]['caption']}  ")
        lines.append("")
    (OUT / "report.md").write_text("\n".join(lines), encoding="utf-8")

    with open(OUT / "captions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image", "human_1"] + list(preds))
        for i, _ in items:
            w.writerow([i, refs[i][0]] + [preds[n][i]["caption"] for n in preds])
    print("\n".join(lines[:4 + len(results)]))
    print(f"\nWrote {OUT / 'report.md'}")


if __name__ == "__main__":
    main()
