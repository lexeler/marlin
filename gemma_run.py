#!/usr/bin/env python3
"""Gemma 4 12B (Ollama) — описание видео по кадрам.

    python gemma_run.py видео.mp4 [кол-во_кадров]

Вытаскивает N кадров ffmpeg'ом, шлёт их как изображения в Ollama-API Gemma 4
и просит описать происходящее. Меряет время.
"""
import os
import sys
import time
import glob
import base64
import json
import subprocess
import urllib.request

MODEL = "gemma4:12b"
HOST = "http://127.0.0.1:11434"
HERE = os.path.dirname(os.path.abspath(__file__))

PROMPT = (
    "Это последовательность кадров из фрагмента видео (по порядку). Опиши кратко, но полно, "
    "что происходит по ходу: место действия, кто в кадре (одежда/внешность), что делают люди "
    "и смену обстановки. Без воды и общих выводов. Игнорируй водяные знаки и наложенные надписи. "
    "Пиши по-русски."
)


def extract_frames(video, n):
    tmp = os.path.join(HERE, "_frames")
    os.makedirs(tmp, exist_ok=True)
    for f in glob.glob(os.path.join(tmp, "*.jpg")):
        os.remove(f)
    dur = float(subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=nk=1:nw=1", video], capture_output=True, text=True).stdout.strip())
    fps = n / dur
    subprocess.run(
        ["ffmpeg", "-y", "-i", video, "-vf", f"fps={fps},scale=512:-1",
         os.path.join(tmp, "f_%03d.jpg")],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return sorted(glob.glob(os.path.join(tmp, "*.jpg")))


def main():
    video = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 24

    print(f"[frames] вытаскиваю {n} кадров...", flush=True)
    frames = extract_frames(video, n)
    print(f"[frames] получено {len(frames)}", flush=True)
    images = [base64.b64encode(open(f, "rb").read()).decode() for f in frames]

    payload = {
        "model": MODEL,
        "prompt": PROMPT,
        "images": images,
        "stream": False,
        "think": False,
        "options": {"temperature": 0.2, "num_predict": 400},
    }
    print(f"[infer] шлю {len(images)} кадров в {MODEL}...", flush=True)
    t1 = time.time()
    req = urllib.request.Request(
        f"{HOST}/api/generate", data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"})
    resp = json.loads(urllib.request.urlopen(req, timeout=1200).read())
    dt = time.time() - t1

    print("\n" + "=" * 60)
    print(f"ВРЕМЯ ИНФЕРЕНСА: {dt:.1f} c ({len(images)} кадров)")
    print("=" * 60)
    print("\n--- ОПИСАНИЕ (Gemma 4 12B) ---")
    print(resp.get("response", json.dumps(resp)[:500]))


if __name__ == "__main__":
    main()
