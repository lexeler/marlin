#!/usr/bin/env python3
"""Прогон Marlin-2B по первым 2 минутам видео.

Использование:
    python run_marlin.py /путь/к/видео.mp4 [секунд_от_начала]

По умолчанию берёт первые 120 секунд. Вырезает их ffmpeg'ом в clip_2min.mp4,
потом запускает caption-режим и печатает Scene + события с таймкодами.
"""
import os
import sys
import time
import subprocess

# Параметры препроцессинга видео должны быть выставлены ДО импорта transformers
os.environ.setdefault("FPS", "2.0")
os.environ.setdefault("FPS_MAX_FRAMES", "240")
os.environ.setdefault("VIDEO_MAX_PIXELS", "200704")

HERE = os.path.dirname(os.path.abspath(__file__))


def cut_first_seconds(src: str, seconds: int) -> str:
    out = os.path.join(HERE, "clip_2min.mp4")
    cmd = [
        "ffmpeg", "-y", "-i", src,
        "-t", str(seconds),
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
        "-an",  # звук не нужен модели
        out,
    ]
    print(f"[ffmpeg] вырезаю первые {seconds} c из {src} ...", flush=True)
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(f"[ffmpeg] готово: {out}", flush=True)
    return out


def main():
    if len(sys.argv) < 2:
        print("Укажи путь к видео: python run_marlin.py /путь/видео.mp4 [секунд]")
        sys.exit(1)
    src = sys.argv[1]
    seconds = int(sys.argv[2]) if len(sys.argv) > 2 else 120
    if not os.path.exists(src):
        print(f"Файл не найден: {src}")
        sys.exit(1)

    clip = cut_first_seconds(src, seconds)

    print("[model] загружаю Marlin-2B (первый раз качает ~5 ГБ с HuggingFace)...", flush=True)
    import torch
    from transformers import AutoModelForCausalLM

    t0 = time.time()
    marlin = AutoModelForCausalLM.from_pretrained(
        "NemoStation/Marlin-2B",
        trust_remote_code=True,
        dtype=torch.bfloat16,
        device_map={"": "cuda"},
    )
    print(f"[model] загружена за {time.time() - t0:.1f} c", flush=True)

    print("[infer] обрабатываю клип...", flush=True)
    t1 = time.time()
    result = marlin.caption(clip)
    dt = time.time() - t1

    print("\n" + "=" * 60)
    print(f"ВРЕМЯ ИНФЕРЕНСА: {dt:.1f} c на {seconds}-секундный клип")
    print("=" * 60)
    print("\n--- SCENE ---")
    print(result.get("scene", "(нет)"))
    print("\n--- СОБЫТИЯ (таймкоды) ---")
    for ev in result.get("events", []):
        print(f"<{ev['start']:.1f} - {ev['end']:.1f}> {ev['description']}")
    print("\n--- ПОЛНЫЙ CAPTION ---")
    print(result.get("caption", "(нет)"))


if __name__ == "__main__":
    main()
