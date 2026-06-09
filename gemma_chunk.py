#!/usr/bin/env python3
"""Gemma 4 12B (Ollama) по чанкам: 6 кадров на 30-сек кусок, склейка в хронологию.

    OLLAMA_HOST=127.0.0.1:11434 python gemma_chunk.py видео.mp4 [сек_на_чанк] [кадров_на_чанк]

Предел Ollama 0.30.7 на 16 ГБ VRAM — ~6-8 кадров на запрос (больше = 503/OOM).
Запросы строго ПОСЛЕДОВАТЕЛЬНЫЕ (слот один). think отключён (иначе пустой ответ).
"""
import os
import sys
import time
import glob
import json
import base64
import subprocess
import urllib.request

MODEL = "gemma4:12b"
HOST = os.environ.get("OLLAMA_HOST_URL", "http://127.0.0.1:11434")
HERE = os.path.dirname(os.path.abspath(__file__))

# ВАЖНО: обходим системный HTTP(S)_PROXY — иначе localhost-запросы к Ollama уходят
# в VPN-прокси (urllib не понимает CIDR 127.0.0.0/8 в no_proxy) и ловят 503.
_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def probe(path):
    return float(subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=nk=1:nw=1", path], capture_output=True, text=True).stdout.strip())


def frames_of(video, start, dur, n):
    tmp = os.path.join(HERE, "_gf")
    os.makedirs(tmp, exist_ok=True)
    for f in glob.glob(os.path.join(tmp, "*.jpg")):
        os.remove(f)
    subprocess.run(
        ["ffmpeg", "-y", "-ss", str(start), "-i", video, "-t", str(dur),
         "-vf", f"fps={n/dur},scale=512:-1", os.path.join(tmp, "f_%02d.jpg")],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return sorted(glob.glob(os.path.join(tmp, "*.jpg")))[:n]


def fmt(s):
    return f"{int(s)//60}:{int(s)%60:02d}"


def ask(images, prompt):
    payload = {"model": MODEL, "prompt": prompt, "images": images, "stream": False,
               "think": False, "options": {"temperature": 0.2, "num_predict": 300}}
    for attempt in range(10):
        req = urllib.request.Request(f"{HOST}/api/generate", data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            return json.loads(_opener.open(req, timeout=1200).read()).get("response", "").strip()
        except urllib.error.HTTPError as e:
            if e.code == 503 and attempt < 9:
                time.sleep(10)  # слот занят/модель грузится — подождать и повторить
                continue
            raise


def main():
    video = sys.argv[1]
    chunk_sec = int(sys.argv[2]) if len(sys.argv) > 2 else 30
    nframes = int(sys.argv[3]) if len(sys.argv) > 3 else 6

    total = probe(video)
    starts = list(range(0, int(total), chunk_sec))
    print(f"[info] видео {total:.0f} c -> {len(starts)} чанков по {chunk_sec} c, {nframes} кадров/чанк\n", flush=True)

    t_all = 0.0
    for start in starts:
        dur = min(chunk_sec, total - start)
        fs = frames_of(video, start, dur, nframes)
        imgs = [base64.b64encode(open(f, "rb").read()).decode() for f in fs]
        prompt = (
            f"Это {len(imgs)} кадров из отрезка видео ({fmt(start)}–{fmt(start+dur)}), по порядку. "
            "Кратко, но полно опиши, что происходит: место действия, кто в кадре (одежда/внешность), "
            "что делают люди, смену обстановки. 2-4 предложения, без воды, без общих выводов. "
            "Игнорируй водяные знаки и наложенные надписи. По-русски."
        )
        t1 = time.time()
        out = ask(imgs, prompt)
        dt = time.time() - t1
        t_all += dt
        print(f"[{fmt(start)}–{fmt(start+dur)}] ({dt:.1f} c, {len(imgs)} кадр.):\n{out}\n", flush=True)

    print("=" * 60)
    print(f"ИТОГО инференс: {t_all:.1f} c на {len(starts)} чанков")
    print("=" * 60)


if __name__ == "__main__":
    main()
