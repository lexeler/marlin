#!/usr/bin/env python3
"""Gemma 4 12B — ЛОКАЦИИ по кадрам: где происходит действие, по отрезкам.

    OLLAMA_HOST=127.0.0.1:11434 python gemma_loc.py видео.mp4 [сек_на_чанк] [кадров]

Фокус только на МЕСТЕ/обстановке (не на людях и действиях) — устойчиво к панорамам на лица.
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
HOST = "http://127.0.0.1:11434"
HERE = os.path.dirname(os.path.abspath(__file__))
_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # обход VPN-прокси


def probe(p):
    return float(subprocess.run(["ffprobe","-v","error","-show_entries","format=duration",
        "-of","default=nk=1:nw=1",p], capture_output=True, text=True).stdout.strip())


def frames_of(video, start, dur, n):
    tmp = os.path.join(HERE, "_lf"); os.makedirs(tmp, exist_ok=True)
    for f in glob.glob(os.path.join(tmp,"*.jpg")): os.remove(f)
    subprocess.run(["ffmpeg","-y","-ss",str(start),"-i",video,"-t",str(dur),
        "-vf",f"fps={n/dur},scale=512:-1",os.path.join(tmp,"f_%02d.jpg")],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return sorted(glob.glob(os.path.join(tmp,"*.jpg")))[:n]


def fmt(s): return f"{int(s)//60}:{int(s)%60:02d}"


def ask(images, prompt):
    payload = {"model":MODEL,"prompt":prompt,"images":images,"stream":False,
               "think":False,"options":{"temperature":0.1,"num_predict":40}}
    for attempt in range(10):
        req = urllib.request.Request(f"{HOST}/api/generate", data=json.dumps(payload).encode(),
                                     headers={"Content-Type":"application/json"})
        try:
            return json.loads(_opener.open(req, timeout=600).read()).get("response","").strip()
        except urllib.error.HTTPError as e:
            if e.code == 503 and attempt < 9: time.sleep(8); continue
            raise


def main():
    video = sys.argv[1]
    chunk_sec = int(sys.argv[2]) if len(sys.argv) > 2 else 15
    nframes = int(sys.argv[3]) if len(sys.argv) > 3 else 5
    total = probe(video)
    starts = list(range(0, int(total), chunk_sec))
    print(f"[info] {total:.0f} c -> {len(starts)} отрезков по {chunk_sec} c, {nframes} кадр.\n", flush=True)
    t_all = 0.0
    for start in starts:
        dur = min(chunk_sec, total - start)
        imgs = [base64.b64encode(open(f,"rb").read()).decode() for f in frames_of(video,start,dur,nframes)]
        prompt = (
            f"Тебе даны {len(imgs)} кадров из одного короткого отрезка видео. "
            "Определи ОДНУ общую локацию — где идёт съёмка. "
            "Ответь МАКСИМАЛЬНО КОРОТКО, только тип места, 2-4 слова "
            "(примеры: «в салоне автомобиля», «улица, парковка», «внутри автосалона», "
            "«в помещении», «во дворе у гаражей»). "
            "ПРАВИЛА: не пиши названий, вывесок, брендов и имён заведений; "
            "не описывай людей и их действия; "
            "если отдельные кадры выбиваются (камера дёрнулась, мелькнул посторонний кадр) — "
            "игнорируй их и назови ПРЕОБЛАДАЮЩУЮ локацию отрезка. "
            "Только короткое название места, без вводных слов вроде «Действие происходит». По-русски."
        )
        t1 = time.time(); out = ask(imgs, prompt); dt = time.time()-t1; t_all += dt
        print(f"[{fmt(start)}–{fmt(start+dur)}] {out}", flush=True)
    print(f"\n{'='*50}\nИТОГО инференс: {t_all:.1f} c\n{'='*50}", flush=True)


if __name__ == "__main__":
    main()
