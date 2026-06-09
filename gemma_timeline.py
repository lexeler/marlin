#!/usr/bin/env python3
"""Хронология локаций видео в 2 прохода (Gemma 4 12B через Ollama):
  Проход 1 (vision): размечает локацию каждые N секунд по кадрам.
  Проход 2 (LLM):    склеивает одинаковые в диапазоны и убирает аномалии-выбросы.

    OLLAMA_HOST=127.0.0.1:11434 python gemma_timeline.py видео.mp4 [сек_на_отрезок] [кадров]

На выходе: <видео>.локации_сырое.txt (поотрезочно) и <видео>.локации.txt (чистый таймлайн).
"""
import os, sys, time, glob, json, base64, subprocess, urllib.request

MODEL = "gemma4:12b"
HOST = "http://127.0.0.1:11434"
HERE = os.path.dirname(os.path.abspath(__file__))
_op = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # обход VPN-прокси


def probe(p):
    return float(subprocess.run(["ffprobe","-v","error","-show_entries","format=duration",
        "-of","default=nk=1:nw=1",p], capture_output=True, text=True).stdout.strip())


def frames_of(video, start, dur, n):
    tmp = os.path.join(HERE, "_tlf"); os.makedirs(tmp, exist_ok=True)
    for f in glob.glob(os.path.join(tmp,"*.jpg")): os.remove(f)
    subprocess.run(["ffmpeg","-y","-ss",str(start),"-i",video,"-t",str(dur),
        "-vf",f"fps={n/dur},scale=512:-1",os.path.join(tmp,"f_%02d.jpg")],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return sorted(glob.glob(os.path.join(tmp,"*.jpg")))[:n]


def fmt(s): return f"{int(s)//60}:{int(s)%60:02d}"


def call(payload):
    for attempt in range(10):
        req = urllib.request.Request(f"{HOST}/api/generate", data=json.dumps(payload).encode(),
                                     headers={"Content-Type":"application/json"})
        try:
            return json.loads(_op.open(req, timeout=900).read()).get("response","").strip()
        except urllib.error.HTTPError as e:
            if e.code == 503 and attempt < 9: time.sleep(8); continue
            raise


def locate(images):
    prompt = (
        f"Тебе даны {len(images)} кадров из одного короткого отрезка видео. "
        "Определи ОДНУ общую локацию — где идёт съёмка. Ответь МАКСИМАЛЬНО КОРОТКО, только тип "
        "места, 2-4 слова (примеры: «в салоне автомобиля», «улица, парковка», «внутри автосалона», "
        "«в помещении», «во дворе у гаражей»). ПРАВИЛА: не пиши названий, вывесок, брендов и имён "
        "заведений; не описывай людей и их действия; если отдельные кадры выбиваются — игнорируй их "
        "и назови ПРЕОБЛАДАЮЩУЮ локацию. Только короткое название места, без вводных слов. По-русски."
    )
    return call({"model":MODEL,"prompt":prompt,"images":images,"stream":False,"think":False,
                 "options":{"temperature":0.1,"num_predict":40}})


def cleanup(raw, n_ranges_hint):
    prompt = (
        "Ниже таймлайн локаций видео, размеченный по коротким отрезкам (одна локация на отрезок). "
        "Преобразуй его в ЧИСТЫЙ итоговый таймлайн по правилам:\n"
        "1) Склей подряд идущие одинаковые или однотипные локации в один диапазон "
        "(«в автосалоне»=«внутри автосалона»; близкие уличные — «улица/парковка/тротуар» — тоже склеивай).\n"
        "2) Убери явные аномалии: если ОДИН отрезок резко выбивается из контекста соседних и физически "
        "не мог там оказаться (например «тренажёрный зал» между «в салоне автомобиля» — ошибка "
        "распознавания или рекламная вставка), замени его на окружающую локацию.\n"
        "3) Короткие осмысленные переходы СОХРАНЯЙ (заглянули в машину на 10-20 секунд — это нормально).\n"
        "Выведи ТОЛЬКО итоговый список, по одной строке на диапазон, строго формат: «M:SS–M:SS — локация». "
        "Без пояснений.\n\nТаймлайн:\n" + raw
    )
    return call({"model":MODEL,"prompt":prompt,"stream":False,"think":False,
                 "options":{"temperature":0.1,"num_predict":max(400, n_ranges_hint*25)}})


def merge_adjacent(clean_text):
    """Детерминированно слить подряд идущие диапазоны с одинаковой локацией."""
    import re
    rows = []
    for ln in clean_text.splitlines():
        m = re.match(r"\s*(\d+:\d{2})\s*[–\-—]\s*(\d+:\d{2})\s*[—\-–:]?\s*(.+?)\s*$", ln)
        if m:
            rows.append([m.group(1), m.group(2), m.group(3).strip().rstrip(".")])
    out = []
    for r in rows:
        if out and out[-1][2].lower() == r[2].lower():
            out[-1][1] = r[1]  # продлить конец
        else:
            out.append(r)
    return "\n".join(f"{a}–{b} — {loc}" for a, b, loc in out)


def main():
    video = sys.argv[1]
    chunk = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    nfr = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    total = probe(video)
    starts = list(range(0, int(total), chunk))
    print(f"[проход 1/2] {total:.0f} c -> {len(starts)} отрезков по {chunk} c, {nfr} кадр.", flush=True)

    lines, t1 = [], time.time()
    for s in starts:
        d = min(chunk, total - s)
        imgs = [base64.b64encode(open(f,"rb").read()).decode() for f in frames_of(video,s,d,nfr)]
        loc = locate(imgs)
        line = f"[{fmt(s)}–{fmt(s+d)}] {loc}"
        lines.append(line); print("  "+line, flush=True)
    raw = "\n".join(lines)
    open(video+".локации_сырое.txt","w",encoding="utf-8").write(raw)
    print(f"[проход 1/2] готов за {time.time()-t1:.0f} c\n[проход 2/2] склейка и чистка...", flush=True)

    t2 = time.time()
    # Длинные видео чистим по окнам (одним запросом модель теряет нить на 1000+ строк)
    WIN = 80
    if len(lines) <= WIN:
        clean = cleanup(raw, len(starts))
    else:
        parts = []
        for i in range(0, len(lines), WIN):
            block = "\n".join(lines[i:i+WIN])
            parts.append(cleanup(block, WIN))
            print(f"  склейка блока {i//WIN+1}/{(len(lines)+WIN-1)//WIN}", flush=True)
        clean = "\n".join(parts)
    clean = merge_adjacent(clean)  # детерминированно сшить границы окон и любые дубли
    open(video+".локации.txt","w",encoding="utf-8").write(clean)
    print(f"[проход 2/2] готов за {time.time()-t2:.0f} c\n")
    print("="*55 + "\nЧИСТЫЙ ТАЙМЛАЙН ЛОКАЦИЙ:\n" + "="*55)
    print(clean)
    print(f"\n[файлы] сырое -> {os.path.basename(video)}.локации_сырое.txt | чистое -> {os.path.basename(video)}.локации.txt")


if __name__ == "__main__":
    main()
