#!/usr/bin/env python3
"""Разметка локаций видео через OpenRouter (Qwen VL), параллельно, с учётом стоимости.

    OR_KEY=... python qwen_or.py видео.mp4 [сек_на_отрезок] [кадров] [модель] [воркеров]

Выдаёт сырой поотрезочный файл <видео>.локации_сырое.txt (потом чистить fix_timeline.py).
"""
import os, sys, time, glob, json, base64, subprocess, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor, as_completed

KEY = os.environ["OR_KEY"]
URL = "https://openrouter.ai/api/v1/chat/completions"
HERE = os.path.dirname(os.path.abspath(__file__))
# OpenRouter — заграница: идём через системный VPN-прокси (env HTTPS_PROXY), НЕ обходим
_op = urllib.request.build_opener(urllib.request.ProxyHandler())

PROMPT = (
    "Тебе даны кадры из одного короткого отрезка видео. Определи ОДНУ общую локацию — где идёт "
    "съёмка. Ответь МАКСИМАЛЬНО КОРОТКО, только тип места, 2-4 слова (примеры: «в салоне "
    "автомобиля», «улица, парковка», «внутри автосалона», «в помещении», «во дворе у гаражей»). "
    "Не пиши названий/вывесок/брендов; не описывай людей и действия; если кадры выбиваются — "
    "назови преобладающую локацию. Только короткое название места. По-русски."
)


def fmt(s): return f"{int(s)//60}:{int(s)%60:02d}"


def frames_of(video, start, dur, n, idx):
    tmp = os.path.join(HERE, f"_or_{idx}"); os.makedirs(tmp, exist_ok=True)
    for f in glob.glob(os.path.join(tmp, "*.jpg")): os.remove(f)
    subprocess.run(["ffmpeg","-y","-ss",str(start),"-i",video,"-t",str(dur),
        "-vf",f"fps={n/dur},scale=448:-1",os.path.join(tmp,"f_%02d.jpg")],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    fs = sorted(glob.glob(os.path.join(tmp, "*.jpg")))[:n]
    out = [base64.b64encode(open(f, "rb").read()).decode() for f in fs]
    for f in glob.glob(os.path.join(tmp, "*.jpg")): os.remove(f)
    os.rmdir(tmp)
    return out


def call(model, imgs):
    content = [{"type":"image_url","image_url":{"url":f"data:image/jpeg;base64,{b}"}} for b in imgs]
    content.append({"type":"text","text":PROMPT})
    body = {"model":model,"messages":[{"role":"user","content":content}],
            "max_tokens":40,"temperature":0.1,"usage":{"include":True}}
    data = json.dumps(body).encode()
    for attempt in range(8):
        req = urllib.request.Request(URL, data=data, headers={
            "Authorization":f"Bearer {KEY}","Content-Type":"application/json",
            "HTTP-Referer":"https://local","X-Title":"loc-timeline"})
        try:
            r = json.loads(_op.open(req, timeout=120).read())
            txt = r["choices"][0]["message"]["content"].strip()
            cost = (r.get("usage") or {}).get("cost", 0.0)
            return txt, cost
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 524) and attempt < 7:
                time.sleep(3 + attempt*4); continue
            raise
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if attempt < 7:
                time.sleep(3 + attempt*4); continue
            raise


def main():
    video = sys.argv[1]
    chunk = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    nfr = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    model = sys.argv[4] if len(sys.argv) > 4 else "qwen/qwen3-vl-32b-instruct"
    workers = int(sys.argv[5]) if len(sys.argv) > 5 else 8

    import re, threading
    dur_total = float(subprocess.run(["ffprobe","-v","error","-show_entries","format=duration",
        "-of","default=nk=1:nw=1",video], capture_output=True, text=True).stdout.strip())
    starts = list(range(0, int(dur_total), chunk))
    raw_path = video + ".локации_сырое.txt"

    # докачка: подхватываем уже размеченные отрезки из существующего файла
    results = {}  # start_sec -> (dur, label)
    if os.path.exists(raw_path):
        for ln in open(raw_path, encoding="utf-8"):
            m = re.match(r"\s*\[(\d+):(\d{2})[–\-—](\d+):(\d{2})\]\s*(\S.*?)\s*$", ln)
            if m:
                s = int(m.group(1))*60+int(m.group(2)); e = int(m.group(3))*60+int(m.group(4))
                results[s] = (e-s, m.group(5))
    # валидны только те start, что входят в нашу сетку
    results = {s:v for s,v in results.items() if s in starts}
    todo = [s for s in starts if s not in results]
    print(f"[OR] {dur_total:.0f} c -> {len(starts)} отрезков | модель {model} | {workers} воркеров", flush=True)
    if results:
        print(f"[докачка] уже есть {len(results)}, осталось разметить {len(todo)}", flush=True)
    if not todo:
        print("[OR] всё уже размечено — файл готов."); return

    total_cost = [0.0]; done = [0]; lock = threading.Lock(); t0 = time.time()

    def work(start):
        d = min(chunk, dur_total - start)
        imgs = frames_of(video, start, d, nfr, start)
        txt, cost = call(model, imgs)
        return start, d, txt, cost

    def _write(v, sts, res):
        lines = [f"[{fmt(s)}–{fmt(s+res[s][0])}] {res[s][1]}" for s in sts if s in res]
        open(v+".локации_сырое.txt","w",encoding="utf-8").write("\n".join(lines))

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(work, s) for s in todo]
        for f in as_completed(futs):
            start, d, txt, cost = f.result()
            with lock:
                results[start] = (d, txt); total_cost[0] += cost; done[0] += 1
                n = done[0]
            if n % 25 == 0 or n == len(todo):
                with lock: _write(video, starts, results)  # инкрементальное сохранение
                el = time.time()-t0
                print(f"  {n}/{len(todo)} | ${total_cost[0]:.4f} | {el:.0f}c | "
                      f"осталось ~{el/n*(len(todo)-n):.0f}c", flush=True)

    _write(video, starts, results)
    print(f"\n[ГОТОВО] размечено {len(results)}/{len(starts)} за {time.time()-t0:.0f} c | "
          f"ФАКТ. СТОИМОСТЬ ЭТОГО ПРОГОНА: ${total_cost[0]:.4f}")
    print(f"[файл] {os.path.basename(raw_path)}")


if __name__ == "__main__":
    main()
