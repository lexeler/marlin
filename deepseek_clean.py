#!/usr/bin/env python3
"""Финальная чистка таймлайна через DeepSeek (семантика) + код (время).

    OR_KEY=... python deepseek_clean.py "видео.mp4.локации_сырое.txt"

1) код: канонизация синонимов + склейка + поглощение редких коротких выбросов (точное время);
2) DeepSeek: смотрит склеенные сегменты и возвращает НОМЕРА семантических аномалий
   (локация, невозможная между соседями), которые код поглощает в соседнюю;
3) код: финальная пересборка. Время берётся только из сырого файла — модель его не трогает.
"""
import os, sys, re, json, urllib.request, urllib.error
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fix_timeline import canon, to_sec, fmt   # переиспользуем канон/парс

KEY = os.environ["OR_KEY"]
MODEL = os.environ.get("DS_MODEL", "openai/gpt-oss-120b:free")  # бесплатная, 1 запрос в конце
URL = "https://openrouter.ai/api/v1/chat/completions"
_op = urllib.request.build_opener(urllib.request.ProxyHandler())  # через VPN-прокси

ABSORB_MAX_SEC = 20
RARE_TOTAL_SEC = 30


def merge(rows):
    out = []
    for a, b, lab in rows:
        if out and out[-1][2] == lab: out[-1][1] = b
        else: out.append([a, b, lab])
    return out


def deepseek_anomalies(segs):
    listing = "\n".join(
        f"{i+1}. [{fmt(a)}–{fmt(b)}] {lab} ({b-a} сек)" for i, (a, b, lab) in enumerate(segs))
    prompt = (
        "Ниже хронология локаций видео (стрим про осмотр/покупку машин: автосалоны, "
        "поездки на машине, улицы, парковки). Найди НОМЕРА сегментов, которые являются "
        "ошибочными вкраплениями — локация, которая физически НЕ могла там оказаться, резко "
        "выбивается из соседних (например «в аэропорту», «в торговом центре», «в помещении», "
        "«тренажёрный зал» на 10-20 секунд посреди «в автосалоне» — это ошибка распознавания "
        "или реклама). НЕ трогай нормальные переходы между «в салоне автомобиля», «улица, "
        "парковка», «улица города», «во дворе у гаражей», «в автосалоне», «в салоне автобуса». "
        "Ответь СТРОГО JSON-массивом номеров, например: [12, 47, 88]. Без пояснений.\n\n" + listing)
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 500, "temperature": 0, "usage": {"include": True}}
    data = json.dumps(body).encode()
    import time as _t
    r = None
    for attempt in range(6):
        try:
            req = urllib.request.Request(URL, data=data, headers={
                "Authorization": f"Bearer {KEY}", "Content-Type": "application/json"})
            r = json.loads(_op.open(req, timeout=180).read())
            if r.get("choices"): break
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as e:
            if attempt < 5: _t.sleep(4 + attempt*4); continue
            raise
    txt = r["choices"][0]["message"]["content"]
    cost = (r.get("usage") or {}).get("cost", 0.0)
    nums = [int(x) for x in re.findall(r"\d+", txt)]
    return set(n - 1 for n in nums if 1 <= n <= len(segs)), cost, txt[:200]


def main():
    path = sys.argv[1]
    chunks = []
    for ln in open(path, encoding="utf-8"):
        m = re.match(r"\s*\[(\d+:\d{2})[–\-—](\d+:\d{2})\]\s*(.+?)\s*$", ln)
        if m: chunks.append([to_sec(m.group(1)), to_sec(m.group(2)), canon(m.group(3))])

    tot = {}
    for a, b, lab in chunks: tot[lab] = tot.get(lab, 0) + (b - a)
    segs = merge(chunks)

    # деривал: поглотить редкие короткие выбросы (детерминированно)
    changed = True
    while changed:
        changed = False
        for i, (a, b, lab) in enumerate(segs):
            if (b - a) <= ABSORB_MAX_SEC and tot.get(lab, 0) < RARE_TOTAL_SEC:
                nb = (segs[i-1] if i else None), (segs[i+1] if i < len(segs)-1 else None)
                cands = [s for s in nb if s]
                if cands:
                    cand = max(cands, key=lambda s: s[1]-s[0])[2]
                    if cand != lab: segs[i][2] = cand; changed = True
        if changed: segs = merge(segs)

    # DeepSeek: семантические аномалии, что пережили деривал
    bad, cost, dbg = deepseek_anomalies(segs)
    for i in sorted(bad):
        if (segs[i][1]-segs[i][0]) <= 40:  # абсорбируем только короткие, чтоб не снести реальный блок
            nb = [s for s in ((segs[i-1] if i else None), (segs[i+1] if i < len(segs)-1 else None)) if s]
            if nb: segs[i][2] = max(nb, key=lambda s: s[1]-s[0])[2]
    segs = merge(segs)

    out = "\n".join(f"{fmt(a)}–{fmt(b)} — {lab}" for a, b, lab in segs)
    dst = path.replace("_сырое.txt", ".txt")
    open(dst, "w", encoding="utf-8").write(out)
    print(out)
    print(f"\n[DeepSeek] аномалий найдено: {len(bad)} | стоимость чистки: ${cost:.4f}")
    print(f"[итог] {len(chunks)} отрезков -> {len(segs)} диапазонов | {os.path.basename(dst)}")


if __name__ == "__main__":
    main()
