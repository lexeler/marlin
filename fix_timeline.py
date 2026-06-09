#!/usr/bin/env python3
"""Детерминированная чистка сырого таймлайна локаций (без LLM — таймкоды точные).

    python fix_timeline.py "видео.mp4.локации_сырое.txt"

1) канонизирует синонимы локаций;
2) считает суммарную длительность каждой локации;
3) поглощает короткие выбросы РЕДКИХ локаций (вкрапление на 10-20 с, которого почти нет в видео,
   = ошибка распознавания/реклама) в соседнюю; повторяющиеся локации сохраняет;
4) склеивает подряд идущие одинаковые в диапазоны.
Время берётся ТОЛЬКО из сырого файла (код), модель к нему не прикасается.
"""
import re, sys, os

ABSORB_MAX_SEC = 20      # выброс длиной <= этого можно поглотить
RARE_TOTAL_SEC = 30      # локация считается "редкой" (шум), если её всего < этого по видео


def canon(label):
    s = label.strip().rstrip(".").lower()
    if "автобус" in s:                                   return "в салоне автобуса"
    if "автосалон" in s or "дилер" in s or "шоурум" in s or "шоу-рум" in s:
        return "в автосалоне"
    if "автосервис" in s or "сервисн" in s:              return "в автосервисе"
    if "моторн" in s or "капот" in s:                    return "у автомобиля (моторный отсек)"
    if "салоне автомоб" in s or "за рулём" in s or "за рулем" in s or s == "в машине":
        return "в салоне автомобиля"
    if "гараж" in s or "двор" in s:                      return "во дворе у гаражей"
    if "улица города" in s or "улице города" in s or ("город" in s and "улиц" in s):
        return "улица города"
    if "улиц" in s or "парковк" in s or "тротуар" in s or "стоянк" in s:
        return "улица, парковка"
    if "торгов" in s or "магазин" in s or "тц" == s:     return "в торговом центре"
    if "аэропорт" in s:                                  return "в аэропорту"
    if "помещени" in s or "офис" in s or "студи" in s or "ресепшн" in s:
        return "в помещении"
    return label.strip().rstrip(".")


def to_sec(t):
    m, s = t.split(":"); return int(m) * 60 + int(s)


def fmt(sec):
    return f"{sec//60}:{sec%60:02d}"


def main():
    path = sys.argv[1]
    chunks = []  # (start_sec, end_sec, label)
    for ln in open(path, encoding="utf-8"):
        m = re.match(r"\s*\[(\d+:\d{2})[–\-—](\d+:\d{2})\]\s*(.+?)\s*$", ln)
        if m:
            chunks.append([to_sec(m.group(1)), to_sec(m.group(2)), canon(m.group(3))])
    if not chunks:
        print("пустой/непарсируемый файл"); return

    # суммарная длительность каждой локации
    tot = {}
    for a, b, lab in chunks:
        tot[lab] = tot.get(lab, 0) + (b - a)

    # склейка в сегменты
    def merge(rows):
        out = []
        for a, b, lab in rows:
            if out and out[-1][2] == lab:
                out[-1][1] = b
            else:
                out.append([a, b, lab])
        return out

    segs = merge(chunks)

    # поглощение коротких выбросов редких локаций
    changed = True
    while changed:
        changed = False
        for i, (a, b, lab) in enumerate(segs):
            if (b - a) <= ABSORB_MAX_SEC and tot.get(lab, 0) < RARE_TOTAL_SEC:
                # заменить на соседа (предпочтительно более длинного)
                prev = segs[i-1] if i > 0 else None
                nxt = segs[i+1] if i < len(segs)-1 else None
                cand = None
                if prev and nxt:
                    cand = prev[2] if (prev[1]-prev[0]) >= (nxt[1]-nxt[0]) else nxt[2]
                elif prev: cand = prev[2]
                elif nxt:  cand = nxt[2]
                if cand and cand != lab:
                    segs[i][2] = cand; changed = True
        if changed:
            segs = merge(segs)

    out = "\n".join(f"{fmt(a)}–{fmt(b)} — {lab}" for a, b, lab in segs)
    dst = path.replace("_сырое.txt", ".txt")
    open(dst, "w", encoding="utf-8").write(out)
    print(out)
    print(f"\n[итог] {len(chunks)} отрезков -> {len(segs)} диапазонов | файл: {os.path.basename(dst)}")


if __name__ == "__main__":
    main()
