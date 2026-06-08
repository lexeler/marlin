#!/usr/bin/env python3
"""Qwen3-VL-4B по чанкам: режет видео на отрезки, описывает каждый, склеивает в хронологию.

Запуск (оптимальный конфиг зашит в дефолты — ~23 c инференса на 2-мин видео):
    cd /home/lexeler/marlin
    FORCE_QWENVL_VIDEO_READER=decord ./venv/bin/python chunk_run.py видео.mp4 [сек_на_чанк]

Подбор (08.06.2026): 16 кадров / max_pixels=151200 (полное разр.) / max_tok=260 / сжатый промпт.
Рычаги через env: NFRAMES, MAXPIX, MAXTOK. Главный рычаг скорости — MAXTOK (декод доминирует);
полное разрешение критично для чтения вывесок/ценников (правильно читает «LADA»).
Результат печатается и пишется в <видео>.описание.txt рядом с исходником.
"""
import os
import sys
import time
import subprocess

REPO = "Qwen/Qwen3-VL-4B-Instruct"
HERE = os.path.dirname(os.path.abspath(__file__))


def probe_duration(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=nk=1:nw=1", path],
        capture_output=True, text=True,
    ).stdout.strip()
    return float(out)


def cut(src, start, dur, idx):
    out = os.path.join(HERE, f"_chunk_{idx}.mp4")
    subprocess.run(
        ["ffmpeg", "-y", "-ss", str(start), "-i", src, "-t", str(dur),
         "-r", "25", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
         "-pix_fmt", "yuv420p", "-an", out],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    return out


def fmt(sec):
    return f"{int(sec)//60}:{int(sec)%60:02d}"


def main():
    if len(sys.argv) < 2:
        print("Использование: python chunk_run.py видео.mp4 [сек_на_чанк]")
        sys.exit(1)
    video = sys.argv[1]
    if not os.path.exists(video):
        print(f"Файл не найден: {video}")
        sys.exit(1)
    chunk_sec = int(sys.argv[2]) if len(sys.argv) > 2 else 30
    nframes = int(os.environ.get("NFRAMES", sys.argv[3] if len(sys.argv) > 3 else 16))
    max_pixels = int(os.environ.get("MAXPIX", 360 * 420))
    max_tok = int(os.environ.get("MAXTOK", 260))
    print(f"[cfg] chunk={chunk_sec}c nframes={nframes} max_pixels={max_pixels} max_tok={max_tok}", flush=True)

    import torch
    from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
    from qwen_vl_utils import process_vision_info

    print(f"[model] загружаю {REPO} (bf16)...", flush=True)
    t0 = time.time()
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        REPO, torch_dtype=torch.bfloat16, device_map={"": "cuda"},
        attn_implementation="sdpa", low_cpu_mem_usage=True,
    )
    processor = AutoProcessor.from_pretrained(REPO)
    print(f"[model] готова за {time.time() - t0:.1f} c", flush=True)

    total = probe_duration(video)
    starts = [s for s in range(0, int(total), chunk_sec)]
    print(f"[info] видео {total:.0f} c -> {len(starts)} чанков по {chunk_sec} c\n", flush=True)

    pieces = []
    t_inf = 0.0
    for i, start in enumerate(starts):
        dur = min(chunk_sec, total - start)
        clip = cut(video, start, dur, i)
        prompt = (
            f"Это отрезок видео с {fmt(start)} по {fmt(start+dur)}. Кратко, но полно перечисли "
            "по порядку ключевые события: место действия, кто в кадре (коротко — одежда/внешность), "
            "что делают люди и смену обстановки. 3–5 предложений, без воды, без повторов, "
            "без общих выводов. НЕ упоминай водяные знаки, логотипы стрима, время на экране и "
            "наложенные надписи. Пиши по-русски."
        )
        messages = [{"role": "user", "content": [
            {"type": "video", "video": clip, "nframes": nframes, "max_pixels": max_pixels},
            {"type": "text", "text": prompt},
        ]}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        _, video_inputs = process_vision_info(messages)
        inputs = processor(text=[text], images=None, videos=video_inputs,
                           padding=True, return_tensors="pt").to("cuda")
        t1 = time.time()
        with torch.no_grad():
            gen = model.generate(**inputs, max_new_tokens=max_tok, do_sample=False,
                                 repetition_penalty=1.1, no_repeat_ngram_size=3)
        out = processor.batch_decode(
            [g[len(inp):] for inp, g in zip(inputs.input_ids, gen)],
            skip_special_tokens=True, clean_up_tokenization_spaces=False,
        )[0].strip()
        dt = time.time() - t1
        t_inf += dt
        os.remove(clip)
        label = f"[{fmt(start)}–{fmt(start+dur)}]"
        print(f"{label} ({dt:.1f} c):\n{out}\n", flush=True)
        pieces.append(f"{label} {out}")

    print("=" * 60)
    print(f"ИТОГО инференс: {t_inf:.1f} c на {len(starts)} чанков")
    print("=" * 60)

    out_path = video + ".описание.txt"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n\n".join(pieces))
    print(f"[saved] описание -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
