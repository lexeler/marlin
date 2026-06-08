#!/usr/bin/env python3
"""Qwen3-VL-4B-Instruct — детальное описание видео по сценам. Чистый bf16, без квантизации.

Использование:
    python qwen_run.py видео.mp4 [кол-во_кадров]
"""
import os
import sys
import time

REPO = "Qwen/Qwen3-VL-4B-Instruct"
INSTRUCTION = (
    "Это ФРАГМЕНТ большого видео, а не законченный ролик — не делай общих выводов про "
    "«видео в целом» и не пиши заключений. Твоя задача — максимально подробно и строго "
    "ПО ПОРЯДКУ зафиксировать ВСЁ, что происходит в этом отрезке. "
    "Начни с САМОГО НАЧАЛА — с первых секунд и первого кадра — и веди описание "
    "последовательно до конца, ничего в начале не пропуская. "
    "Опиши детально: каждую сцену и смену обстановки, место действия, всех людей "
    "(внешность, одежда, что делают), их действия и перемещения, предметы вокруг. "
    "НЕ описывай водяные знаки, логотипы стрима, таймер/время на экране и любые "
    "наложенные поверх картинки надписи — их полностью игнорируй. "
    "Пиши развёрнуто, последовательно, не повторяйся."
)


def main():
    if len(sys.argv) < 2:
        print("python qwen_run.py видео.mp4 [кадров]")
        sys.exit(1)
    video = sys.argv[1]
    nframes = int(sys.argv[2]) if len(sys.argv) > 2 else 24
    if not os.path.exists(video):
        print(f"Файл не найден: {video}")
        sys.exit(1)

    import torch
    from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
    from qwen_vl_utils import process_vision_info

    print(f"[model] загружаю {REPO} в bf16 (без квантизации)...", flush=True)
    t0 = time.time()
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        REPO, torch_dtype=torch.bfloat16, device_map={"": "cuda"},
        attn_implementation="sdpa", low_cpu_mem_usage=True,
    )
    processor = AutoProcessor.from_pretrained(REPO)
    print(f"[model] готова за {time.time() - t0:.1f} c", flush=True)

    messages = [{
        "role": "user",
        "content": [
            {"type": "video", "video": video, "nframes": nframes, "max_pixels": 360 * 420},
            {"type": "text", "text": INSTRUCTION},
        ],
    }]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text], images=image_inputs, videos=video_inputs,
        padding=True, return_tensors="pt",
    ).to("cuda")

    print(f"[infer] обрабатываю ({nframes} кадров)...", flush=True)
    t1 = time.time()
    with torch.no_grad():
        gen = model.generate(
            **inputs, max_new_tokens=1200, do_sample=False,
            repetition_penalty=1.1, no_repeat_ngram_size=3,
        )
    out = processor.batch_decode(
        [g[len(i):] for i, g in zip(inputs.input_ids, gen)],
        skip_special_tokens=True, clean_up_tokenization_spaces=False,
    )[0]
    dt = time.time() - t1

    print("\n" + "=" * 60)
    print(f"ВРЕМЯ ИНФЕРЕНСА: {dt:.1f} c ({nframes} кадров)")
    print("=" * 60)
    print("\n--- ОПИСАНИЕ (Qwen3-VL-4B) ---")
    print(out.strip())


if __name__ == "__main__":
    main()
