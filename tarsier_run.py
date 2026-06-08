#!/usr/bin/env python3
"""Tarsier2-Recap-7b (файнтюн Qwen2-VL-7B) — детальное описание видео по сценам.

Использование:
    python tarsier_run.py видео.mp4 [кол-во_кадров]

Грузит модель в int8 (bitsandbytes), чтобы влезть в 16 ГБ VRAM.
Семплит N кадров по всему ролику и просит описать по порядку со сменой сцен.
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = "omni-research/Tarsier2-Recap-7b"
INSTRUCTION = (
    "Describe the video in detail. Narrate everything that happens in "
    "chronological order, including every scene change, location, and action."
)


def main():
    if len(sys.argv) < 2:
        print("python tarsier_run.py видео.mp4 [кадров]")
        sys.exit(1)
    video = sys.argv[1]
    nframes = int(sys.argv[2]) if len(sys.argv) > 2 else 32
    if not os.path.exists(video):
        print(f"Файл не найден: {video}")
        sys.exit(1)

    import torch
    from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
    from qwen_vl_utils import process_vision_info

    os.makedirs(os.path.join(HERE, "offload"), exist_ok=True)
    print(f"[model] загружаю {REPO} в bf16 c GPU+CPU распределением...", flush=True)
    t0 = time.time()
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        REPO, torch_dtype=torch.bfloat16,
        device_map="auto",
        max_memory={0: "12GiB", "cpu": "26GiB"},
        offload_folder=os.path.join(HERE, "offload"),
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
        gen = model.generate(**inputs, max_new_tokens=600, do_sample=False)
    out = processor.batch_decode(
        [g[len(i):] for i, g in zip(inputs.input_ids, gen)],
        skip_special_tokens=True, clean_up_tokenization_spaces=False,
    )[0]
    dt = time.time() - t1

    print("\n" + "=" * 60)
    print(f"ВРЕМЯ ИНФЕРЕНСА: {dt:.1f} c ({nframes} кадров с 120-сек клипа)")
    print("=" * 60)
    print("\n--- ОПИСАНИЕ (Tarsier2-7B, 4-bit) ---")
    print(out.strip())


if __name__ == "__main__":
    main()
