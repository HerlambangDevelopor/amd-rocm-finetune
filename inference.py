#!/usr/bin/env python3
"""Lightweight inference for LoRA-tuned models on AMD ROCm."""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import argparse
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Base model name or path")
    parser.add_argument("--lora", help="LoRA adapter path (optional)")
    parser.add_argument("--prompt", default="Hello")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()

    print(f"Loading base model: {args.model}")
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )

    if args.lora:
        print(f"Loading LoRA adapter: {args.lora}")
        model = PeftModel.from_pretrained(model, args.lora)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.pad_token = tokenizer.eos_token

    inputs = tokenizer(args.prompt, return_tensors="pt").to(model.device)

    if args.benchmark:
        # Warmup
        _ = model.generate(**inputs, max_new_tokens=32)
        torch.cuda.synchronize()

        # Benchmark
        total_tokens = 0
        start = time.perf_counter()
        for _ in range(5):
            out = model.generate(
                **inputs,
                max_new_tokens=args.max_tokens,
                temperature=args.temperature,
                do_sample=True,
            )
            torch.cuda.synchronize()
            total_tokens += out.shape[1] - inputs.input_ids.shape[1]
        elapsed = time.perf_counter() - start
        print(f"\nTokens generated: {total_tokens}")
        print(f"Time: {elapsed:.2f}s")
        print(f"Throughput: {total_tokens / elapsed:.1f} tok/s")
    else:
        with torch.inference_mode():
            out = model.generate(
                **inputs,
                max_new_tokens=args.max_tokens,
                temperature=args.temperature,
                do_sample=True,
            )
        print(tokenizer.decode(out[0], skip_special_tokens=True))


if __name__ == "__main__":
    main()
