# AMD ROCm Fine-Tuning Guide

Fine-tuning small language models (1B–8B parameters) on AMD Instinct GPUs using ROCm.
Focusing on LoRA/QLoRA with Hugging Face PEFT + bitsandbytes via ROCm.

## Why This Exists

Most fine-tuning guides target NVIDIA CUDA. AMD ROCm works but the setup
differs in subtle ways — torch indices, hipBLAS vs cuBLAS, flash-attn forks.
This repo documents what actually works on MI250/MI300X.

## Supported Models

- Llama 3.2 (1B, 3B)
- Qwen 2.5 (1.5B, 7B)
- DeepSeek-Coder (1.3B, 6.7B)
- Mistral 7B

## Setup

```bash
# ROCm 6.2+ required
python -m venv venv
source venv/bin/activate

pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/rocm6.2
pip install -r requirements.txt
```

## Training

Single GPU (MI250 — 64GB HBM2e):

```bash
python train.py --model deepseek-coder-1.3b --dataset code-alpaca --output ./out
```

Multi-GPU (MI300X — 192GB HBM3):

```bash
python train.py --model llama-3.2-3b --dataset sql-create-context --output ./out --num-devices 4
```

## Inference

```bash
python inference.py --model ./out/final --prompt "create table users (id int)"
```

## Results

| Model | Method | VRAM | Tokens/sec | MI300X | Tokens/sec |
|-------|--------|------|-----------|--------|-----------|
| Llama 3.2 1B | QLoRA (4-bit) | 2.1 GB | 142 | 1.8 GB | 189 |
| Qwen 2.5 7B | LoRA (16-bit) | 17 GB | 28 | 14 GB | 41 |
| DeepSeek-Coder 6.7B | LoRA (16-bit) | 15 GB | 31 | 12 GB | 44 |

## Known Issues

- Flash attention v2 needs ROCm fork: `pip install flash-attn --no-deps`
- `hipblaslt` library path must be in `LD_LIBRARY_PATH` on some MI250 nodes
- Grad checkpointing + FSDP has a memory leak on ROCm 6.1; upgrade to 6.2
