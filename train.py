#!/usr/bin/env python3
"""Fine-tune small LLMs on AMD ROCm using LoRA/QLoRA."""

import yaml
import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    BitsAndBytesConfig,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer
import argparse


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def build_model(cfg: dict):
    quant = cfg["model"]
    bnb = BitsAndBytesConfig(
        load_in_4bit=quant["load_in_4bit"],
        bnb_4bit_compute_dtype=getattr(torch, quant["bnb_4bit_compute_dtype"]),
        bnb_4bit_quant_type=quant["bnb_4bit_quant_type"],
    )

    model = AutoModelForCausalLM.from_pretrained(
        quant["name"],
        quantization_config=bnb,
        device_map="auto",
        trust_remote_code=True,
        use_cache=False,
    )
    model = prepare_model_for_kbit_training(model)
    return model


def build_lora(cfg: dict, model) -> torch.nn.Module:
    lora_cfg = cfg["lora"]
    peft_config = LoraConfig(
        r=lora_cfg["r"],
        lora_alpha=lora_cfg["alpha"],
        lora_dropout=lora_cfg["dropout"],
        target_modules=lora_cfg["target_modules"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    return get_peft_model(model, peft_config)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--model", help="override model name")
    parser.add_argument("--dataset", help="override dataset name")
    parser.add_argument("--output", default="./out")
    parser.add_argument("--num-devices", type=int, default=1)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.model:
        cfg["model"]["name"] = args.model
    if args.dataset:
        cfg["dataset"]["name"] = args.dataset

    print(f"Loading model: {cfg['model']['name']}")
    model = build_model(cfg)
    model = build_lora(cfg, model)
    model.print_trainable_parameters()

    tokenizer = AutoTokenizer.from_pretrained(cfg["model"]["name"])
    tokenizer.pad_token = tokenizer.eos_token

    print(f"Loading dataset: {cfg['dataset']['name']}")
    dataset = load_dataset(
        cfg["dataset"]["name"],
        split=cfg["dataset"]["train_split"],
    )

    train_cfg = cfg["training"]
    training_args = TrainingArguments(
        output_dir=args.output,
        per_device_train_batch_size=train_cfg["per_device_batch_size"],
        gradient_accumulation_steps=train_cfg["gradient_accumulation_steps"],
        learning_rate=train_cfg["learning_rate"],
        num_train_epochs=train_cfg["num_epochs"],
        logging_steps=train_cfg["logging_steps"],
        save_steps=train_cfg["save_steps"],
        warmup_ratio=train_cfg["warmup_ratio"],
        optim=train_cfg["optim"],
        bf16=torch.cuda.is_available(),
        logging_dir=f"{args.output}/logs",
        report_to="wandb",
        ddp_find_unused_parameters=False if args.num_devices > 1 else None,
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        tokenizer=tokenizer,
        max_seq_length=train_cfg["max_seq_length"],
        dataset_text_field=cfg["dataset"]["text_column"],
    )

    print("Starting training...")
    trainer.train()
    trainer.save_model(args.output)
    tokenizer.save_pretrained(args.output)
    print(f"Model saved to {args.output}")


if __name__ == "__main__":
    main()
