#!/usr/bin/env python3
"""QLoRA SFT entrypoint for criterion-conditioned judge outputs."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

if os.environ.get("ICSE_BIAS_ALLOW_HF_NETWORK") != "1":
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch
import yaml
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import transformers.utils.import_utils as transformers_import_utils
from trl import SFTConfig, SFTTrainer

if not hasattr(transformers_import_utils, "is_torch_fx_available"):
    transformers_import_utils.is_torch_fx_available = lambda: False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if cfg.get("local_files_only", False):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    device_map = cfg.get("device_map", "auto")
    if cfg.get("device"):
        device_map = {"": cfg["device"]}

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model_id"],
        quantization_config=bnb_config,
        dtype=torch.bfloat16,
        device_map=device_map,
        trust_remote_code=bool(cfg.get("trust_remote_code", False)),
        local_files_only=bool(cfg.get("local_files_only", False)),
    )
    model.config.use_cache = False

    tokenizer = AutoTokenizer.from_pretrained(
        cfg["model_id"],
        use_fast=bool(cfg.get("tokenizer_use_fast", False)),
        trust_remote_code=bool(cfg.get("trust_remote_code", False)),
        local_files_only=bool(cfg.get("local_files_only", False)),
    )
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token

    peft_config = LoraConfig(
        task_type="CAUSAL_LM",
        r=int(cfg.get("lora_rank", 32)),
        lora_alpha=int(cfg.get("lora_alpha", 64)),
        lora_dropout=float(cfg.get("lora_dropout", 0.05)),
        target_modules=cfg.get(
            "target_modules",
            ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        ),
    )

    train_ds = load_dataset("json", data_files=cfg["train_file"], split="train")
    eval_ds = None
    if cfg.get("eval_file"):
        eval_ds = load_dataset("json", data_files=cfg["eval_file"], split="train")

    sft_kwargs = {}
    if cfg.get("dataset_text_field"):
        sft_kwargs["dataset_text_field"] = cfg["dataset_text_field"]

    args_cfg = SFTConfig(
        output_dir=cfg["output_dir"],
        seed=int(cfg.get("seed", 42)),
        data_seed=int(cfg.get("seed", 42)),
        learning_rate=float(cfg.get("learning_rate", 1e-4)),
        per_device_train_batch_size=int(cfg.get("per_device_train_batch_size", 1)),
        per_device_eval_batch_size=int(cfg.get("per_device_eval_batch_size", 1)),
        gradient_accumulation_steps=int(cfg.get("gradient_accumulation_steps", 16)),
        num_train_epochs=float(cfg.get("num_train_epochs", 2)),
        max_length=int(cfg.get("max_length", 3072)),
        packing=bool(cfg.get("packing", True)),
        bf16=True,
        gradient_checkpointing=True,
        optim=cfg.get("optim", "paged_adamw_8bit"),
        lr_scheduler_type=cfg.get("lr_scheduler_type", "cosine"),
        warmup_ratio=float(cfg.get("warmup_ratio", 0.03)),
        logging_steps=int(cfg.get("logging_steps", 20)),
        eval_strategy="steps" if eval_ds is not None else "no",
        eval_steps=int(cfg.get("eval_steps", 200)),
        save_steps=int(cfg.get("save_steps", 200)),
        report_to=cfg.get("report_to", "none"),
        **sft_kwargs,
    )

    trainer = SFTTrainer(
        model=model,
        args=args_cfg,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    trainer.train()
    trainer.save_model(str(Path(cfg["output_dir"]) / "final"))
    tokenizer.save_pretrained(str(Path(cfg["output_dir"]) / "final"))


if __name__ == "__main__":
    main()
