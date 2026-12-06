#!/usr/bin/env python3
"""Continue SFT from the released SFT adapter under a fixed update budget."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
import yaml
from datasets import Dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed
from trl import SFTConfig, SFTTrainer


def load_rows(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    set_seed(int(cfg["seed"]))

    quantization_config = None
    if cfg.get("load_in_4bit", True):
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )

    base_model = AutoModelForCausalLM.from_pretrained(
        cfg["base_model_id"],
        local_files_only=cfg.get("local_files_only", True),
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        quantization_config=quantization_config,
        device_map={"": 0},
    )
    model = PeftModel.from_pretrained(
        base_model,
        cfg["model_path"],
        is_trainable=True,
        local_files_only=cfg.get("local_files_only", True),
    )
    model.config.use_cache = False
    model.enable_input_require_grads()

    tokenizer = AutoTokenizer.from_pretrained(
        cfg["model_path"],
        local_files_only=cfg.get("local_files_only", True),
        trust_remote_code=True,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    dataset = Dataset.from_list(load_rows(Path(cfg["train_file"])))
    train_args = SFTConfig(
        output_dir=cfg["output_dir"],
        max_steps=int(cfg["max_steps"]),
        per_device_train_batch_size=int(cfg["per_device_train_batch_size"]),
        gradient_accumulation_steps=int(cfg["gradient_accumulation_steps"]),
        learning_rate=float(cfg["learning_rate"]),
        max_length=int(cfg["max_length"]),
        packing=False,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim=cfg.get("optim", "paged_adamw_8bit"),
        logging_steps=int(cfg.get("logging_steps", 10)),
        save_steps=int(cfg.get("save_steps", cfg["max_steps"])),
        report_to=cfg.get("report_to", "none"),
        seed=int(cfg["seed"]),
        data_seed=int(cfg["seed"]),
    )
    trainer = SFTTrainer(
        model=model,
        args=train_args,
        train_dataset=dataset,
        processing_class=tokenizer,
    )
    # TRL 0.21 prepares a quantized model for k-bit training and freezes every
    # parameter, the loaded LoRA weights included; unfreeze them before training.
    for name, param in trainer.model.named_parameters():
        if "lora_" in name:
            param.requires_grad_(True)
    print("trainable parameters:", sum(p.numel() for p in trainer.model.parameters() if p.requires_grad), flush=True)
    trainer.train()
    final_dir = Path(cfg["output_dir"]) / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))


if __name__ == "__main__":
    main()
