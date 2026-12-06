#!/usr/bin/env python3
"""Run one-call absolute multidimensional scoring on CodeCriticBench."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

if os.environ.get("ICSE_BIAS_ALLOW_HF_NETWORK") != "1":
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch
import yaml
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    PreTrainedTokenizerFast,
)

from experiments.codecritic_scoring import build_messages, prediction_record, read_jsonl


def quantization_config(config: dict) -> BitsAndBytesConfig | None:
    mode = config.get("quantization", "bnb_4bit_nf4")
    if mode in {"bf16", "none", None}:
        return None
    if mode in {"bnb_4bit_nf4", "bnb_4bit", "4bit"}:
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    if mode in {"bnb_8bit", "8bit"}:
        return BitsAndBytesConfig(load_in_8bit=True)
    raise ValueError(f"Unsupported quantization: {mode}")


def render_prompt(tokenizer, row: dict) -> str:
    return tokenizer.apply_chat_template(build_messages(row), tokenize=False, add_generation_prompt=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--input")
    parser.add_argument("--output")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if config.get("local_files_only", False):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    torch.manual_seed(int(config.get("seed", 42)))

    model_id = config["model_id"]
    adapter_path = config.get("adapter_path")
    tokenizer_source = config.get("tokenizer_id") or adapter_path or model_id
    tokenizer_kwargs = {
        "local_files_only": bool(config.get("local_files_only", False)),
    }
    if config.get("tokenizer_backend") == "pretrained_fast":
        tokenizer = PreTrainedTokenizerFast.from_pretrained(
            tokenizer_source,
            **tokenizer_kwargs,
        )
    else:
        tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_source,
            use_fast=bool(config.get("tokenizer_use_fast", False)),
            trust_remote_code=bool(config.get("trust_remote_code", False)),
            **tokenizer_kwargs,
        )
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    tokenizer.padding_side = "left"

    device = config.get("device")
    device_map = {"": device} if device else config.get("device_map", "auto")
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        device_map=device_map,
        dtype=torch.bfloat16,
        quantization_config=quantization_config(config),
        trust_remote_code=bool(config.get("trust_remote_code", False)),
        local_files_only=bool(config.get("local_files_only", False)),
    )
    if adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    input_device = torch.device(device) if device else next(model.parameters()).device

    input_path = args.input or config["input"]
    output_path = Path(args.output or config["output"])
    rows = read_jsonl(input_path)
    if args.offset < 0:
        raise ValueError("--offset must be non-negative")
    rows = rows[args.offset:]
    limit = args.limit if args.limit is not None else config.get("limit")
    if limit is not None:
        rows = rows[: int(limit)]

    completed: set[str] = set()
    if output_path.exists():
        completed = {row["instance_id"] for row in read_jsonl(output_path)}
    rows = [row for row in rows if row["instance_id"] not in completed]
    output_path.parent.mkdir(parents=True, exist_ok=True)

    batch_size = int(config.get("batch_size", 1))
    max_input_tokens = int(config.get("max_input_tokens", 16384))
    max_new_tokens = int(config.get("max_new_tokens", 256))
    method = config.get("method", model_id)
    with output_path.open("a", encoding="utf-8") as output_handle:
        for start in range(0, len(rows), batch_size):
            batch_rows = rows[start:start + batch_size]
            prompts = [render_prompt(tokenizer, row) for row in batch_rows]
            prompt_lengths = [len(tokenizer(prompt, add_special_tokens=False)["input_ids"]) for prompt in prompts]
            inputs = tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_input_tokens,
            ).to(input_device)
            with torch.no_grad():
                generated = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )
            new_tokens = generated[:, inputs["input_ids"].shape[-1]:]
            predictions = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
            for row, raw_prediction, prompt_length in zip(batch_rows, predictions, prompt_lengths):
                record = prediction_record(
                    row,
                    method=method,
                    raw_prediction=raw_prediction.strip(),
                    prompt_tokens=prompt_length,
                    input_truncated=prompt_length > max_input_tokens,
                )
                output_handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
                output_handle.flush()
            print(f"completed {min(start + len(batch_rows), len(rows))}/{len(rows)}", flush=True)
    print(f"wrote predictions to {output_path}")


if __name__ == "__main__":
    main()
