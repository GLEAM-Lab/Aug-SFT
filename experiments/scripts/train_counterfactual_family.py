#!/usr/bin/env python3
"""Train matched independent or safety-constrained counterfactual-family DPO."""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping

import torch
import torch.nn.functional as F
import yaml
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed

ROLE_ORDER = (
    "correct_canonical",
    "correct_surface",
    "error_canonical",
    "error_surface",
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def resolve_config() -> tuple[dict[str, Any], argparse.Namespace]:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--mode", choices=("independent", "safe"))
    parser.add_argument("--device")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.mode:
        config["mode"] = args.mode
    if args.device:
        config["device"] = args.device
    if args.output_dir:
        config["output_dir"] = str(args.output_dir)
    return config, args


def device_index(device: str) -> int:
    if not device.startswith("cuda:"):
        raise ValueError("This pilot requires an explicit CUDA device such as cuda:0")
    return int(device.split(":", 1)[1])


def response_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=True, sort_keys=True)


def tokenize_pair(
    tokenizer: Any,
    messages: list[dict[str, str]],
    response: Any,
    max_length: int,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    answer = response_text(response)
    eos = tokenizer.eos_token or ""
    full = prompt + answer + eos
    prompt_ids = tokenizer(
        prompt,
        add_special_tokens=False,
        truncation=True,
        max_length=max_length,
    )["input_ids"]
    encoded = tokenizer(
        full,
        add_special_tokens=False,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    response_start = min(len(prompt_ids), int(encoded["input_ids"].shape[1]) - 1)
    return encoded["input_ids"], encoded["attention_mask"], response_start


def sequence_logp(
    model: Any,
    tokenizer: Any,
    messages: list[dict[str, str]],
    response: Any,
    max_length: int,
    device: torch.device,
) -> torch.Tensor:
    input_ids, attention_mask, response_start = tokenize_pair(
        tokenizer, messages, response, max_length
    )
    input_ids = input_ids.to(device)
    attention_mask = attention_mask.to(device)
    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
    shifted_logits = logits[:, :-1, :].float()
    shifted_labels = input_ids[:, 1:]
    token_logps = torch.gather(
        F.log_softmax(shifted_logits, dim=-1),
        dim=-1,
        index=shifted_labels.unsqueeze(-1),
    ).squeeze(-1)
    positions = torch.arange(token_logps.shape[1], device=device)
    response_mask = positions >= max(response_start - 1, 0)
    response_mask = response_mask & attention_mask[:, 1:].bool().squeeze(0)
    if not bool(response_mask.any()):
        raise ValueError("Response was fully truncated")
    return token_logps.squeeze(0)[response_mask].sum()


def family_margins(
    model: Any,
    tokenizer: Any,
    family: Mapping[str, Any],
    max_length: int,
    device: torch.device,
) -> torch.Tensor:
    margins: list[torch.Tensor] = []
    roles = family["roles"]
    for role_name in ROLE_ORDER:
        role = roles[role_name]
        chosen = sequence_logp(
            model,
            tokenizer,
            role["messages"],
            role["chosen_response"],
            max_length,
            device,
        )
        rejected = sequence_logp(
            model,
            tokenizer,
            role["messages"],
            role["rejected_response"],
            max_length,
            device,
        )
        margins.append(chosen - rejected)
    return torch.stack(margins)


def make_schedule(
    families: list[dict[str, Any]], sample_count: int, seed: int
) -> list[dict[str, Any]]:
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for family in families:
        by_task[str(family["task_id"])].append(family)
    for task_families in by_task.values():
        task_families.sort(key=lambda row: str(row["transform"]))

    rng = random.Random(seed)
    tasks = sorted(by_task)
    offsets = {task: 0 for task in tasks}
    schedule: list[dict[str, Any]] = []
    while len(schedule) < sample_count:
        epoch_tasks = list(tasks)
        rng.shuffle(epoch_tasks)
        for task in epoch_tasks:
            choices = by_task[task]
            choice = choices[offsets[task] % len(choices)]
            offsets[task] += 1
            schedule.append(choice)
            if len(schedule) >= sample_count:
                break
    return schedule


def load_model(config: Mapping[str, Any]) -> tuple[Any, Any, torch.device]:
    device_name = str(config["device"])
    index = device_index(device_name)
    dtype = torch.bfloat16
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=dtype,
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        config["model_id"],
        local_files_only=bool(config.get("local_files_only", True)),
        trust_remote_code=True,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        config["model_id"],
        local_files_only=bool(config.get("local_files_only", True)),
        trust_remote_code=True,
        torch_dtype=dtype,
        quantization_config=quantization,
        device_map={"": index},
    )
    model = PeftModel.from_pretrained(
        base,
        config["adapter_path"],
        is_trainable=True,
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    return model, tokenizer, torch.device(device_name)


def loss_components(
    current: torch.Tensor,
    reference: torch.Tensor,
    config: Mapping[str, Any],
    lambda_correct: torch.Tensor,
    lambda_error: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    beta = float(config.get("beta", 0.1))
    delta = current - reference
    pair_losses = F.softplus(-beta * delta)
    correct_loss = pair_losses[:2].mean()
    error_loss = pair_losses[2:].mean()
    reference_pair_loss = math.log(2.0)
    correct_violation = F.relu(correct_loss - reference_pair_loss)
    error_violation = F.relu(error_loss - reference_pair_loss)

    current_prob = torch.sigmoid(current)
    invariance = 0.5 * (
        (current_prob[0] - current_prob[1]).pow(2)
        + (current_prob[2] - current_prob[3]).pow(2)
    )
    semantic_flip = 0.5 * (
        F.softplus(-beta * (delta[0] + delta[2]))
        + F.softplus(-beta * (delta[1] + delta[3]))
    )
    positive_reference = (reference > 0).to(current.dtype)
    anchor = (
        F.relu(reference - current) * positive_reference
    ).sum() / positive_reference.sum().clamp_min(1.0)

    if config["mode"] == "independent":
        total = pair_losses.mean()
    else:
        total = (
            float(config.get("invariance_weight", 1.0)) * invariance
            + float(config.get("semantic_flip_weight", 1.0)) * semantic_flip
            + lambda_correct.detach() * correct_violation
            + lambda_error.detach() * error_violation
            + float(config.get("anchor_weight", 0.1)) * anchor
        )
    return total, {
        "pair": pair_losses.mean(),
        "correct": correct_loss,
        "error": error_loss,
        "correct_violation": correct_violation,
        "error_violation": error_violation,
        "invariance": invariance,
        "semantic_flip": semantic_flip,
        "anchor": anchor,
    }


def main() -> None:
    config, _ = resolve_config()
    seed = int(config.get("seed", 42))
    set_seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)

    families = read_jsonl(Path(config["families_file"]))
    if not families:
        raise SystemExit("No counterfactual families found")
    gradient_accumulation = int(config.get("gradient_accumulation_steps", 2))
    max_steps = int(config.get("max_steps", 94))
    schedule = make_schedule(
        families,
        max_steps * gradient_accumulation,
        seed,
    )
    model, tokenizer, device = load_model(config)
    max_length = int(config.get("max_length", 4096))

    unique_schedule = {
        str(family["family_id"]): family for family in schedule
    }
    references: dict[str, torch.Tensor] = {}
    model.eval()
    with torch.no_grad():
        for index, (family_id, family) in enumerate(unique_schedule.items(), start=1):
            references[family_id] = family_margins(
                model, tokenizer, family, max_length, device
            ).detach()
            if index % int(config.get("logging_steps", 10)) == 0:
                print(
                    json.dumps(
                        {
                            "stage": "reference",
                            "completed": index,
                            "total": len(unique_schedule),
                        },
                        sort_keys=True,
                    ),
                    flush=True,
                )

    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=float(config.get("learning_rate", 1e-5)),
        weight_decay=float(config.get("weight_decay", 0.0)),
    )
    lambda_correct = torch.tensor(
        float(config.get("initial_lambda_correct", 0.0)), device=device
    )
    lambda_error = torch.tensor(
        float(config.get("initial_lambda_error", 0.0)), device=device
    )
    dual_learning_rate = float(config.get("dual_learning_rate", 1.0))
    dual_cap = float(config.get("dual_cap", 10.0))
    max_grad_norm = float(config.get("max_grad_norm", 1.0))
    logs: list[dict[str, float | int | str]] = []
    model.train()
    optimizer.zero_grad(set_to_none=True)

    for optimizer_step in range(max_steps):
        accumulated: dict[str, float] = defaultdict(float)
        for accumulation_index in range(gradient_accumulation):
            schedule_index = optimizer_step * gradient_accumulation + accumulation_index
            family = schedule[schedule_index]
            family_id = str(family["family_id"])
            current = family_margins(
                model, tokenizer, family, max_length, device
            )
            total, components = loss_components(
                current,
                references[family_id],
                config,
                lambda_correct,
                lambda_error,
            )
            (total / gradient_accumulation).backward()
            accumulated["total"] += float(total.detach().cpu())
            for name, value in components.items():
                accumulated[name] += float(value.detach().cpu())

        torch.nn.utils.clip_grad_norm_(
            [parameter for parameter in model.parameters() if parameter.requires_grad],
            max_grad_norm,
        )
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        mean_correct_violation = (
            accumulated["correct_violation"] / gradient_accumulation
        )
        mean_error_violation = (
            accumulated["error_violation"] / gradient_accumulation
        )
        if config["mode"] == "safe":
            lambda_correct = torch.clamp(
                lambda_correct + dual_learning_rate * mean_correct_violation,
                min=0.0,
                max=dual_cap,
            )
            lambda_error = torch.clamp(
                lambda_error + dual_learning_rate * mean_error_violation,
                min=0.0,
                max=dual_cap,
            )

        row: dict[str, float | int | str] = {
            "step": optimizer_step + 1,
            "mode": str(config["mode"]),
            "lambda_correct": float(lambda_correct.detach().cpu()),
            "lambda_error": float(lambda_error.detach().cpu()),
        }
        for name, total_value in accumulated.items():
            row[name] = total_value / gradient_accumulation
        logs.append(row)
        if (optimizer_step + 1) % int(config.get("logging_steps", 10)) == 0:
            print(json.dumps(row, sort_keys=True), flush=True)

    output_dir = Path(config["output_dir"])
    final_dir = output_dir / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)
    (output_dir / "training_log.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in logs),
        encoding="utf-8",
    )
    manifest = {
        "method": {
            "independent": "Independent-CF",
            "safe": "Safe-CF",
        }[str(config["mode"])],
        "mode": config["mode"],
        "seed": seed,
        "model_id": config["model_id"],
        "initial_adapter": config["adapter_path"],
        "families_file": config["families_file"],
        "available_family_count": len(families),
        "sampled_family_count": len(schedule),
        "unique_sampled_family_count": len(unique_schedule),
        "optimizer_steps": max_steps,
        "gradient_accumulation_steps": gradient_accumulation,
        "beta": float(config.get("beta", 0.1)),
        "anchor_weight": float(config.get("anchor_weight", 0.1)),
        "dual_learning_rate": dual_learning_rate,
        "dual_cap": dual_cap,
        "final_lambda_correct": float(lambda_correct.detach().cpu()),
        "final_lambda_error": float(lambda_error.detach().cpu()),
        "checkpoint_selection": "final checkpoint fixed before dev evaluation",
    }
    (output_dir / "counterfactual_family_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
