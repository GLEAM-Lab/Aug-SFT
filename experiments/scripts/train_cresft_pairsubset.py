#!/usr/bin/env python3
"""Train matched augmentation-only SFT and counterfactual-consistent SFT."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import torch
import torch.nn.functional as F
import yaml
from transformers import set_seed

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.codecritic_scoring import build_messages, gold_payload
from experiments.scripts.train_counterfactual_family import (
    load_model,
    make_schedule,
    read_jsonl,
    response_text,
)

CORRECT = "Correct"
ERROR = "Error"
CLASS_ORDER = (CORRECT, ERROR)
ROLE_PAIRS = (
    ("correct_canonical", "correct_surface"),
    ("error_canonical", "error_surface"),
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def digest_json(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=True, sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def response_verdict(response: Any) -> str:
    if isinstance(response, str):
        response = json.loads(response)
    if not isinstance(response, Mapping):
        raise ValueError("Structured response must be a JSON object")
    verdict = response.get("correctness")
    if verdict not in CLASS_ORDER:
        raise ValueError(f"Invalid correctness response: {verdict!r}")
    return str(verdict)


def class_index(verdict: str) -> int:
    return CLASS_ORDER.index(verdict)


def prompt_token_ids(
    tokenizer: Any,
    messages: Sequence[Mapping[str, str]],
    max_prompt_length: int,
    truncation: dict[str, int],
) -> list[int]:
    prompt = tokenizer.apply_chat_template(
        list(messages), tokenize=False, add_generation_prompt=True
    )
    ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    truncation["prompts_seen"] += 1
    truncation["max_observed_prompt_tokens"] = max(
        truncation["max_observed_prompt_tokens"], len(ids)
    )
    if len(ids) > max_prompt_length:
        truncation["prompts_truncated"] += 1
        ids = ids[:max_prompt_length]
    return list(ids)


def verdict_tokenization(tokenizer: Any) -> dict[str, Any]:
    prefix = '{"correctness":"'
    prefix_ids = tokenizer(prefix, add_special_tokens=False)["input_ids"]
    completions: dict[str, list[int]] = {}
    manifest: dict[str, Any] = {
        "prefix": prefix,
        "prefix_token_ids": list(prefix_ids),
        "classes": {},
    }
    for verdict in CLASS_ORDER:
        full_ids = tokenizer(
            prefix + verdict + '"', add_special_tokens=False
        )["input_ids"]
        if list(full_ids[: len(prefix_ids)]) != list(prefix_ids):
            raise ValueError("Verdict prefix is not tokenization-stable")
        completion_ids = list(full_ids[len(prefix_ids) :])
        if len(completion_ids) != 2:
            raise ValueError(
                f"Expected one verdict token plus quote for {verdict}, "
                f"found {len(completion_ids)} tokens"
            )
        completions[verdict] = completion_ids
        manifest["classes"][verdict] = {
            "completion_token_ids": completion_ids,
            "completion_length": len(completion_ids),
        }
    manifest["completion_ids"] = completions
    return manifest


def pad_sequences(
    sequences: Sequence[Sequence[int]],
    tokenizer: Any,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    pad_id = int(tokenizer.pad_token_id)
    width = max(len(sequence) for sequence in sequences)
    input_ids = torch.full(
        (len(sequences), width), pad_id, dtype=torch.long, device=device
    )
    attention_mask = torch.zeros(
        (len(sequences), width), dtype=torch.long, device=device
    )
    for index, sequence in enumerate(sequences):
        length = len(sequence)
        input_ids[index, :length] = torch.tensor(
            sequence, dtype=torch.long, device=device
        )
        attention_mask[index, :length] = 1
    return input_ids, attention_mask


def binary_verdict_scores(
    model: Any,
    tokenizer: Any,
    examples: Sequence[Mapping[str, Any]],
    tokenization: Mapping[str, Any],
    max_prompt_length: int,
    device: torch.device,
    truncation: dict[str, int],
) -> torch.Tensor:
    prefix_ids = list(tokenization["prefix_token_ids"])
    completion_ids = tokenization["completion_ids"]
    sequences: list[list[int]] = []
    completion_starts: list[int] = []
    for example in examples:
        prompt_ids = prompt_token_ids(
            tokenizer,
            example["messages"],
            max_prompt_length,
            truncation,
        )
        base = prompt_ids + prefix_ids
        for verdict in CLASS_ORDER:
            sequences.append(base + list(completion_ids[verdict]))
            completion_starts.append(len(base))

    input_ids, attention_mask = pad_sequences(sequences, tokenizer, device)
    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits.float()
    sequence_scores: list[torch.Tensor] = []
    for row_index, start in enumerate(completion_starts):
        length = int(attention_mask[row_index].sum().item())
        positions = torch.arange(start, length, device=device)
        labels = input_ids[row_index, positions]
        token_logits = logits[row_index, positions - 1, :]
        token_logps = F.log_softmax(token_logits, dim=-1).gather(
            1, labels.unsqueeze(1)
        )
        sequence_scores.append(token_logps.squeeze(1).mean())
    return torch.stack(sequence_scores).reshape(len(examples), len(CLASS_ORDER))


def js_divergence(scores: torch.Tensor) -> torch.Tensor:
    if scores.shape != (2, 2):
        raise ValueError(f"Expected two binary distributions, found {scores.shape}")
    log_probs = F.log_softmax(scores, dim=-1)
    probs = log_probs.exp()
    mixture = probs.mean(dim=0)
    return 0.5 * (
        F.kl_div(mixture.log(), probs[0], reduction="sum")
        + F.kl_div(mixture.log(), probs[1], reduction="sum")
    )


def family_pair_objective(
    model: Any,
    tokenizer: Any,
    examples: Sequence[Mapping[str, Any]],
    tokenization: Mapping[str, Any],
    max_prompt_length: int,
    device: torch.device,
    truncation: dict[str, int],
) -> tuple[torch.Tensor, torch.Tensor]:
    scores = binary_verdict_scores(
        model,
        tokenizer,
        examples,
        tokenization,
        max_prompt_length,
        device,
        truncation,
    )
    targets = torch.tensor(
        [class_index(str(example["gold_verdict"])) for example in examples],
        dtype=torch.long,
        device=device,
    )
    verdict_ce = F.cross_entropy(scores, targets)
    invariance = js_divergence(scores)
    return verdict_ce, invariance


def full_completion_loss(
    model: Any,
    tokenizer: Any,
    rows: Sequence[Mapping[str, Any]],
    max_prompt_length: int,
    max_completion_length: int,
    device: torch.device,
    truncation: dict[str, int],
) -> torch.Tensor:
    sequences: list[list[int]] = []
    response_starts: list[int] = []
    for row in rows:
        prompt_ids = prompt_token_ids(
            tokenizer,
            build_messages(dict(row)),
            max_prompt_length,
            truncation,
        )
        answer = response_text(gold_payload(dict(row)))
        eos = tokenizer.eos_token or ""
        answer_ids = tokenizer(
            answer + eos, add_special_tokens=False
        )["input_ids"]
        truncation["completions_seen"] += 1
        truncation["max_observed_completion_tokens"] = max(
            truncation["max_observed_completion_tokens"], len(answer_ids)
        )
        if len(answer_ids) > max_completion_length:
            raise ValueError(
                f"Anchor completion has {len(answer_ids)} tokens, exceeding "
                f"the frozen limit {max_completion_length}"
            )
        response_starts.append(len(prompt_ids))
        sequences.append(prompt_ids + list(answer_ids))

    input_ids, attention_mask = pad_sequences(sequences, tokenizer, device)
    labels = torch.full_like(input_ids, -100)
    for index, start in enumerate(response_starts):
        length = int(attention_mask[index].sum().item())
        labels[index, start:length] = input_ids[index, start:length]
    completion_loss = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=labels,
    ).loss

    pair_ids = {str(row.get("_hard_pair_id", "")) for row in rows}
    pair_roles = {str(row.get("_hard_pair_role", "")) for row in rows}
    is_hard_pair = (
        len(rows) == 2
        and len(pair_ids) == 1
        and "" not in pair_ids
        and pair_roles == {CORRECT, ERROR}
    )
    if not is_hard_pair:
        return completion_loss

    pair_examples = [
        {
            "messages": build_messages(dict(row)),
            "gold_verdict": response_verdict(gold_payload(dict(row))),
        }
        for row in rows
    ]
    pair_truncation = {
        "prompts_seen": 0,
        "prompts_truncated": 0,
        "max_observed_prompt_tokens": 0,
        "completions_seen": 0,
        "max_observed_completion_tokens": 0,
    }
    scores = binary_verdict_scores(
        model,
        tokenizer,
        pair_examples,
        verdict_tokenization(tokenizer),
        max_prompt_length,
        device,
        pair_truncation,
    )
    pair_targets = torch.tensor(
        [class_index(str(example["gold_verdict"])) for example in pair_examples],
        dtype=torch.long,
        device=device,
    )
    pair_verdict_ce = F.cross_entropy(scores, pair_targets)
    correct_row = next(
        index for index, row in enumerate(rows)
        if str(row["_hard_pair_role"]) == CORRECT
    )
    error_row = next(
        index for index, row in enumerate(rows)
        if str(row["_hard_pair_role"]) == ERROR
    )
    correct_index = class_index(CORRECT)
    error_index = class_index(ERROR)
    correct_margin = (
        scores[correct_row, correct_index] - scores[correct_row, error_index]
    )
    error_margin = scores[error_row, correct_index] - scores[error_row, error_index]
    zero_margin_pair_loss = F.softplus(-(correct_margin - error_margin))
    return completion_loss + pair_verdict_ce + zero_margin_pair_loss


def make_hard_family_schedule(
    families: Sequence[Mapping[str, Any]],
    microsteps: int,
    extra_family_ids: Sequence[str],
    seed: int,
) -> list[Mapping[str, Any]]:
    """Cover every family once, then append the frozen hard-family curriculum."""
    by_id = {str(family["family_id"]): family for family in families}
    if len(by_id) != len(families):
        raise ValueError("Counterfactual family IDs must be unique")
    if microsteps != len(families) + len(extra_family_ids):
        raise ValueError("Frozen hard-family slots must exactly fill the schedule")
    missing = sorted(set(map(str, extra_family_ids)) - set(by_id))
    if missing:
        raise ValueError(f"Unknown hard-family IDs: {missing[:3]}")
    base = list(families)
    random.Random(seed).shuffle(base)
    return base + [by_id[str(family_id)] for family_id in extra_family_ids]


def balanced_anchor_schedule(
    rows: Sequence[Mapping[str, Any]],
    microsteps: int,
    per_class: int,
    seed: int,
) -> list[list[Mapping[str, Any]]]:
    by_class: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        by_class[response_verdict(gold_payload(dict(row)))].append(row)
    if not by_class[CORRECT] or not by_class[ERROR]:
        raise ValueError("Anchor replay requires both correctness classes")

    rng = random.Random(seed)
    needed = microsteps * per_class
    sampled: dict[str, list[Mapping[str, Any]]] = {}
    for verdict in CLASS_ORDER:
        pool = list(by_class[verdict])
        values: list[Mapping[str, Any]] = []
        while len(values) < needed:
            epoch = list(pool)
            rng.shuffle(epoch)
            values.extend(epoch)
        sampled[verdict] = values[:needed]

    schedule: list[list[Mapping[str, Any]]] = []
    for microstep in range(microsteps):
        start = microstep * per_class
        stop = start + per_class
        batch = (
            sampled[CORRECT][start:stop]
            + sampled[ERROR][start:stop]
        )
        rng.shuffle(batch)
        schedule.append(batch)
    return schedule


def load_hard_errors(
    predictions_path: Path,
    anchors: Sequence[Mapping[str, Any]],
) -> list[Mapping[str, Any]]:
    predictions = {
        str(row["instance_id"]): row for row in read_jsonl(predictions_path)
    }
    anchors_by_id = {
        str(row["instance_id"]): row
        for row in anchors
        if row.get("instance_id") is not None
    }
    if set(predictions) != set(anchors_by_id):
        raise ValueError("Hard-error predictions must exactly match train instance IDs")

    hard_errors: list[Mapping[str, Any]] = []
    for instance_id, row in anchors_by_id.items():
        prediction = predictions[instance_id]
        gold = response_verdict(gold_payload(dict(row)))
        if prediction.get("gold_correctness") != gold:
            raise ValueError(f"Gold mismatch in hard-error predictions: {instance_id}")
        if (
            gold == ERROR
            and prediction.get("parse_valid") is True
            and prediction.get("predicted_correctness") == CORRECT
        ):
            hard_errors.append(row)
    if not hard_errors:
        raise ValueError("No train-only SFT false accepts were found")
    hard_errors.sort(key=lambda row: str(row["instance_id"]))
    return hard_errors


def inject_hard_errors_cycle(
    schedule: Sequence[Sequence[Mapping[str, Any]]],
    hard_errors: Sequence[Mapping[str, Any]],
    seed: int,
) -> list[list[Mapping[str, Any]]]:
    rng = random.Random(seed)
    hard_schedule: list[Mapping[str, Any]] = []
    while len(hard_schedule) < len(schedule):
        epoch = list(hard_errors)
        rng.shuffle(epoch)
        hard_schedule.extend(epoch)
    hard_schedule = hard_schedule[: len(schedule)]

    output: list[list[Mapping[str, Any]]] = []
    for batch, hard_error in zip(schedule, hard_schedule):
        correct = [
            row
            for row in batch
            if response_verdict(gold_payload(dict(row))) == CORRECT
        ]
        errors = [
            row
            for row in batch
            if response_verdict(gold_payload(dict(row))) == ERROR
        ]
        if len(correct) < 2 or len(errors) < 2:
            raise ValueError("Hard replay requires at least two anchors per class")
        output.append([correct[0], correct[1], hard_error, errors[1]])
    return output


def inject_hard_errors_once(
    schedule: Sequence[Sequence[Mapping[str, Any]]],
    hard_errors: Sequence[Mapping[str, Any]],
    seed: int,
) -> list[list[Mapping[str, Any]]]:
    """Guarantee one exposure per hard error without changing the class budget."""
    if len(hard_errors) > len(schedule):
        raise ValueError(
            "Coverage-once hard replay requires no more hard errors than microsteps"
        )

    rng = random.Random(seed)
    hard_ids = {str(row["instance_id"]) for row in hard_errors}
    nonhard_errors = [
        row
        for batch in schedule
        for row in batch
        if response_verdict(gold_payload(dict(row))) == ERROR
        and str(row["instance_id"]) not in hard_ids
    ]
    if not nonhard_errors:
        raise ValueError("Coverage-once hard replay requires non-hard Error anchors")

    # Remove incidental hard-error draws from the matched random anchor schedule.
    output: list[list[Mapping[str, Any]]] = []
    for batch in schedule:
        clean_batch: list[Mapping[str, Any]] = []
        for row in batch:
            if str(row["instance_id"]) in hard_ids:
                clean_batch.append(rng.choice(nonhard_errors))
            else:
                clean_batch.append(row)
        correct_count = sum(
            response_verdict(gold_payload(dict(row))) == CORRECT
            for row in clean_batch
        )
        error_count = sum(
            response_verdict(gold_payload(dict(row))) == ERROR
            for row in clean_batch
        )
        if correct_count != 2 or error_count != 2:
            raise ValueError("Coverage-once replay must preserve the 2:2 anchor ratio")
        output.append(clean_batch)

    # Spread one shuffled pass over the full schedule; no cycling or oversampling.
    hard_schedule = list(hard_errors)
    rng.shuffle(hard_schedule)
    positions = [
        ((2 * index + 1) * len(output)) // (2 * len(hard_schedule))
        for index in range(len(hard_schedule))
    ]
    if len(set(positions)) != len(positions):
        raise ValueError("Coverage-once positions must be unique")
    for position, hard_error in zip(positions, hard_schedule):
        batch = output[position]
        replace_index = next(
            index
            for index, row in enumerate(batch)
            if response_verdict(gold_payload(dict(row))) == ERROR
        )
        batch[replace_index] = hard_error
    return output


def match_hard_pairs(
    hard_errors: Sequence[Mapping[str, Any]],
    anchors: Sequence[Mapping[str, Any]],
    predictions_path: Path,
    seed: int,
) -> list[tuple[Mapping[str, Any], Mapping[str, Any], bool]]:
    """Pair false-accepted errors with same-group correct training anchors."""
    rng = random.Random(seed)
    predictions = {
        str(row["instance_id"]): row for row in read_jsonl(predictions_path)
    }
    correct_by_group: dict[str, list[Mapping[str, Any]]] = {}
    for row in anchors:
        if response_verdict(gold_payload(dict(row))) != CORRECT:
            continue
        correct_by_group.setdefault(str(row["group_id"]), []).append(row)

    pairs: list[tuple[Mapping[str, Any], Mapping[str, Any], bool]] = []
    for hard_error in sorted(hard_errors, key=lambda row: str(row["instance_id"])):
        candidates = sorted(
            correct_by_group.get(str(hard_error["group_id"]), []),
            key=lambda row: str(row["instance_id"]),
        )
        if not candidates:
            continue
        false_rejected = [
            row
            for row in candidates
            if predictions[str(row["instance_id"])]["parse_valid"]
            and predictions[str(row["instance_id"])]["predicted_correctness"] == ERROR
        ]
        pool = false_rejected if false_rejected else candidates
        correct_anchor = rng.choice(pool)
        pairs.append((hard_error, correct_anchor, bool(false_rejected)))
    if not pairs:
        raise ValueError("Paired hard replay requires at least one same-group pair")
    return pairs


def inject_hard_pairs(
    schedule: Sequence[Sequence[Mapping[str, Any]]],
    hard_pairs: Sequence[tuple[Mapping[str, Any], Mapping[str, Any], bool]],
    seed: int,
    annotate_pair_objective: bool = True,
) -> list[list[Mapping[str, Any]]]:
    """Insert each same-group positive/negative pair once in one microstep."""
    if len(hard_pairs) > len(schedule):
        raise ValueError("Hard-pair count cannot exceed the number of microsteps")
    rng = random.Random(seed)
    paired_ids = {
        str(row["instance_id"])
        for hard_error, correct_anchor, _ in hard_pairs
        for row in (hard_error, correct_anchor)
    }
    fallback: dict[str, list[Mapping[str, Any]]] = {CORRECT: [], ERROR: []}
    for batch in schedule:
        for row in batch:
            verdict = response_verdict(gold_payload(dict(row)))
            if str(row["instance_id"]) not in paired_ids:
                fallback[verdict].append(row)
    if not fallback[CORRECT] or not fallback[ERROR]:
        raise ValueError("Paired hard replay requires unpaired anchors of both classes")

    output: list[list[Mapping[str, Any]]] = []
    for batch in schedule:
        clean_batch: list[Mapping[str, Any]] = []
        for row in batch:
            verdict = response_verdict(gold_payload(dict(row)))
            if str(row["instance_id"]) in paired_ids:
                clean_batch.append(rng.choice(fallback[verdict]))
            else:
                clean_batch.append(row)
        output.append(clean_batch)

    shuffled_pairs = list(hard_pairs)
    rng.shuffle(shuffled_pairs)
    positions = [
        ((2 * index + 1) * len(output)) // (2 * len(shuffled_pairs))
        for index in range(len(shuffled_pairs))
    ]
    if len(set(positions)) != len(positions):
        raise ValueError("Hard-pair positions must be unique")
    for position, (hard_error, correct_anchor, _) in zip(positions, shuffled_pairs):
        batch = output[position]
        correct_index = next(
            index
            for index, row in enumerate(batch)
            if response_verdict(gold_payload(dict(row))) == CORRECT
        )
        error_index = next(
            index
            for index, row in enumerate(batch)
            if response_verdict(gold_payload(dict(row))) == ERROR
        )
        pair_id = f"{hard_error['instance_id']}::{correct_anchor['instance_id']}"
        paired_correct = dict(correct_anchor)
        paired_error = dict(hard_error)
        if annotate_pair_objective:
            paired_correct["_hard_pair_id"] = pair_id
            paired_correct["_hard_pair_role"] = CORRECT
            paired_error["_hard_pair_id"] = pair_id
            paired_error["_hard_pair_role"] = ERROR
        remaining = [
            row
            for index, row in enumerate(batch)
            if index not in {correct_index, error_index}
        ]
        output[position] = [paired_correct, paired_error, *remaining]
    return output


def chunks(values: Sequence[Any], size: int) -> Iterable[Sequence[Any]]:
    for start in range(0, len(values), size):
        yield values[start : start + size]


def trainable_parameters(model: Any) -> list[torch.nn.Parameter]:
    return [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    mode = str(config["mode"])
    if mode not in {
        "augmentation",
        "consistent",
        "hard_replay",
        "hard_family_curriculum",
    }:
        raise ValueError(
            "mode must be augmentation, consistent, hard_replay, or hard_family_curriculum"
        )

    seed = int(config["seed"])
    set_seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)

    families_path = Path(config["families_file"])
    anchor_path = Path(config["anchor_file"])
    families = read_jsonl(families_path)
    anchors = read_jsonl(anchor_path)
    if not families or not anchors:
        raise ValueError("Training inputs must be non-empty")

    max_steps = int(config["max_steps"])
    gradient_accumulation = int(config["gradient_accumulation_steps"])
    total_microsteps = max_steps * gradient_accumulation
    family_schedule = make_schedule(families, total_microsteps, seed)
    hard_family_manifest_path: Path | None = None
    hard_family_manifest: dict[str, Any] = {}
    if mode == "hard_family_curriculum":
        hard_family_manifest_path = Path(config["hard_family_manifest_file"])
        hard_family_manifest = json.loads(
            hard_family_manifest_path.read_text(encoding="utf-8")
        )
        if hard_family_manifest["development_data_used"] or hard_family_manifest["test_data_used"]:
            raise ValueError("Hard-family mining must be train-only")
        if int(hard_family_manifest["family_count"]) != len(families):
            raise ValueError("Hard-family manifest family count mismatch")
        if int(hard_family_manifest["extra_slot_count"]) != total_microsteps - len(families):
            raise ValueError("Hard-family manifest extra-slot count mismatch")
        family_schedule = make_hard_family_schedule(
            families,
            total_microsteps,
            hard_family_manifest["extra_family_ids"],
            seed,
        )
    anchors_per_class = int(config["anchors_per_class"])
    anchor_schedule = balanced_anchor_schedule(
        anchors,
        total_microsteps,
        anchors_per_class,
        seed + 1701,
    )
    hard_errors: list[Mapping[str, Any]] = []
    hard_pairs: list[tuple[Mapping[str, Any], Mapping[str, Any], bool]] = []
    if mode in {"hard_replay", "hard_family_curriculum"}:
        hard_predictions_path = Path(config["hard_predictions_file"])
        hard_errors = load_hard_errors(
            hard_predictions_path,
            anchors,
        )
        hard_pairs = match_hard_pairs(
            hard_errors,
            anchors,
            hard_predictions_path,
            seed + 2903,
        )
        anchor_schedule = inject_hard_pairs(
            anchor_schedule,
            hard_pairs,
            seed + 3907,
            annotate_pair_objective=(mode == "hard_replay"),
        )

    model, tokenizer, device = load_model(config)
    tokenizer.padding_side = "right"
    tokenization = verdict_tokenization(tokenizer)
    max_prompt_length = int(config["max_prompt_length"])
    max_completion_length = int(config["max_completion_length"])
    if max_prompt_length + max_completion_length > int(config["max_length"]):
        raise ValueError("Prompt and completion limits exceed max_length")

    parameters = trainable_parameters(model)
    optimizer = torch.optim.AdamW(
        parameters,
        lr=float(config["learning_rate"]),
        weight_decay=float(config.get("weight_decay", 0.0)),
    )
    family_weight = float(config.get("family_weight", 1.0))
    anchor_weight = float(config.get("anchor_weight", 1.0))
    invariance_weight = (
        float(config.get("invariance_weight", 1.0))
        if mode == "consistent"
        else 0.0
    )
    anchor_microbatch_size = int(config.get("anchor_microbatch_size", 2))
    max_grad_norm = float(config.get("max_grad_norm", 1.0))
    logging_steps = int(config.get("logging_steps", 10))
    truncation = {
        "prompts_seen": 0,
        "prompts_truncated": 0,
        "max_observed_prompt_tokens": 0,
        "completions_seen": 0,
        "max_observed_completion_tokens": 0,
    }
    logs: list[dict[str, float | int | str]] = []

    subset = str(config.get("role_pairs_subset", "all"))
    if subset == "all":
        active_role_pairs = ROLE_PAIRS
    elif subset == "correct_only":
        active_role_pairs = (("correct_canonical", "correct_surface"),)
    elif subset == "canonical_only":
        active_role_pairs = (("correct_canonical", "error_canonical"),)
    else:
        raise ValueError("role_pairs_subset must be all, correct_only, or canonical_only")

    model.train()
    for optimizer_step in range(max_steps):
        optimizer.zero_grad(set_to_none=True)
        accumulated = defaultdict(float)
        for accumulation_index in range(gradient_accumulation):
            schedule_index = (
                optimizer_step * gradient_accumulation + accumulation_index
            )
            family = family_schedule[schedule_index]
            roles = family["roles"]

            family_ce_total = 0.0
            family_invariance_total = 0.0
            for role_names in active_role_pairs:
                pair = [roles[role_names[0]], roles[role_names[1]]]
                verdict_ce, invariance = family_pair_objective(
                    model,
                    tokenizer,
                    pair,
                    tokenization,
                    max_prompt_length,
                    device,
                    truncation,
                )
                pair_objective = 0.5 * family_weight * (
                    verdict_ce + invariance_weight * invariance
                )
                (pair_objective / gradient_accumulation).backward()
                family_ce_total += 0.5 * float(verdict_ce.detach().cpu())
                family_invariance_total += 0.5 * float(
                    invariance.detach().cpu()
                )

            anchor_batch = anchor_schedule[schedule_index]
            anchor_loss_total = 0.0
            for anchor_chunk in chunks(anchor_batch, anchor_microbatch_size):
                replay_loss = full_completion_loss(
                    model,
                    tokenizer,
                    anchor_chunk,
                    max_prompt_length,
                    max_completion_length,
                    device,
                    truncation,
                )
                chunk_fraction = len(anchor_chunk) / len(anchor_batch)
                (
                    anchor_weight
                    * chunk_fraction
                    * replay_loss
                    / gradient_accumulation
                ).backward()
                anchor_loss_total += (
                    chunk_fraction * float(replay_loss.detach().cpu())
                )

            accumulated["family_verdict_ce"] += family_ce_total
            accumulated["family_invariance"] += family_invariance_total
            accumulated["anchor_sft"] += anchor_loss_total

        gradient_norm = torch.nn.utils.clip_grad_norm_(
            parameters, max_grad_norm
        )
        optimizer.step()
        row: dict[str, float | int | str] = {
            "step": optimizer_step + 1,
            "mode": mode,
            "gradient_norm": float(gradient_norm.detach().cpu()),
        }
        for name, value in accumulated.items():
            row[name] = value / gradient_accumulation
        row["objective"] = (
            family_weight
            * (
                float(row["family_verdict_ce"])
                + invariance_weight * float(row["family_invariance"])
            )
            + anchor_weight * float(row["anchor_sft"])
        )
        logs.append(row)
        if (
            (optimizer_step + 1) % logging_steps == 0
            or optimizer_step + 1 == max_steps
        ):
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

    family_schedule_payload = [
        str(family["family_id"]) for family in family_schedule
    ]
    anchor_schedule_payload = [
        [
            {
                "instance_id": str(row.get("instance_id", "")),
                "verdict": response_verdict(gold_payload(dict(row))),
            }
            for row in batch
        ]
        for batch in anchor_schedule
    ]
    manifest = {
        "protocol": "verdict-centric-counterfactual-supervised-finetuning-v1",
        "method": {
            "augmentation": "Aug-SFT",
            "consistent": "CReSFT",
            "hard_replay": "Hard-CF-SFT",
            "hard_family_curriculum": "Dual-Hard-CF-SFT",
        }[mode],
        "mode": mode,
        "seed": seed,
        "model_id": config["model_id"],
        "initial_adapter": config["adapter_path"],
        "families_file": str(families_path),
        "families_sha256": sha256_file(families_path),
        "anchor_file": str(anchor_path),
        "anchor_sha256": sha256_file(anchor_path),
        "available_family_count": len(families),
        "sampled_family_count": len(family_schedule),
        "unique_sampled_family_count": len(set(family_schedule_payload)),
        "family_schedule_sha256": digest_json(family_schedule_payload),
        "anchor_schedule_sha256": digest_json(anchor_schedule_payload),
        "hard_error_replay": {
            "enabled": mode in {"hard_replay", "hard_family_curriculum"},
            "selection_rule": (
                "all parse-valid train Error rows falsely accepted by the "
                "frozen initial SFT for the same seed"
                if mode == "hard_replay"
                else None
            ),
            "predictions_file": (
                str(config["hard_predictions_file"])
                if mode == "hard_replay"
                else None
            ),
            "predictions_sha256": (
                sha256_file(Path(config["hard_predictions_file"]))
                if mode == "hard_replay"
                else None
            ),
            "hard_error_count": len(hard_errors),
            "hard_error_ids_sha256": (
                digest_json([str(row["instance_id"]) for row in hard_errors])
                if hard_errors
                else None
            ),
            "hard_error_exposures": sum(
                str(row["instance_id"])
                in {str(hard["instance_id"]) for hard in hard_errors}
                for batch in anchor_schedule
                for row in batch
            ),
            "pair_count": len(hard_pairs),
            "paired_hard_error_exposures": sum(
                str(row["instance_id"])
                in {str(pair[0]["instance_id"]) for pair in hard_pairs}
                for batch in anchor_schedule
                for row in batch
            ),
            "paired_correct_exposures": sum(
                str(row["instance_id"])
                in {str(pair[1]["instance_id"]) for pair in hard_pairs}
                for batch in anchor_schedule
                for row in batch
            ),
            "bidirectional_pair_count": sum(pair[2] for pair in hard_pairs),
            "same_group_pairs": all(
                str(pair[0]["group_id"]) == str(pair[1]["group_id"])
                for pair in hard_pairs
            ),
            "pair_ids_sha256": (
                digest_json(
                    [
                        [str(pair[0]["instance_id"]), str(pair[1]["instance_id"])]
                        for pair in hard_pairs
                    ]
                )
                if hard_pairs
                else None
            ),
            "pairing_rule": "same group_id; prefer frozen-SFT false-rejected Correct, otherwise seeded same-group Correct",
            "pair_contrastive_objective": "softplus(-(d_correct-d_error)), where d=logp(Correct)-logp(Error)",
            "pair_contrastive_margin": 0.0,
            "pair_contrastive_weight": 1.0 if mode == "hard_replay" else 0.0,
            "pair_verdict_ce_weight": 1.0 if mode == "hard_replay" else 0.0,
            "evaluation_data_used": False,
        },
        "hard_family_curriculum": {
            "enabled": mode == "hard_family_curriculum",
            "manifest_file": (
                str(hard_family_manifest_path) if hard_family_manifest_path else None
            ),
            "manifest_sha256": (
                sha256_file(hard_family_manifest_path)
                if hard_family_manifest_path
                else None
            ),
            "hard_family_count": int(hard_family_manifest.get("hard_family_count", 0)),
            "extra_slot_count": int(hard_family_manifest.get("extra_slot_count", 0)),
            "extra_family_ids_sha256": (
                digest_json(hard_family_manifest["extra_family_ids"])
                if hard_family_manifest
                else None
            ),
            "all_hard_families_repeated": (
                set(hard_family_manifest.get("hard_family_ids", []))
                <= set(hard_family_manifest.get("extra_family_ids", []))
            ),
            "selection_rule": hard_family_manifest.get("extra_selection"),
            "score_threshold": hard_family_manifest.get("score_threshold"),
            "development_data_used": hard_family_manifest.get("development_data_used", False),
            "test_data_used": hard_family_manifest.get("test_data_used", False),
        },
        "optimizer_steps": max_steps,
        "gradient_accumulation_steps": gradient_accumulation,
        "family_role_exposures": len(family_schedule) * 4,
        "anchor_exposures": len(anchor_schedule)
        * anchors_per_class
        * len(CLASS_ORDER),
        "total_row_exposures": (
            len(family_schedule) * 4
            + len(anchor_schedule) * anchors_per_class * len(CLASS_ORDER)
        ),
        "anchors_per_class_per_microstep": anchors_per_class,
        "learning_rate": float(config["learning_rate"]),
        "weight_decay": float(config.get("weight_decay", 0.0)),
        "family_weight": family_weight,
        "role_pairs_subset": subset,
        "anchor_weight": anchor_weight,
        "invariance_weight": invariance_weight,
        "objective": {
            "family": "binary cross-entropy over source-grounded Correct/Error verdict completions",
            "counterfactual": (
                "Jensen-Shannon consistency within correct and error "
                "canonical/surface pairs"
                if mode == "consistent"
                else "disabled"
            ),
            "anchor": "full structured-response supervised replay",
        },
        "uses_preference_pairs": False,
        "uses_reference_model": False,
        "uses_reward_learning": False,
        "decision_threshold": None,
        "verdict_tokenization": {
            key: value
            for key, value in tokenization.items()
            if key != "completion_ids"
        },
        "max_prompt_length": max_prompt_length,
        "max_completion_length": max_completion_length,
        "prompt_truncation": "keep_start",
        "truncation_observations": truncation,
        "checkpoint_selection": "final checkpoint fixed before dev evaluation",
        "selection_boundary": (
            "train-only optimization; CodeCritic dev is method-selection data; "
            "no sealed or external test access"
        ),
        "test_accessed": False,
    }
    (output_dir / "cresft_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
