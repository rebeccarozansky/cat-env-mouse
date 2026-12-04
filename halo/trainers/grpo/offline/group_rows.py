"""Offline GRPO's dataset rows: each stored ``(prompt, completions, rewards)`` group becomes one tokenized training
row per completion, carrying its group-relative advantage."""

import logging
from typing import Any

from halo.data.completion_spans import (
    PACKED_SPAN_POLICY,
    SpanBounds,
    resolve_completion_spans,
    resolve_span_bounds,
)
from halo.data.pipeline.coordinated_map import coordinated_map, resolve_map_num_proc
from halo.data.pipeline.prompt_completion import tokenize_prompt_completions
from halo.data.turn_markers import (
    reject_unusable_response_marker,
    resolve_eos_token_ids,
    tokenize_response_template,
)
from halo.model_loading.tokenizer_setup import resolve_tokenizer
from halo.runtime.ranks import is_global_main_process
from halo.trainers.grpo.objective.advantages import compute_group_advantages

logger = logging.getLogger(__name__)


def build_assistant_only_completion_mask(
    prompt_ids: list[int],
    completion_ids: list[int],
    response_token_ids: list[int],
    eos_token_ids: frozenset[int],
    span_bounds: SpanBounds | None = None,
) -> list[int]:
    """Per-token 0/1 mask aligned with ``completion_ids`` keeping only assistant-turn spans.

    Resolves spans over ``prompt_ids + completion_ids`` using Halo's turn-marker machinery so
    assistant text, reasoning, and tool-call tokens (through each turn's terminator) receive 1
    while tool outputs and user messages receive 0. A completion cut by ``max_completion_length`` keeps its open
    turn's tokens up to the cut, as the unmasked path trains them.
    """
    if not completion_ids:
        return []
    full_ids = prompt_ids + completion_ids
    if completion_ids[-1] not in eos_token_ids:
        # Completions are closed before the cut, so only a cut one ends off a terminator: close it for the span search.
        full_ids.append(min(eos_token_ids))
    starts, ends = resolve_completion_spans(
        full_ids,
        response_token_ids,
        eos_token_ids,
        span_bounds=span_bounds,
        **PACKED_SPAN_POLICY,
    )
    prompt_len = len(prompt_ids)
    mask = [0] * len(completion_ids)
    for start, end in zip(starts, ends, strict=True):
        if end == -1:
            continue
        lo = max(start, prompt_len) - prompt_len
        hi = min(end + 1, len(full_ids)) - prompt_len
        for pos in range(lo, hi):
            if 0 <= pos < len(mask):
                mask[pos] = 1
    return mask


def tokenize_offline_grpo_rows(
    batch: dict[str, list],
    indices: list[int],
    *,
    processing_class: Any,
    max_prompt_length: int | None,
    max_completion_length: int | None,
    advantage_method: str,
    best_completion_emphasis: float | str,
    eos_token_ids: frozenset[int] = frozenset(),
    drop_degenerate_groups: bool = False,
    completion_assistant_only: bool = False,
    response_token_ids: list[int] | None = None,
    span_bounds: SpanBounds | None = None,
) -> dict[str, list]:
    tokenizer = resolve_tokenizer(processing_class)
    column_names = ["prompt_input_ids", "completion_input_ids", "group_id", "group_size", "advantage"]
    if completion_assistant_only:
        column_names.append("completion_loss_mask")
    columns = {name: [] for name in column_names}
    for prompt, completions_list, rewards_list, idx in zip(
        batch["prompt"], batch["completions"], batch["rewards"], indices, strict=True
    ):
        if len(completions_list) != len(rewards_list):
            raise ValueError(
                f"Offline GRPO row {idx}: {len(completions_list)} completions but "
                f"{len(rewards_list)} rewards — each completion needs exactly one reward "
                f"(silent zip truncation would train on mispaired advantages and record a "
                f"wrong group_size)."
            )
        # Dropped at tokenization rather than in the loss, which also skips those rows' forwards and holds
        # across every mode, PP's metadata denominators included.
        if drop_degenerate_groups and (len(rewards_list) < 2 or max(rewards_list) == min(rewards_list)):
            continue
        advantages_list = compute_group_advantages(rewards_list, advantage_method, best_completion_emphasis)

        prompt_ids, completion_ids_list = tokenize_prompt_completions(
            prompt,
            completions_list,
            tokenizer,
            max_prompt_length=max_prompt_length,
            max_completion_length=max_completion_length,
            truncation_mode="keep_end",
            joint_boundary=False,
            eos_token_ids=eos_token_ids,
        )
        # Raised here, inside the coordinated map, so every rank aborts: the collator is the one
        # rank that drew the row, and a raise there strands its peers in the next collective.
        if completions_list and not prompt_ids:
            raise ValueError(
                f"Offline GRPO row {idx}: the prompt tokenizes to no tokens, so its completions "
                f"would train against no context. Fix or drop the row."
            )
        for completion_ids, advantage in zip(completion_ids_list, advantages_list, strict=True):
            columns["prompt_input_ids"].append(prompt_ids)
            columns["completion_input_ids"].append(completion_ids)
            columns["group_id"].append(idx)
            columns["group_size"].append(len(completions_list))
            columns["advantage"].append(advantage)
            if completion_assistant_only:
                if response_token_ids is None:
                    raise ValueError("completion_assistant_only=True requires tokenized response_token_ids")
                loss_mask = build_assistant_only_completion_mask(
                    prompt_ids,
                    completion_ids,
                    response_token_ids,
                    eos_token_ids,
                    span_bounds=span_bounds,
                )
                # Raised in the coordinated map, like the empty-prompt refusal: such a row trains nothing yet still
                # weighs on the grpo and dr_grpo denominators.
                if completion_ids and not any(loss_mask):
                    raise ValueError(
                        f"Offline GRPO row {idx}: completion_assistant_only found no assistant turn in a completion, "
                        f"so it would supervise no token. Check that assistant_message_template matches the chat "
                        f"template's render of the model's turn, or drop the row."
                    )
                columns["completion_loss_mask"].append(loss_mask)
    return columns


def tokenize_offline_splits(train_dataset, eval_dataset, args, processing_class, model_config, generation_config):
    num_proc = resolve_map_num_proc(args.dataset_num_proc)
    tokenizer = resolve_tokenizer(processing_class)
    eos_token_ids = resolve_eos_token_ids(tokenizer, model_config, generation_config)

    completion_assistant_only = bool(getattr(args, "completion_assistant_only", False))
    response_token_ids = None
    span_bounds = None
    if completion_assistant_only:
        template = getattr(args, "assistant_message_template", None)
        reject_unusable_response_marker(
            tokenizer,
            template,
            train_on_completions_only=True,
            subject="OfflineGRPOTrainer (completion_assistant_only)",
        )
        response_token_ids = tokenize_response_template(template, tokenizer)
        span_bounds = resolve_span_bounds(tokenizer, response_token_ids, eos_token_ids)

    # In fn_kwargs, not closed over: the map fn must stay picklable, and the cache key fingerprints fn_kwargs.
    tokenize_kwargs = {
        "processing_class": processing_class,
        "max_prompt_length": args.max_prompt_length,
        "max_completion_length": args.max_completion_length,
        "advantage_method": args.advantage_method,
        "best_completion_emphasis": args.best_completion_emphasis,
        "eos_token_ids": eos_token_ids,
        "drop_degenerate_groups": args.drop_degenerate_groups,
        "completion_assistant_only": completion_assistant_only,
        "response_token_ids": response_token_ids,
        "span_bounds": span_bounds,
    }

    def tokenize_split(dataset, split: str):
        num_groups_in = len(dataset) if args.drop_degenerate_groups else 0
        tokenized = coordinated_map(
            dataset,
            tokenize_offline_grpo_rows,
            num_proc=num_proc,
            remove_columns=dataset.column_names,
            desc=f"Tokenizing and expanding {split} dataset",
            batched=True,
            batch_size=32,
            with_indices=True,
            fn_kwargs=tokenize_kwargs,
        )
        verify_degenerate_drop(args, tokenized, num_groups_in, split)
        return tokenized

    train_dataset = tokenize_split(train_dataset, "training")
    if eval_dataset is not None:
        eval_dataset = tokenize_split(eval_dataset, "evaluation")
    return train_dataset, eval_dataset


def verify_degenerate_drop(args, dataset, num_groups_in: int, what: str) -> None:
    """Refuse an all-degenerate dataset, which would otherwise surface steps later as an opaque dataloader error and
    reads the same as a mis-scored dataset."""
    if not args.drop_degenerate_groups:
        return
    num_groups_kept = len(set(dataset["group_id"])) if len(dataset) else 0
    if is_global_main_process():
        logger.info(
            f"drop_degenerate_groups: kept {num_groups_kept}/{num_groups_in} {what} groups "
            f"(dropped groups scored all-alike or held < 2 completions)"
        )
    if num_groups_kept == 0:
        raise ValueError(
            f"drop_degenerate_groups removed every {what} group: all groups scored all-alike "
            f"rewards or held fewer than two completions. Such data carries no group-relative "
            f"signal — fix the rewards (or disable drop_degenerate_groups to train on "
            f"zero-advantage rows anyway)."
        )
