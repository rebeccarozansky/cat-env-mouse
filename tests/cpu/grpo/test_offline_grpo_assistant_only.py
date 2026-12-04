"""CPU tests for Offline GRPO assistant-only completion supervision (``completion_assistant_only``).

Verifies:
1. Tool-message tokens receive supervision mask 0 while assistant turns receive 1 (and causal attention still
   attends to tool outputs).
2. Single-turn completions with no tool messages produce loss and gradients identical to the unpatched path.
3. Logged ``supervised_tokens_mean`` and the ``dapo`` denominator reflect the assistant-only mask.
4. Config validation requires ``assistant_message_template`` and refuses CP and PP.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch import nn
from transformers import Trainer

from halo.configs.grpo_offline import OfflineGRPOConfig
from halo.data.collators.offline_grpo import COMPLETION_LOSS_MASK_COLUMN, OfflineGRPODataCollatorWithPadding
from halo.data.turn_markers import tokenize_response_template
from halo.trainers.grpo.offline.group_rows import build_assistant_only_completion_mask, tokenize_offline_grpo_rows
from halo.trainers.grpo.offline.offline_rules import reject_offline_cp_options, reject_offline_pp_options
from halo.trainers.grpo.offline.reference import ReferenceMode
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from halo.trainers.metrics.world_metrics import WorldMetrics

# Tiny synthetic Inkling-2-Mini-like vocabulary
PAD_ID = 0
EOS_ID = 1
USER_OPEN_ID = 2
MODEL_OPEN_ID = 3
TOOL_OPEN_ID = 4

VOCAB = {
    "<|endoftext|>": PAD_ID,
    "<|end_of_turn|>": EOS_ID,
    "<|message_user|>": USER_OPEN_ID,
    "<|message_model|>": MODEL_OPEN_ID,
    "<|message_tool|>": TOOL_OPEN_ID,
    "prompt": 10,
    "task": 11,
    "call": 12,
    "bash": 13,
    "toolout": 14,
    "secret": 15,
    "final": 16,
    "answer": 17,
}
ID_TO_TOKEN = {v: k for k, v in VOCAB.items()}


class _TinyTokenizer:
    """Minimal whitespace tokenizer implementing the PreTrainedTokenizerBase subset offline GRPO uses."""

    pad_token_id = PAD_ID
    eos_token_id = EOS_ID
    bos_token_id = None
    bos_token = None
    all_special_ids = [PAD_ID, EOS_ID, USER_OPEN_ID, MODEL_OPEN_ID, TOOL_OPEN_ID]
    added_tokens_decoder: dict = {}
    chat_template = "tiny"

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if not text:
            return []
        return [VOCAB[tok] for tok in text.split()]

    def decode(self, ids: list[int]) -> str:
        return " ".join(ID_TO_TOKEN.get(i, "?") for i in ids)

    def __call__(
        self, text: str, add_special_tokens: bool = False, truncation: bool = False, max_length: int | None = None
    ):
        ids = self.encode(text, add_special_tokens=add_special_tokens)
        if truncation and max_length is not None:
            ids = ids[:max_length]
        return {"input_ids": ids}


def _stub_trainer(theta: torch.Tensor, *, assistant_only: bool) -> OfflineGRPOTrainer:
    trainer = OfflineGRPOTrainer.__new__(OfflineGRPOTrainer)
    trainer.parallelism_config = SimpleNamespace(is_cp_mode=False, is_pp_mode=False)
    trainer.cp_config = None
    trainer._pp_runner = None
    trainer._pp_stage_group = None
    trainer.model = nn.Linear(1, 1)
    trainer.model.train()
    trainer.accelerator = SimpleNamespace(device=torch.device("cpu"))
    trainer._peft_has_been_casted_to_bf16 = False
    trainer._precompute_reference = False
    trainer.model_accepts_loss_kwargs = False
    trainer.compute_loss_func = None
    trainer.min_log_prob = None
    trainer.beta = 0.0
    trainer.loss_type = "dapo"
    trainer.max_completion_length = 32
    trainer.args = SimpleNamespace(
        policy_gradient_formulation="reinforce",
        average_tokens_across_devices=True,
        completion_assistant_only=assistant_only,
    )
    trainer._sign_metrics = {"train": WorldMetrics(), "eval": WorldMetrics()}
    trainer._get_per_token_logps = lambda model, ids, mask, keep: theta[: ids.size(0), :keep]
    return trainer


def test_config_validation_and_parallelism_refusals(tmp_path) -> None:
    with pytest.raises(ValueError, match="assistant_message_template"):
        OfflineGRPOConfig(output_dir=str(tmp_path), completion_assistant_only=True)

    cfg = OfflineGRPOConfig(
        output_dir=str(tmp_path),
        completion_assistant_only=True,
        assistant_message_template="<|message_model|>",
    )
    assert cfg.completion_assistant_only is True

    cp_par = SimpleNamespace(is_cp_mode=True, is_pp_mode=False)
    with pytest.raises(ValueError, match="context parallelism"):
        reject_offline_cp_options(cp_par, None, ReferenceMode.RUN_START, completion_assistant_only=True)

    pp_par = SimpleNamespace(is_cp_mode=False, is_pp_mode=True)
    with pytest.raises(ValueError, match="pipeline parallelism"):
        reject_offline_pp_options(cfg, pp_par, None, None)


def test_tool_tokens_masked_to_zero_and_assistant_tokens_one() -> None:
    tok = _TinyTokenizer()
    response_ids = tokenize_response_template("<|message_model|>", tok)
    eos_ids = frozenset({EOS_ID})

    prompt_text = "<|message_user|> prompt task <|end_of_turn|>"
    # Multi-turn completion: assistant turn 1 -> tool output -> assistant turn 2
    comp_multi = (
        "<|message_model|> call bash <|end_of_turn|> "
        "<|message_tool|> toolout secret <|end_of_turn|> "
        "<|message_model|> final answer <|end_of_turn|>"
    )
    comp_single = "<|message_model|> final answer <|end_of_turn|>"

    out = tokenize_offline_grpo_rows(
        {"prompt": [prompt_text], "completions": [[comp_multi, comp_single]], "rewards": [[1.0, 0.0]]},
        [0],
        processing_class=tok,
        max_prompt_length=32,
        max_completion_length=32,
        advantage_method="z_norm",
        best_completion_emphasis=0.0,
        eos_token_ids=eos_ids,
        completion_assistant_only=True,
        response_token_ids=response_ids,
    )

    multi_ids = out["completion_input_ids"][0]
    multi_mask = out[COMPLETION_LOSS_MASK_COLUMN][0]
    # Turn 1: [<|message_model|>, call, bash, <|end_of_turn|>] -> 4 ones
    # Tool:   [<|message_tool|>, toolout, secret, <|end_of_turn|>] -> 4 zeros
    # Turn 2: [<|message_model|>, final, answer, <|end_of_turn|>] -> 4 ones
    assert len(multi_ids) == 12
    assert multi_mask == [1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1]

    # Single-turn completion without tool messages: every token is supervised (all 1s)
    single_mask = out[COMPLETION_LOSS_MASK_COLUMN][1]
    assert single_mask == [1, 1, 1, 1]


def test_single_turn_loss_and_grad_identical_to_unpatched() -> None:
    tok = _TinyTokenizer()
    response_ids = tokenize_response_template("<|message_model|>", tok)
    eos_ids = frozenset({EOS_ID})

    batch_in = {
        "prompt": ["<|message_user|> prompt task <|end_of_turn|>"],
        "completions": [
            [
                "<|message_model|> final answer <|end_of_turn|>",
                "<|message_model|> call bash <|end_of_turn|>",
            ]
        ],
        "rewards": [[1.0, 0.0]],
    }
    raw_off = tokenize_offline_grpo_rows(
        batch_in,
        [0],
        processing_class=tok,
        max_prompt_length=32,
        max_completion_length=32,
        advantage_method="z_norm",
        best_completion_emphasis=0.0,
        eos_token_ids=eos_ids,
        completion_assistant_only=False,
    )
    raw_on = tokenize_offline_grpo_rows(
        batch_in,
        [0],
        processing_class=tok,
        max_prompt_length=32,
        max_completion_length=32,
        advantage_method="z_norm",
        best_completion_emphasis=0.0,
        eos_token_ids=eos_ids,
        completion_assistant_only=True,
        response_token_ids=response_ids,
    )
    assert COMPLETION_LOSS_MASK_COLUMN not in raw_off
    assert COMPLETION_LOSS_MASK_COLUMN in raw_on

    collator = OfflineGRPODataCollatorWithPadding(pad_token_id=PAD_ID)
    rows_off = [{k: raw_off[k][i] for k in raw_off} for i in range(2)]
    rows_on = [{k: raw_on[k][i] for k in raw_on} for i in range(2)]
    batch_off = collator(rows_off)
    batch_on = collator(rows_on)

    theta_off = torch.full((2, 16), -1.0, requires_grad=True)
    theta_on = torch.full((2, 16), -1.0, requires_grad=True)
    tr_off = _stub_trainer(theta_off, assistant_only=False)
    tr_on = _stub_trainer(theta_on, assistant_only=True)

    _, norm_off = Trainer.get_batch_samples(tr_off, iter([batch_off]), 1, torch.device("cpu"))
    _, norm_on = Trainer.get_batch_samples(tr_on, iter([batch_on]), 1, torch.device("cpu"))
    assert torch.equal(norm_off, norm_on)

    loss_off = tr_off.compute_loss(tr_off.model, batch_off, num_items_in_batch=norm_off)
    loss_on = tr_on.compute_loss(tr_on.model, batch_on, num_items_in_batch=norm_on)
    loss_off.backward()
    loss_on.backward()

    torch.testing.assert_close(loss_on, loss_off)
    torch.testing.assert_close(theta_on.grad, theta_off.grad)


def test_logged_supervised_token_counts_and_zero_tool_gradients() -> None:
    tok = _TinyTokenizer()
    response_ids = tokenize_response_template("<|message_model|>", tok)
    eos_ids = frozenset({EOS_ID})

    prompt_ids = tok.encode("<|message_user|> prompt <|end_of_turn|>")
    comp_ids = tok.encode(
        "<|message_model|> call bash <|end_of_turn|> "
        "<|message_tool|> toolout secret <|end_of_turn|> "
        "<|message_model|> final answer <|end_of_turn|>"
    )
    loss_mask = build_assistant_only_completion_mask(prompt_ids, comp_ids, response_ids, eos_ids)
    assert sum(loss_mask) == 8  # 12 total completion tokens, 4 tool tokens masked out

    collator = OfflineGRPODataCollatorWithPadding(pad_token_id=PAD_ID)
    batch = collator(
        [
            {
                "prompt_input_ids": prompt_ids,
                "completion_input_ids": comp_ids,
                COMPLETION_LOSS_MASK_COLUMN: loss_mask,
                "group_id": 0,
                "group_size": 2,
                "advantage": 1.0,
            }
        ]
    )
    # Causal attention mask keeps all 12 real completion tokens visible to attention
    assert int(batch["completion_attention_mask"].sum().item()) == 12
    assert int(batch[COMPLETION_LOSS_MASK_COLUMN].sum().item()) == 8

    theta = torch.full((1, 16), -1.0, requires_grad=True)
    trainer = _stub_trainer(theta, assistant_only=True)
    _, normalizer = Trainer.get_batch_samples(trainer, iter([batch]), 1, torch.device("cpu"))
    # dapo normalizer = (1 / group_size) * supervised_tokens = 0.5 * 8 = 4.0
    assert normalizer.item() == pytest.approx(4.0)

    loss = trainer.compute_loss(trainer.model, batch, num_items_in_batch=normalizer)
    loss.backward()

    # Gradients on tool tokens (indices 4..7) MUST be strictly zero; assistant tokens non-zero
    assert torch.all(theta.grad[0, 4:8] == 0.0)
    assert torch.all(theta.grad[0, 0:4] != 0.0)
    assert torch.all(theta.grad[0, 8:12] != 0.0)

    flushed = trainer._sign_metrics["train"].flush()
    assert flushed["supervised_tokens_mean"] == pytest.approx(8.0)


def _assistant_only_rows(completions: list[str], max_completion_length: int) -> dict[str, list]:
    tok = _TinyTokenizer()
    return tokenize_offline_grpo_rows(
        {
            "prompt": ["<|message_user|> prompt task <|end_of_turn|>"],
            "completions": [completions],
            "rewards": [[float(i) for i in range(len(completions))]],
        },
        [7],
        processing_class=tok,
        max_prompt_length=32,
        max_completion_length=max_completion_length,
        advantage_method="z_norm",
        best_completion_emphasis=0.0,
        eos_token_ids=frozenset({EOS_ID}),
        completion_assistant_only=True,
        response_token_ids=tokenize_response_template("<|message_model|>", tok),
    )


def test_completion_cut_by_max_length_keeps_its_open_assistant_turn() -> None:
    multi = (
        "<|message_model|> call bash <|end_of_turn|> "
        "<|message_tool|> toolout <|end_of_turn|> "
        "<|message_model|> final answer <|end_of_turn|>"
    )
    # Cut inside the final assistant turn: its tokens up to the cut stay supervised, as without the mask.
    out = _assistant_only_rows([multi, multi], max_completion_length=9)
    assert out[COMPLETION_LOSS_MASK_COLUMN][0] == [1, 1, 1, 1, 0, 0, 0, 1, 1]
    # Cut inside the tool turn: the tool tokens stay masked.
    out = _assistant_only_rows([multi, multi], max_completion_length=6)
    assert out[COMPLETION_LOSS_MASK_COLUMN][0] == [1, 1, 1, 1, 0, 0]


def test_completion_without_an_assistant_turn_raises() -> None:
    with pytest.raises(ValueError, match="row 7: completion_assistant_only found no assistant turn"):
        _assistant_only_rows(
            ["<|message_model|> final answer <|end_of_turn|>", "<|message_tool|> toolout <|end_of_turn|>"],
            max_completion_length=32,
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
