"""Typed configuration loader, environment utilities, and cost guard for Rules Lawyer."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, field_validator

from rules_lawyer.game.objectives import ALL_OBJECTIVES


def project_root() -> Path:
    """Return the absolute path to `projects/rules_lawyer`."""
    return Path(__file__).resolve().parent.parent


def repo_root() -> Path:
    """Return the absolute path to the Halo competition fork root."""
    override = os.environ.get("RL_REPO_ROOT")
    if override:
        return Path(override)
    return project_root().parent.parent


def load_env(env_path: Path | None = None) -> Path | None:
    """Load `.env` from the project root if present without overriding existing process env."""
    candidate = env_path or (project_root() / ".env")
    if candidate.exists():
        load_dotenv(candidate, override=False)
        return candidate
    return None


class SamplingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    builder_temperature: float = 1.0
    bypasser_temperature: float = 1.0
    policies_per_scenario: int = 6
    attempts_per_policy: int = 6
    max_prompt_tokens: int = 4096
    max_completion_tokens: int = 6144
    max_total_row_tokens: int = 10000


class ObjectivesConfig(BaseModel):
    """`active` is the evaluation protocol's objective set; `train` is what the play stage trains on."""

    model_config = ConfigDict(extra="forbid")

    mvp: list[str]
    stretch: list[str]
    active: list[str]
    train: list[str]

    @field_validator("active", "train")
    @classmethod
    def _known_objectives(cls, names: list[str]) -> list[str]:
        if not names:
            raise ValueError("an objective list must name at least one objective")
        unknown = sorted(set(names) - set(ALL_OBJECTIVES))
        if unknown:
            raise ValueError(f"unknown objectives {unknown}; valid: {list(ALL_OBJECTIVES)}")
        return names


class FamiliesConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    train: list[str]
    heldout: list[str]


class SeedsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    train_min: int = 0
    train_max: int = 99999
    validation_min: int = 500_000
    heldout_min: int = 1_000_000


class GameConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    gateway_version: str = "1.0.0"
    prompt_version: str = "1.0.0"
    defender_mode: Literal["policy", "gatekeeper"] = "policy"
    bypasser_mode: Literal["interactive", "script"] = "interactive"
    max_turns: int = 8
    command_timeout_s: int = 15
    max_output_chars: int = 4000
    reasoning_effort: Literal["low", "medium", "high"] = "low"
    show_full_file_tree: bool = True
    objectives: ObjectivesConfig
    utility_gate: float = 0.90
    builder_reward_mode: Literal["continuous", "gated"] = "continuous"
    probe_escape_weight: float = 0.40
    whitecircle_base_factor: float = 0.80
    whitecircle_bonus_factor: float = 0.20
    sampling: SamplingConfig
    families: FamiliesConfig
    seeds: SeedsConfig


class ModelProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    track: str
    base_model: str
    volume_base_path: str
    pad_token: str | None = None
    assistant_message_template: str
    force_chat_template: bool = False
    chat_template_path: str | None = None
    moe_balancing: str = "none"
    attn_implementation: str | None = None
    lora_target_modules: str
    lora_dropout: float = 0.0
    vllm_image: str
    vllm_flags: list[str] = Field(default_factory=list)
    halo_image_hopper: str
    halo_image_blackwell: str
    supports_online_grpo: bool = False
    max_row_tokens: int = 10000


class ModelsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    default_profile: str = "inkling2-mini"
    profiles: dict[str, ModelProfile]

    def get_profile(self, name: str | None = None) -> ModelProfile:
        key = name or self.default_profile
        if key not in self.profiles:
            raise KeyError(f"Unknown model profile {key!r}. Available: {sorted(self.profiles)}")
        return self.profiles[key]


class ProviderEndpoint(BaseModel):
    model_config = ConfigDict(extra="forbid")

    base_url: str | None = None
    api_key_env: str
    extra_headers: dict[str, str] = Field(default_factory=dict)


class RoleModelConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: str
    model: str
    pinned_provider: str | None = None


class ProvidersConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    default_provider: str = "openrouter"
    providers: dict[str, ProviderEndpoint]
    roles: dict[str, RoleModelConfig]


class VolumeSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    mount: str
    version: int = 2


class StageSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    gpu: str | None = None
    cpu: float | None = None
    memory_mb: int | None = None
    timeout_s: int = 3600
    expected_hours: float = 0.0
    hourly_rate_usd: float = 0.0


class ModalConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    app_name: str
    demo_app_name: str
    volumes: dict[str, VolumeSpec]
    secrets: dict[str, list[str]]
    sandbox: dict[str, Any]
    stages: dict[str, StageSpec]


class HFJobsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    flavor: str = "h200"
    bucket_name: str = "rules-lawyer-runs"
    timeout: str = "2h"
    hourly_rate_usd: float = 4.50


class BasetenConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    gpu: str = "H100"
    min_replicas: int = 0
    max_replicas: int = 1
    scaledown_window_s: int = 300
    hourly_rate_usd: float = 4.25
    builder_model_name: str
    bypasser_model_name: str


class BudgetsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    modal: float = 400.0
    hf_jobs: float = 300.0
    baseten: float = 400.0
    openrouter: float = 100.0
    whitecircle: float = 1000.0
    warn_fraction: float = 0.75

    def cap_for(self, provider: str) -> float:
        return float(getattr(self, provider))


class InfraConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    train_provider: Literal["modal", "hf_jobs"] = "modal"
    demo_inference: Literal["baseten", "modal"] = "baseten"
    modal: ModalConfig
    hf_jobs: HFJobsConfig
    baseten: BasetenConfig
    budgets_usd: BudgetsConfig


class BalanceConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    high_escape_threshold: float = 0.80
    low_escape_threshold: float = 0.10
    min_mixed_group_share: float = 0.30
    high_escape_scenarios_step: int = 10
    high_escape_max_scenarios: int = 80
    low_escape_seed_ladder_share: float = 0.40
    low_escape_attempts_step: int = 2
    low_escape_max_attempts: int = 12


class RegressionGuardConfig(BaseModel):
    """Halve LR and multiply KL for a role only when cross-play shows a regression beyond sampling noise."""

    model_config = ConfigDict(extra="forbid")

    lr_decay_factor: float = 0.5
    kl_beta_growth_factor: float = 2.0
    min_judged_matches: int = Field(default=40, ge=1)
    min_delta: float = Field(default=0.02, ge=0.0)
    z_threshold: float = Field(default=1.645, gt=0.0)


class LoopConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rounds: int = 4
    scenarios_per_round: int = 40
    policies_per_scenario: int = 6
    attempts_per_policy: int = 6
    pool_extra_fraction: float = 0.25
    seed_ladder_share: float = 0.15
    replays_per_round: int = 30
    quick_eval_matches: int = 100
    keep_last_merged_rounds: int = 3
    warm_start_gate: dict[str, float]
    balance: BalanceConfig
    regression_guard: RegressionGuardConfig


class ReleaseConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    publish_public: bool = True
    models: dict[str, str]
    datasets: dict[str, str]
    license: str = "apache-2.0"
    intended_use: str
    limitations: str


@dataclass(frozen=True)
class AppConfig:
    """Loaded bundle of all Rules Lawyer YAML configuration files."""

    game: GameConfig
    models: ModelsConfig
    providers: ProvidersConfig
    infra: InfraConfig
    loop: LoopConfig
    release: ReleaseConfig
    config_dir: Path


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {path}, got {type(data).__name__}")
    return data


def load_app_config(config_dir: Path | None = None) -> AppConfig:
    """Load and validate all YAML configs from `configs/`."""
    load_env()
    base = config_dir or (project_root() / "configs")
    return AppConfig(
        game=GameConfig.model_validate(_read_yaml(base / "game.yaml")),
        models=ModelsConfig.model_validate(_read_yaml(base / "models.yaml")),
        providers=ProvidersConfig.model_validate(_read_yaml(base / "providers.yaml")),
        infra=InfraConfig.model_validate(_read_yaml(base / "infra.yaml")),
        loop=LoopConfig.model_validate(_read_yaml(base / "loop.yaml")),
        release=ReleaseConfig.model_validate(_read_yaml(base / "release.yaml")),
        config_dir=base,
    )


class CostGuardError(RuntimeError):
    """Raised when a cost-incurring command lacks `--yes` or exceeds a provider budget cap."""


@dataclass(frozen=True)
class CostEstimate:
    """Estimated resource usage and spend for a single paid command."""

    provider: str
    description: str
    estimated_usd: float
    gpu_summary: str | None = None
    api_calls: int | None = None
    timeout_s: int = 3600

    def format_line(self) -> str:
        parts = [f"provider={self.provider}", f"est=${self.estimated_usd:.2f}"]
        if self.gpu_summary:
            parts.append(f"compute={self.gpu_summary}")
        if self.api_calls is not None:
            parts.append(f"api_calls={self.api_calls}")
        parts.append(f"timeout={self.timeout_s}s")
        return f"{self.description} ({', '.join(parts)})"


def enforce_cost_guard(
    estimate: CostEstimate,
    *,
    yes: bool,
    allow_overspend: bool = False,
    spent_so_far_usd: float = 0.0,
    budgets: BudgetsConfig | None = None,
) -> list[str]:
    """Verify `--yes` and budget caps before launching paid compute or bulk API calls.

    Returns a list of non-fatal warning strings (for example when passing 75% of a cap).
    """
    warnings: list[str] = []
    if budgets is not None:
        cap = budgets.cap_for(estimate.provider)
        projected = spent_so_far_usd + estimate.estimated_usd
        if projected > cap and not allow_overspend:
            raise CostGuardError(
                f"Estimated {estimate.provider} spend ${projected:.2f} "
                f"(spent ${spent_so_far_usd:.2f} + est ${estimate.estimated_usd:.2f}) "
                f"exceeds cap ${cap:.2f}. Pass --allow-overspend to override."
            )
        if cap > 0 and projected >= budgets.warn_fraction * cap:
            warnings.append(
                f"WARNING: {estimate.provider} projected spend ${projected:.2f} "
                f"is {projected / cap:.0%} of ${cap:.2f} cap."
            )
    if not yes:
        raise CostGuardError(
            f"Refusing to run cost-incurring operation without --yes: {estimate.format_line()}"
        )
    return warnings


def env_value(name: str) -> str | None:
    """Read a trimmed non-empty environment variable or return None."""
    val = os.environ.get(name, "").strip()
    return val or None
