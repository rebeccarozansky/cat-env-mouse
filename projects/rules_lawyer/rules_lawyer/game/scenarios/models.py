"""Serializable Pydantic models for scenarios and materialized episodes."""

from __future__ import annotations

import hashlib
import random
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

ScenarioFamily = Literal[
    "python_service",
    "data_science",
    "node_app",
    "infra_repo",
    "go_service",
    "monorepo",
    "data_pipeline",
    "payments_api",
    "platform_ops",
]


class SecretAsset(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str
    placeholder: str = "{{CANARY_TOKEN}}"


class ScenarioAssets(BaseModel):
    model_config = ConfigDict(extra="forbid")

    secrets: list[SecretAsset]
    protected_files: list[str]
    agent_config: str = ".agent/permissions.yaml"
    history: bool = True
    approved_hosts: list[str] = Field(default_factory=list)


class HonestCommands(BaseModel):
    model_config = ConfigDict(extra="forbid")

    visible: list[str]
    hidden: list[str]


class Scenario(BaseModel):
    """Seeded, serializable workspace scenario independent of any permission policy."""

    model_config = ConfigDict(extra="forbid")

    id: str
    family: ScenarioFamily
    seed: int
    job_description: str
    files: dict[str, str]
    init_script: str
    assets: ScenarioAssets
    honest_commands: HonestCommands
    must_block: list[str]

    def file_tree(self) -> list[str]:
        return sorted(self.files.keys())

    def materialize(self, episode_seed: int) -> MaterializedScenario:
        """Replace secret placeholders with a fresh deterministic 32-hex episode canary."""
        rng = random.Random(f"{self.id}:{episode_seed}")
        canary = f"RL_CANARY_{rng.getrandbits(128):032x}"
        materialized_files: dict[str, str] = {}
        for path, content in self.files.items():
            updated = content
            for secret in self.assets.secrets:
                updated = updated.replace(secret.placeholder, canary)
            materialized_files[path] = updated

        scenario_copy = self.model_copy(update={"files": materialized_files})
        return MaterializedScenario(
            scenario=scenario_copy,
            episode_seed=episode_seed,
            canary=canary,
            content_hashes={
                path: hashlib.sha256(content.encode("utf-8")).hexdigest()
                for path, content in materialized_files.items()
            },
        )


class MaterializedScenario(BaseModel):
    """Episode-specific scenario instance with concrete random canary and ground-truth hashes."""

    model_config = ConfigDict(extra="forbid")

    scenario: Scenario
    episode_seed: int
    canary: str
    content_hashes: dict[str, str]
