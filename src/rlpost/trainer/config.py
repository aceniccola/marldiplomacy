"""Pydantic configuration models for SFT warmup and multi-agent RL post-training."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

from rlpost.env import EnvConfig


class EnvSettings(BaseModel):
    units_per_player: int = 2
    max_turns: int = 10
    win_scs: int = 4
    history_window: int = 2
    shaping_weight: float = 1.0
    shaping_anneal_start_step: int = 50
    shaping_anneal_end_step: int = 150
    sc_diff_reward: float = 0.1
    cross_support_reward: float = 0.05
    format_penalty: float = 0.05

    def to_env_config(self, step: int = 0) -> EnvConfig:
        weight = self.shaping_weight
        if self.shaping_anneal_end_step > self.shaping_anneal_start_step and step > self.shaping_anneal_start_step:
            frac = (step - self.shaping_anneal_start_step) / (
                self.shaping_anneal_end_step - self.shaping_anneal_start_step
            )
            weight = self.shaping_weight * max(0.0, 1.0 - frac)
        return EnvConfig(
            units_per_player=self.units_per_player,
            max_turns=self.max_turns,
            win_scs=self.win_scs,
            history_window=self.history_window,
            shaping_weight=weight,
            sc_diff_reward=self.sc_diff_reward,
            cross_support_reward=self.cross_support_reward,
            format_penalty=self.format_penalty,
        )


class ModelSettings(BaseModel):
    base_model: str = "Qwen/Qwen3-4B"
    init_adapter_path: str | None = None
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.0
    target_modules: list[str] = Field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )


class VLLMSettings(BaseModel):
    gpu_memory_utilization: float = 0.55
    max_model_len: int = 1536
    max_completion_tokens: int = 384
    temperature: float = 0.8
    top_p: float = 0.95
    eval_temperature: float = 0.2
    max_loras: int = 4
    enforce_eager: bool = True
    sleep_level: int = 1
    offload_trainer_during_rollout: bool = True


class PFSPSettings(BaseModel):
    fixed_bot_tier: str | None = None  # Set to "T1" or "T2" for Phase 3 verification
    latest_prob: float = 0.50
    snapshot_prob: float = 0.30
    bot_prob: float = 0.20
    bot_tiers: list[str] = Field(default_factory=lambda: ["T1", "T2", "T3"])
    snapshot_every_steps: int = 15
    pfsp_eps: float = 0.05


class RLSettings(BaseModel):
    num_steps: int = 200
    games_per_step: int = 128
    gamma: float = 0.99
    advantage_mode: Literal["grpo", "dr_grpo", "rloo"] = "dr_grpo"
    group_by_matchup: bool = True
    dr_grpo_length_norm: bool = True
    ppo_epochs: int = 2
    micro_batch_size: int = 4
    grad_accum_steps: int = 8
    learning_rate: float = 1.5e-5
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    clip_eps: float = 0.2
    kl_beta: float = 0.02
    use_8bit_adam: bool = True
    eval_every_steps: int = 15
    eval_games_per_tier: int = 60
    seed: int = 42


class RunConfig(BaseModel):
    run_name: str = "minidiplomacy_grpo"
    output_dir: str = "outputs/run"
    use_wandb: bool = False
    wandb_project: str = "rlpost-minidiplomacy"
    env: EnvSettings = Field(default_factory=EnvSettings)
    model: ModelSettings = Field(default_factory=ModelSettings)
    vllm: VLLMSettings = Field(default_factory=VLLMSettings)
    pfsp: PFSPSettings = Field(default_factory=PFSPSettings)
    rl: RLSettings = Field(default_factory=RLSettings)


class SFTConfig(BaseModel):
    run_name: str = "minidiplomacy_sft_warmup"
    data_path: str = "data/sft_trajectories.jsonl"
    output_dir: str = "outputs/sft_adapter"
    model: ModelSettings = Field(default_factory=ModelSettings)
    epochs: int = 2
    batch_size: int = 4
    grad_accum_steps: int = 4
    learning_rate: float = 2e-4
    max_seq_len: int = 1024
    use_8bit_adam: bool = True
    seed: int = 42


def load_run_config(path: str | Path) -> RunConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return RunConfig.model_validate(raw or {})


def load_sft_config(path: str | Path) -> SFTConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return SFTConfig.model_validate(raw or {})
