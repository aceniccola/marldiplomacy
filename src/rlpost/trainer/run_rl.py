"""Main 4-phase alternating single-GPU (RTX 5090) MARL post-training loop.

Each RL iteration executes:
1. Rollout Phase: Wake vLLM -> multi-LoRA batched rollout of M games -> collect trajectories.
2. Sleep & Advantage Phase: Put vLLM to sleep -> compute G_t & Dr. GRPO / GRPO / RLOO advantages.
3. Update Phase: Load PyTorch PEFT trainer -> exact old_logprobs + free ref KL -> LoRA update.
4. Sync, Snapshot & Eval Phase: Save updated LoRA -> freeze PFSP snapshots -> evaluate vs T0-T3
   and Ad-Hoc Cross-Play (π_θ, T2) vs (T2, T2).
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any

from rlpost.orchestrator import BatchedRolloutRunner, PFSPMatchmaker
from rlpost.trainer.config import load_run_config
from rlpost.trainer.grpo_trainer import LoRAGRPOTrainer
from rlpost.trainer.vllm_engine import VLLMPolicyEngine


def run_rl_training(config_path: str | Path) -> None:
    cfg = load_run_config(config_path)
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    adapters_dir = out_dir / "adapters"
    snapshots_dir = out_dir / "snapshots"
    adapters_dir.mkdir(exist_ok=True)
    snapshots_dir.mkdir(exist_ok=True)
    metrics_path = out_dir / "metrics.jsonl"

    wandb_run: Any = None
    if cfg.use_wandb:
        import wandb

        wandb_run = wandb.init(
            project=cfg.wandb_project,
            name=cfg.run_name,
            config=cfg.model_dump(),
        )

    # Initialize PyTorch PEFT trainer first and save initial adapter v0
    trainer = LoRAGRPOTrainer(
        model_cfg=cfg.model,
        rl_cfg=cfg.rl,
        max_completion_tokens=cfg.vllm.max_completion_tokens,
    )
    latest_adapter_path = trainer.save_adapter(adapters_dir / "step_0000")
    if cfg.vllm.offload_trainer_during_rollout:
        trainer.offload_to_cpu()

    # Initialize vLLM engine with multi-LoRA & Sleep Mode
    vllm_engine = VLLMPolicyEngine(model_cfg=cfg.model, vllm_cfg=cfg.vllm)

    matchmaker = PFSPMatchmaker(
        latest_prob=cfg.pfsp.latest_prob,
        snapshot_prob=cfg.pfsp.snapshot_prob,
        bot_prob=cfg.pfsp.bot_prob,
        bot_tiers=tuple(cfg.pfsp.bot_tiers),
        fixed_bot_tier=cfg.pfsp.fixed_bot_tier,
        pfsp_eps=cfg.pfsp.pfsp_eps,
        seed=cfg.rl.seed,
    )

    for step in range(1, cfg.rl.num_steps + 1):
        t0 = time.perf_counter()
        env_cfg = cfg.env.to_env_config(step=step)
        runner = BatchedRolloutRunner(
            engine=vllm_engine,
            env_config=env_cfg,
            seed=cfg.rl.seed + step,
        )

        # --- Phase 1: Rollout ---
        vllm_engine.wake_up()
        buffer, summary = runner.run_episodes(
            num_games=cfg.rl.games_per_step,
            matchmaker=matchmaker,
            latest_adapter_path=latest_adapter_path,
            base_seed=cfg.rl.seed * 10000 + step * cfg.rl.games_per_step,
        )
        t_rollout = time.perf_counter() - t0

        # --- Phase 2: Sleep & Advantage ---
        vllm_engine.sleep()
        buffer.compute_returns(gamma=cfg.rl.gamma)
        adv_stats = buffer.compute_advantages(
            mode=cfg.rl.advantage_mode,
            group_by_matchup=cfg.rl.group_by_matchup,
        )

        # --- Phase 3: PyTorch LoRA Update ---
        t1 = time.perf_counter()
        train_stats = trainer.update(buffer.trainable_transitions())
        t_update = time.perf_counter() - t1

        # --- Phase 4: Sync & Snapshot ---
        latest_adapter_path = trainer.save_adapter(adapters_dir / f"step_{step:04d}")
        # Keep only the 2 most recent rolling adapters to save disk space
        old_step_dir = adapters_dir / f"step_{step - 2:04d}"
        if old_step_dir.exists():
            shutil.rmtree(old_step_dir, ignore_errors=True)

        if cfg.vllm.offload_trainer_during_rollout:
            trainer.offload_to_cpu()

        if cfg.pfsp.fixed_bot_tier is None and step % cfg.pfsp.snapshot_every_steps == 0:
            snap_id = f"snap_{step:04d}"
            snap_dir = snapshots_dir / snap_id
            shutil.copytree(latest_adapter_path, snap_dir, dirs_exist_ok=True)
            matchmaker.register_snapshot(snap_id, str(snap_dir.resolve()), step=step)
            matchmaker.save_state(out_dir / "pfsp_pool.json")

        log_row: dict[str, Any] = {
            "step": step,
            "shaping_weight": env_cfg.shaping_weight,
            "rollout/win_rate": summary.win_rate,
            "rollout/score_rate": summary.score_rate,
            "rollout/avg_turns": summary.avg_turns,
            "rollout/malformed_rate": summary.malformed_rate,
            "rollout/illegal_rate": summary.illegal_rate,
            "rollout/avg_completion_chars": summary.avg_completion_chars,
            "rollout/cross_supported_attacks": summary.cross_supported_attacks,
            "rollout/transitions": summary.num_transitions,
            "adv/mean_return": adv_stats.get("mean_return", 0.0),
            "adv/std_return": adv_stats.get("std_return", 0.0),
            "train/loss": train_stats["loss"],
            "train/kl": train_stats["kl"],
            "train/clip_frac": train_stats["clip_frac"],
            "time/rollout_s": t_rollout,
            "time/update_s": t_update,
        }

        # Periodic fixed-bot + Ad-Hoc Cross-Play evaluation
        if step % cfg.rl.eval_every_steps == 0 or step == 1:
            vllm_engine.wake_up()
            eval_runner = BatchedRolloutRunner(
                engine=vllm_engine,
                env_config=cfg.env.to_env_config(step=0),
                seed=cfg.rl.seed + 9999,
            )
            eval_results = eval_runner.evaluate_vs_fixed_bots(
                adapter_path=latest_adapter_path,
                tiers=("T0", "T1", "T2", "T3"),
                games_per_tier=cfg.rl.eval_games_per_tier,
                base_seed=100000 + step * 1000,
                include_adhoc_t2=True,
            )
            for key, st in eval_results.items():
                log_row[f"eval/{key}_score"] = st.score_rate
                log_row[f"eval/{key}_win"] = st.win_rate
                log_row[f"eval/{key}_malformed"] = st.malformed_rate

        with metrics_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(log_row) + "\n")

        if wandb_run is not None:
            wandb_run.log(log_row, step=step)

        print(
            f"[Step {step:04d}/{cfg.rl.num_steps}] "
            f"score={summary.score_rate:.3f} mal={summary.malformed_rate:.3f} "
            f"loss={train_stats['loss']:.4f} kl={train_stats['kl']:.4f} "
            f"t_roll={t_rollout:.1f}s t_upd={t_update:.1f}s"
        )

    if wandb_run is not None:
        wandb_run.finish()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run single-GPU LoRA GRPO/PFSP RL loop.")
    parser.add_argument("--config", type=str, default="configs/phase3_vs_bots.yaml")
    args = parser.parse_args()
    run_rl_training(args.config)


if __name__ == "__main__":
    main()
