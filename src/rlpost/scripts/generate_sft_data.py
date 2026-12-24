"""Generate synthetic SFT warmup trajectories from T2/T3 bot games (Phase 2)."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from rlpost.bots import make_bot
from rlpost.env import SYSTEM_PROMPT, EnvConfig, MiniDiplomacyEnv


def generate_sft_dataset(
    output_path: str | Path,
    num_samples: int = 800,
    teacher_tier: str = "T3",
    opponent_tier: str = "T2",
    seed: int = 42,
    units_per_player: int = 2,
) -> int:
    """Play teacher vs opponent games and emit canonical prompt + `<think><orders>` JSONL."""
    teacher = make_bot(teacher_tier)
    opponent = make_bot(opponent_tier)
    cfg = EnvConfig(units_per_player=units_per_player)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    written = 0
    game_idx = 0
    with out.open("w", encoding="utf-8") as fh:
        while written < num_samples:
            env = MiniDiplomacyEnv(config=cfg)
            env.reset(seed=seed + game_idx)
            teacher_south = game_idx % 2 == 0
            seats = (
                {0: teacher, 1: teacher, 2: opponent, 3: opponent}
                if teacher_south
                else {0: opponent, 1: opponent, 2: teacher, 3: teacher}
            )
            teacher_pids = (0, 1) if teacher_south else (2, 3)
            rngs = {
                pid: random.Random((seed + game_idx) * 1009 + pid * 97 + 11)
                for pid in (0, 1, 2, 3)
            }

            while not env.done and written < num_samples:
                actions = {}
                for pid in (0, 1, 2, 3):
                    if pid in teacher_pids and env.player_units(pid):
                        prompt = env.render_prompt(pid)
                        completion = seats[pid].select_completion(env, pid, rngs[pid])
                        record = {
                            "system": SYSTEM_PROMPT,
                            "prompt": prompt,
                            "completion": completion,
                            "teacher": teacher.name,
                            "game_idx": game_idx,
                            "turn": env.turn,
                            "player_id": pid,
                        }
                        fh.write(json.dumps(record) + "\n")
                        written += 1
                        actions[pid] = completion
                        if written >= num_samples:
                            break
                    else:
                        actions[pid] = seats[pid].select_orders(env, pid, rngs[pid])

                if written >= num_samples:
                    break
                env.step(actions, canonical_orders=False)
            game_idx += 1

    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic SFT warmup trajectories.")
    parser.add_argument("--output", type=str, default="data/sft_trajectories.jsonl")
    parser.add_argument("--num-samples", type=int, default=800)
    parser.add_argument("--teacher", type=str, default="T3", choices=["T1", "T2", "T3"])
    parser.add_argument("--opponent", type=str, default="T2", choices=["T0", "T1", "T2", "T3"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    n = generate_sft_dataset(
        output_path=args.output,
        num_samples=args.num_samples,
        teacher_tier=args.teacher,
        opponent_tier=args.opponent,
        seed=args.seed,
    )
    print(f"Generated {n} SFT trajectories -> {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
