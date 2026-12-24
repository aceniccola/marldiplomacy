"""Trajectory buffer and GRPO / Dr. GRPO / RLOO advantage estimation."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Literal

AdvantageMode = Literal["grpo", "dr_grpo", "rloo"]


@dataclass(slots=True)
class Transition:
    """Single player-turn transition for multi-turn RL post-training."""

    game_id: int
    turn_idx: int
    player_id: int
    team_id: str
    matchup_key: str
    prompt_text: str
    completion_text: str
    reward: float
    is_trainable: bool = True
    prompt_ids: list[int] = field(default_factory=list)
    completion_ids: list[int] = field(default_factory=list)
    old_logprobs: list[float] = field(default_factory=list)
    return_g: float = 0.0
    advantage: float = 0.0
    malformed_orders: int = 0
    illegal_orders: int = 0


class TrajectoryBuffer:
    """Stores flattened per-turn transitions and computes returns & group advantages."""

    def __init__(self) -> None:
        self.transitions: list[Transition] = []

    def add(self, transition: Transition) -> None:
        self.transitions.append(transition)

    def extend(self, transitions: list[Transition]) -> None:
        self.transitions.extend(transitions)

    def clear(self) -> None:
        self.transitions.clear()

    def __len__(self) -> int:
        return len(self.transitions)

    def trainable_transitions(self) -> list[Transition]:
        return [t for t in self.transitions if t.is_trainable]

    def compute_returns(self, gamma: float = 0.99) -> None:
        """Compute discounted episode returns G_t = sum_{k=t}^T gamma^(k-t) r_k."""
        trajs: dict[tuple[int, int], list[Transition]] = defaultdict(list)
        for tr in self.transitions:
            trajs[(tr.game_id, tr.player_id)].append(tr)

        for steps in trajs.values():
            steps.sort(key=lambda t: t.turn_idx)
            running = 0.0
            for tr in reversed(steps):
                running = tr.reward + gamma * running
                tr.return_g = running

    def compute_advantages(
        self,
        mode: AdvantageMode = "dr_grpo",
        group_by_matchup: bool = True,
        eps: float = 1e-6,
    ) -> dict[str, float]:
        """Compute group-relative advantages over trainable transitions.

        Modes:
        - `grpo`: A_i = (G_i - mean) / (std + eps)
        - `dr_grpo`: A_i = G_i - mean  (unnormalized by std; avoids difficulty/length bias)
        - `rloo`: A_i = G_i - mean_{j != i}(G_j)
        """
        trainable = self.trainable_transitions()
        if not trainable:
            return {"count": 0.0, "mean_return": 0.0, "std_return": 0.0}

        groups: dict[str, list[Transition]] = defaultdict(list)
        for tr in trainable:
            key = tr.matchup_key if group_by_matchup else "__all__"
            groups[key].append(tr)

        all_returns: list[float] = []
        for items in groups.values():
            n = len(items)
            vals = [t.return_g for t in items]
            all_returns.extend(vals)
            mean_g = sum(vals) / n
            var_g = sum((v - mean_g) ** 2 for v in vals) / max(1, n)
            std_g = math.sqrt(var_g)

            if mode == "grpo":
                for t in items:
                    t.advantage = (t.return_g - mean_g) / (std_g + eps)
            elif mode == "dr_grpo":
                for t in items:
                    t.advantage = t.return_g - mean_g
            elif mode == "rloo":
                if n <= 1:
                    for t in items:
                        t.advantage = 0.0
                else:
                    total = sum(vals)
                    for t in items:
                        loo_mean = (total - t.return_g) / (n - 1)
                        t.advantage = t.return_g - loo_mean
            else:
                raise ValueError(f"Unknown advantage mode: {mode!r}")

        mean_all = sum(all_returns) / len(all_returns)
        std_all = math.sqrt(sum((v - mean_all) ** 2 for v in all_returns) / len(all_returns))
        advs = [t.advantage for t in trainable]
        mean_abs_adv = sum(abs(a) for a in advs) / len(advs)

        return {
            "count": float(len(trainable)),
            "mean_return": mean_all,
            "std_return": std_all,
            "mean_abs_advantage": mean_abs_adv,
        }
