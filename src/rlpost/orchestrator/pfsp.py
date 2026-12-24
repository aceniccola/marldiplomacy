"""Prioritized Fictitious Self-Play (PFSP) matchmaker and snapshot pool."""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

OpponentKind = Literal["latest", "snapshot", "bot"]


@dataclass(slots=True)
class SnapshotEntry:
    snapshot_id: str
    adapter_path: str
    step: int
    win_rate: float = 0.5
    games_played: int = 0


@dataclass(frozen=True, slots=True)
class OpponentSpec:
    kind: OpponentKind
    name: str
    adapter_path: str | None = None
    bot_tier: str | None = None


class PFSPMatchmaker:
    """Samples opponent teams via Prioritized Fictitious Self-Play (PFSP).

    Default Phase 4 mix:
    - 50% Latest checkpoint (pure self-play)
    - 30% Historical snapshots weighted by f(p) = p * (1 - p) + eps
    - 20% Fixed heuristic bots (T1-T3) to anchor against drift & forgetting

    Also supports Phase 3 fixed-bot mode (`fixed_bot_tier="T1"` or `"T2"`).
    """

    def __init__(
        self,
        latest_prob: float = 0.50,
        snapshot_prob: float = 0.30,
        bot_prob: float = 0.20,
        bot_tiers: tuple[str, ...] = ("T1", "T2", "T3"),
        fixed_bot_tier: str | None = None,
        win_rate_ema: float = 0.15,
        pfsp_eps: float = 0.05,
        seed: int = 42,
    ) -> None:
        self.latest_prob = latest_prob
        self.snapshot_prob = snapshot_prob
        self.bot_prob = bot_prob
        self.bot_tiers = bot_tiers
        self.fixed_bot_tier = fixed_bot_tier
        self.win_rate_ema = win_rate_ema
        self.pfsp_eps = pfsp_eps
        self.rng = random.Random(seed)
        self.snapshots: dict[str, SnapshotEntry] = {}

    def register_snapshot(self, snapshot_id: str, adapter_path: str, step: int) -> None:
        self.snapshots[snapshot_id] = SnapshotEntry(
            snapshot_id=snapshot_id,
            adapter_path=adapter_path,
            step=step,
            win_rate=0.5,
            games_played=0,
        )

    def pfsp_weight(self, win_rate: float) -> float:
        """Priority weight f(p) = p * (1 - p) + eps (peaks at evenly matched p=0.5)."""
        p = min(1.0, max(0.0, win_rate))
        return p * (1.0 - p) + self.pfsp_eps

    def update_result(self, opponent_name: str, latest_score: float) -> None:
        """Update win-rate EMA for a historical snapshot (`1.0` win, `0.5` draw, `0.0` loss)."""
        entry = self.snapshots.get(opponent_name)
        if entry is None:
            return
        entry.games_played += 1
        if entry.games_played == 1:
            entry.win_rate = latest_score
        else:
            alpha = self.win_rate_ema
            entry.win_rate = (1.0 - alpha) * entry.win_rate + alpha * latest_score

    def sample_opponent(self, latest_adapter_path: str | None = None) -> OpponentSpec:
        """Sample an opponent team specification for one game."""
        if self.fixed_bot_tier is not None:
            return OpponentSpec(
                kind="bot",
                name=f"bot:{self.fixed_bot_tier}",
                bot_tier=self.fixed_bot_tier,
            )

        has_snaps = len(self.snapshots) > 0
        p_latest = self.latest_prob
        p_snap = self.snapshot_prob if has_snaps else 0.0
        p_bot = self.bot_prob
        total = p_latest + p_snap + p_bot
        if total <= 0.0:
            return OpponentSpec(kind="latest", name="latest", adapter_path=latest_adapter_path)

        r = self.rng.random() * total
        if r < p_latest:
            return OpponentSpec(kind="latest", name="latest", adapter_path=latest_adapter_path)
        if r < p_latest + p_snap:
            entries = list(self.snapshots.values())
            weights = [self.pfsp_weight(e.win_rate) for e in entries]
            chosen = self.rng.choices(entries, weights=weights, k=1)[0]
            return OpponentSpec(
                kind="snapshot",
                name=chosen.snapshot_id,
                adapter_path=chosen.adapter_path,
            )

        tier = self.rng.choice(self.bot_tiers)
        return OpponentSpec(kind="bot", name=f"bot:{tier}", bot_tier=tier)

    def save_state(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {"snapshots": [asdict(e) for e in self.snapshots.values()]}
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def load_state(self, path: str | Path) -> None:
        src = Path(path)
        if not src.exists():
            return
        payload = json.loads(src.read_text(encoding="utf-8"))
        self.snapshots = {
            item["snapshot_id"]: SnapshotEntry(**item) for item in payload.get("snapshots", [])
        }
