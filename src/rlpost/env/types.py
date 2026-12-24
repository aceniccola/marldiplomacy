"""Core data types for 2v2 Zero-Press Mini-Diplomacy."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Literal

Team = Literal["SOUTH", "NORTH"]
PlayerId = Literal[0, 1, 2, 3]

PLAYER_TEAM: dict[int, Team] = {
    0: "SOUTH",
    1: "SOUTH",
    2: "NORTH",
    3: "NORTH",
}

PLAYER_PARTNER: dict[int, int] = {
    0: 1,
    1: 0,
    2: 3,
    3: 2,
}

TEAM_PLAYERS: dict[Team, tuple[int, int]] = {
    "SOUTH": (0, 1),
    "NORTH": (2, 3),
}

OPPONENT_TEAM: dict[Team, Team] = {
    "SOUTH": "NORTH",
    "NORTH": "SOUTH",
}


class OrderType(str, Enum):
    HOLD = "HOLD"
    MOVE = "MOVE"
    SUPPORT = "SUPPORT"


@dataclass(frozen=True, slots=True)
class Unit:
    unit_id: str
    owner: int  # 0, 1, 2, or 3
    team: Team
    pos: str

    def moved_to(self, new_pos: str) -> Unit:
        return Unit(unit_id=self.unit_id, owner=self.owner, team=self.team, pos=new_pos)


@dataclass(frozen=True, slots=True)
class Order:
    unit_id: str
    order_type: OrderType
    dst: str | None = None
    target_unit_id: str | None = None

    @staticmethod
    def hold(unit_id: str) -> Order:
        return Order(unit_id=unit_id, order_type=OrderType.HOLD)

    @staticmethod
    def move(unit_id: str, dst: str) -> Order:
        return Order(unit_id=unit_id, order_type=OrderType.MOVE, dst=dst)

    @staticmethod
    def support(unit_id: str, target_unit_id: str, dst: str) -> Order:
        return Order(
            unit_id=unit_id,
            order_type=OrderType.SUPPORT,
            dst=dst,
            target_unit_id=target_unit_id,
        )

    def to_str(self) -> str:
        if self.order_type is OrderType.HOLD:
            return f"{self.unit_id}: HOLD"
        if self.order_type is OrderType.MOVE:
            return f"{self.unit_id}: MOVE {self.dst}"
        return f"{self.unit_id}: SUPPORT {self.target_unit_id} {self.dst}"


@dataclass(slots=True)
class TurnRecord:
    """Simultaneous order + outcome record for one completed turn."""

    turn: int
    positions_before: dict[str, str]
    orders: dict[str, Order]
    succeeded_moves: frozenset[str]
    cut_supports: frozenset[str]
    dislodged_units: frozenset[str]
    positions_after: dict[str, str]
    sc_owners_after: dict[str, Team | None]


@dataclass(slots=True)
class AdjudicationResult:
    """Exact DATC adjudication outcome for one turn."""

    new_units: dict[str, Unit]
    move_succeeded: dict[str, bool]
    support_given: dict[str, bool]
    dislodged: set[str]
    # Successful moves that received at least one uncut support from a teammate (different owner)
    cross_player_supported_moves: set[str] = field(default_factory=set)
    # Successful moves that dislodged an enemy or contested an enemy move
    contested_or_dislodging_moves: set[str] = field(default_factory=set)


@dataclass(slots=True)
class EnvConfig:
    """Configuration for 2v2 Zero-Press Mini-Diplomacy."""

    units_per_player: int = 2
    max_turns: int = 10
    win_scs: int = 4
    history_window: int = 2
    # Reward weights
    shaping_weight: float = 1.0  # Anneal from 1.0 -> 0.0 during training
    sc_diff_reward: float = 0.1
    cross_support_reward: float = 0.05
    format_penalty: float = 0.05
