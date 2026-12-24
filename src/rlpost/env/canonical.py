"""Bidirectional perspective canonicalization for 2v2 Zero-Press Mini-Diplomacy.

Every acting player views the board as:
- Own team = SOUTH, enemy team = NORTH
- Acting player (YOU) = left seat (S1, FS1), units named `u0`, `u1`
- Teammate (PARTNER) = right seat (S2, FS2), units named `p0`, `p1`
- Left enemy (opposite YOU) = (N1, FN1), units named `e0`, `e1`
- Right enemy (opposite PARTNER) = (N2, FN2), units named `f0`, `f1`

All node transforms are involutions (self-inverse), guaranteeing exact symmetry
across all 4 seats.
"""

from __future__ import annotations

from dataclasses import dataclass

from rlpost.env.graph import transform_node
from rlpost.env.types import Order, OrderType, Team

# For each acting player pid:
# (flip_team, flip_side, role_to_world_player_id)
_PERSPECTIVE_TABLE: dict[int, tuple[bool, bool, dict[str, int]]] = {
    0: (False, False, {"u": 0, "p": 1, "e": 2, "f": 3}),
    1: (False, True, {"u": 1, "p": 0, "e": 3, "f": 2}),
    2: (True, False, {"u": 2, "p": 3, "e": 0, "f": 1}),
    3: (True, True, {"u": 3, "p": 2, "e": 1, "f": 0}),
}


@dataclass(frozen=True, slots=True)
class Perspective:
    player_id: int
    flip_team: bool
    flip_side: bool
    role_to_pid: dict[str, int]
    pid_to_role: dict[int, str]

    @classmethod
    def for_player(cls, player_id: int) -> Perspective:
        flip_team, flip_side, role_to_pid = _PERSPECTIVE_TABLE[player_id]
        pid_to_role = {pid: role for role, pid in role_to_pid.items()}
        return cls(
            player_id=player_id,
            flip_team=flip_team,
            flip_side=flip_side,
            role_to_pid=role_to_pid,
            pid_to_role=pid_to_role,
        )

    def node_to_canon(self, world_node: str) -> str:
        return transform_node(world_node, self.flip_team, self.flip_side)

    def node_to_world(self, canon_node: str) -> str:
        # Graph automorphisms are involutions
        return transform_node(canon_node, self.flip_team, self.flip_side)

    def team_to_canon(self, world_team: Team | None) -> Team | None:
        if world_team is None:
            return None
        if not self.flip_team:
            return world_team
        return "NORTH" if world_team == "SOUTH" else "SOUTH"

    def unit_to_canon(self, world_unit_id: str) -> str:
        # World unit ID format: "p{owner}_{slot}", e.g., "p0_0", "p2_1"
        owner_str, slot = world_unit_id[1:].split("_")
        role = self.pid_to_role[int(owner_str)]
        return f"{role}{slot}"

    def unit_to_world(self, canon_unit_id: str) -> str | None:
        if len(canon_unit_id) < 2:
            return None
        role = canon_unit_id[0]
        slot = canon_unit_id[1:]
        if role not in self.role_to_pid or not slot.isdigit():
            return None
        pid = self.role_to_pid[role]
        return f"p{pid}_{slot}"

    def order_to_canon(self, world_order: Order) -> Order:
        canon_uid = self.unit_to_canon(world_order.unit_id)
        if world_order.order_type is OrderType.HOLD:
            return Order.hold(canon_uid)
        if world_order.order_type is OrderType.MOVE:
            assert world_order.dst is not None
            return Order.move(canon_uid, self.node_to_canon(world_order.dst))
        assert world_order.target_unit_id is not None and world_order.dst is not None
        return Order.support(
            canon_uid,
            self.unit_to_canon(world_order.target_unit_id),
            self.node_to_canon(world_order.dst),
        )

    def order_to_world(self, canon_order: Order) -> Order | None:
        world_uid = self.unit_to_world(canon_order.unit_id)
        if world_uid is None:
            return None
        if canon_order.order_type is OrderType.HOLD:
            return Order.hold(world_uid)
        if canon_order.order_type is OrderType.MOVE:
            if canon_order.dst is None:
                return None
            return Order.move(world_uid, self.node_to_world(canon_order.dst))
        if canon_order.target_unit_id is None or canon_order.dst is None:
            return None
        world_target = self.unit_to_world(canon_order.target_unit_id)
        if world_target is None:
            return None
        return Order.support(
            world_uid,
            world_target,
            self.node_to_world(canon_order.dst),
        )


PERSPECTIVES: dict[int, Perspective] = {
    pid: Perspective.for_player(pid) for pid in (0, 1, 2, 3)
}
