"""2v2 Zero-Press Mini-Diplomacy Environment.

Pure Python, zero ML dependencies, strictly deterministic, and fast-copyable
via `.clone()` for tree search (T3 bot) and rollout branching.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

from rlpost.env.adjudicator import adjudicate, validate_order
from rlpost.env.canonical import PERSPECTIVES, Perspective
from rlpost.env.graph import (
    ADJACENCY,
    NODES,
    NORTH_HOME_SCS,
    SOUTH_HOME_SCS,
    SUPPLY_CENTERS,
)
from rlpost.env.parser import ParseResult, parse_orders_text
from rlpost.env.types import (
    PLAYER_TEAM,
    EnvConfig,
    Order,
    OrderType,
    Team,
    TurnRecord,
    Unit,
)

# Starting unit positions per player (slot 0 = home SC, slot 1 = flank)
_STARTING_POSITIONS: dict[int, tuple[str, str]] = {
    0: ("S1", "FS1"),
    1: ("S2", "FS2"),
    2: ("N1", "FN1"),
    3: ("N2", "FN2"),
}

_MAP_SUMMARY = (
    "MAP (10 nodes; SCs: S1,S2,M1,M2,N1,N2):\n"
    "S1:S2,FS1,M1 | S2:S1,FS2,M2 | FS1:S1,M1,FN1 | FS2:S2,M2,FN2\n"
    "M1:S1,FS1,M2,FN1,N1 | M2:S2,FS2,M1,FN2,N2\n"
    "FN1:N1,M1,FS1 | FN2:N2,M2,FS2 | N1:N2,FN1,M1 | N2:N1,FN2,M2"
)

SYSTEM_PROMPT = (
    "You play 2v2 Zero-Press Mini-Diplomacy (no chat). "
    "Team SOUTH (YOU: u0,u1; PARTNER: p0,p1) vs NORTH (ENEMIES: e0,e1,f0,f1). "
    "Simultaneous orders each turn: HOLD, MOVE <adj>, SUPPORT <ally> <adj_dst>. "
    "Strength = 1 + uncut supports. Enemy attacks cut support unless from dst without dislodging. "
    "Ties bounce; no self/ally dislodgement; dislodged units are destroyed. "
    "Win: first to 4/6 SCs, or most SCs after turn 10 (tiebreak: units). "
    "Think briefly in <think>...</think>, then output exact orders inside <orders>...</orders>."
)


@dataclass(slots=True)
class StepInfo:
    turn: int
    sc_counts: dict[Team, int]
    unit_counts: dict[Team, int]
    winner: Team | None
    draw: bool
    dislodged: set[str] = field(default_factory=set)
    cross_supported_attacks: dict[Team, int] = field(
        default_factory=lambda: {"SOUTH": 0, "NORTH": 0}
    )
    illegal_orders: dict[int, int] = field(default_factory=lambda: {0: 0, 1: 0, 2: 0, 3: 0})
    malformed_orders: dict[int, int] = field(default_factory=lambda: {0: 0, 1: 0, 2: 0, 3: 0})


class MiniDiplomacyEnv:
    """Deterministic 2v2 Zero-Press Mini-Diplomacy environment."""

    def __init__(self, config: EnvConfig | None = None) -> None:
        self.config: EnvConfig = config or EnvConfig()
        if self.config.units_per_player not in (1, 2):
            raise ValueError("units_per_player must be 1 or 2")
        self.turn: int = 0
        self.units: dict[str, Unit] = {}
        self.sc_owners: dict[str, Team | None] = {}
        self.history: list[TurnRecord] = []
        self.done: bool = False
        self.winner: Team | None = None
        self.seed: int = 0
        self.rng: random.Random = random.Random(0)
        self.reset(seed=0)

    def reset(self, seed: int | None = None) -> dict[int, dict[str, Any]]:
        """Reset the game to the initial symmetric state."""
        self.seed = 0 if seed is None else seed
        self.rng = random.Random(self.seed)
        self.turn = 0
        self.done = False
        self.winner = None
        self.history = []

        self.sc_owners = {sc: None for sc in SUPPLY_CENTERS}
        for sc in SOUTH_HOME_SCS:
            self.sc_owners[sc] = "SOUTH"
        for sc in NORTH_HOME_SCS:
            self.sc_owners[sc] = "NORTH"

        self.units = {}
        for pid in (0, 1, 2, 3):
            team = PLAYER_TEAM[pid]
            starts = _STARTING_POSITIONS[pid][: self.config.units_per_player]
            for slot, node in enumerate(starts):
                uid = f"p{pid}_{slot}"
                self.units[uid] = Unit(unit_id=uid, owner=pid, team=team, pos=node)

        return self.get_observations()

    def clone(self) -> MiniDiplomacyEnv:
        """Fast copy of the environment state (for T3 search & branching)."""
        copy_env = MiniDiplomacyEnv.__new__(MiniDiplomacyEnv)
        copy_env.config = self.config
        copy_env.turn = self.turn
        copy_env.units = dict(self.units)  # Unit is frozen/immutable
        copy_env.sc_owners = dict(self.sc_owners)
        copy_env.history = list(self.history)
        copy_env.done = self.done
        copy_env.winner = self.winner
        copy_env.seed = self.seed
        copy_env.rng = random.Random(self.seed)
        return copy_env

    def sc_counts(self) -> dict[Team, int]:
        south = sum(1 for owner in self.sc_owners.values() if owner == "SOUTH")
        north = sum(1 for owner in self.sc_owners.values() if owner == "NORTH")
        return {"SOUTH": south, "NORTH": north}

    def unit_counts(self) -> dict[Team, int]:
        south = sum(1 for u in self.units.values() if u.team == "SOUTH")
        north = sum(1 for u in self.units.values() if u.team == "NORTH")
        return {"SOUTH": south, "NORTH": north}

    def player_units(self, player_id: int) -> list[Unit]:
        """Return alive units owned by player_id in deterministic slot order."""
        return sorted(
            (u for u in self.units.values() if u.owner == player_id),
            key=lambda u: u.unit_id,
        )

    def get_legal_actions(self, player_id: int, canonical: bool = False) -> dict[str, list[Order]]:
        """Return legal orders per alive unit owned by `player_id`.

        If `canonical=True`, unit IDs and destination nodes are mapped to the
        player's canonical perspective (`u0`, `u1`, `S1`, ...).
        """
        persp = PERSPECTIVES[player_id]
        team = PLAYER_TEAM[player_id]
        team_units = [u for u in self.units.values() if u.team == team]
        result: dict[str, list[Order]] = {}

        for u in self.player_units(player_id):
            legal: list[Order] = [Order.hold(u.unit_id)]
            for adj in ADJACENCY[u.pos]:
                legal.append(Order.move(u.unit_id, adj))
            for ally in team_units:
                if ally.unit_id == u.unit_id:
                    continue
                for adj in ADJACENCY[u.pos]:
                    if adj == ally.pos or adj in ADJACENCY[ally.pos]:
                        legal.append(Order.support(u.unit_id, ally.unit_id, adj))
            if canonical:
                canon_uid = persp.unit_to_canon(u.unit_id)
                result[canon_uid] = [persp.order_to_canon(o) for o in legal]
            else:
                result[u.unit_id] = legal

        return result

    def get_observations(self) -> dict[int, dict[str, Any]]:
        """Return canonical structured observations for all 4 players."""
        return {pid: self.get_observation(pid) for pid in (0, 1, 2, 3)}

    def get_observation(self, player_id: int) -> dict[str, Any]:
        """Return canonical observation dict for a single player."""
        persp = PERSPECTIVES[player_id]
        canon_units: dict[str, str] = {}
        for uid, u in sorted(self.units.items()):
            canon_units[persp.unit_to_canon(uid)] = persp.node_to_canon(u.pos)

        canon_scs: dict[str, Team | None] = {}
        for sc in sorted(SUPPLY_CENTERS):
            canon_scs[persp.node_to_canon(sc)] = persp.team_to_canon(self.sc_owners[sc])

        my_units = [persp.unit_to_canon(u.unit_id) for u in self.player_units(player_id)]
        team_scs = sum(1 for v in canon_scs.values() if v == "SOUTH")
        enemy_scs = sum(1 for v in canon_scs.values() if v == "NORTH")

        return {
            "turn": self.turn,
            "max_turns": self.config.max_turns,
            "my_units": my_units,
            "units": canon_units,
            "sc_owners": canon_scs,
            "sc_score": {"SOUTH": team_scs, "NORTH": enemy_scs},
            "done": self.done,
            "prompt": self.render_prompt(player_id),
        }

    def render_prompt(self, player_id: int) -> str:
        """Render a compact (<~280 token) canonical prompt for `player_id`."""
        persp: Perspective = PERSPECTIVES[player_id]

        # SC breakdown
        south_scs: list[str] = []
        north_scs: list[str] = []
        neutral_scs: list[str] = []
        for sc in sorted(SUPPLY_CENTERS):
            c_sc = persp.node_to_canon(sc)
            owner = persp.team_to_canon(self.sc_owners[sc])
            if owner == "SOUTH":
                south_scs.append(c_sc)
            elif owner == "NORTH":
                north_scs.append(c_sc)
            else:
                neutral_scs.append(c_sc)
        south_scs.sort()
        north_scs.sort()
        neutral_scs.sort()

        # Unit positions grouped by role
        groups: dict[str, list[str]] = {"u": [], "p": [], "e": [], "f": []}
        for uid, u in sorted(self.units.items()):
            c_uid = persp.unit_to_canon(uid)
            c_pos = persp.node_to_canon(u.pos)
            groups[c_uid[0]].append(f"{c_uid}@{c_pos}")

        you_str = ", ".join(groups["u"]) if groups["u"] else "none"
        partner_str = ", ".join(groups["p"]) if groups["p"] else "none"
        enemy_str = ", ".join(groups["e"] + groups["f"]) if (groups["e"] or groups["f"]) else "none"

        lines = [
            _MAP_SUMMARY,
            f"TURN: {self.turn + 1}/{self.config.max_turns} | SCs: SOUTH {len(south_scs)} ({','.join(south_scs) or '-'}) vs NORTH {len(north_scs)} ({','.join(north_scs) or '-'}) | Neutral: {','.join(neutral_scs) or '-'}",
            f"UNITS: YOU=[{you_str}] PARTNER=[{partner_str}] ENEMY=[{enemy_str}]",
        ]

        # Last K turns of simultaneous history
        recent = self.history[-self.config.history_window :] if self.config.history_window > 0 else []
        if recent:
            lines.append("RECENT HISTORY:")
            for rec in recent:
                parts: list[str] = []
                for uid in sorted(rec.orders.keys()):
                    c_order = persp.order_to_canon(rec.orders[uid])
                    tag = ""
                    if uid in rec.dislodged_units:
                        tag = "[X]"
                    elif c_order.order_type is OrderType.MOVE:
                        tag = "[OK]" if uid in rec.succeeded_moves else "[BOUNCE]"
                    elif c_order.order_type is OrderType.SUPPORT and uid in rec.cut_supports:
                        tag = "[CUT]"
                    parts.append(f"{c_order.to_str()}{tag}")
                lines.append(f"T{rec.turn}: " + "; ".join(parts))

        my_canon_units = [persp.unit_to_canon(u.unit_id) for u in self.player_units(player_id)]
        if my_canon_units:
            legal = self.get_legal_actions(player_id, canonical=True)
            lines.append("YOUR UNITS & ADJACENT NODES:")
            for c_uid in my_canon_units:
                # Find pos
                w_uid = persp.unit_to_world(c_uid)
                assert w_uid is not None
                c_pos = persp.node_to_canon(self.units[w_uid].pos)
                adjs = ",".join(ADJACENCY[c_pos])
                # Show valid support targets concisely
                sup_targets = sorted(
                    {
                        f"{o.target_unit_id}->{o.dst}"
                        for o in legal[c_uid]
                        if o.order_type is OrderType.SUPPORT
                    }
                )
                sup_str = f" | can SUPPORT: {','.join(sup_targets)}" if sup_targets else ""
                lines.append(f"  {c_uid}@{c_pos} adj=[{adjs}]{sup_str}")
            lines.append(
                f"Output orders for {', '.join(my_canon_units)} inside <orders>...</orders>."
            )
        else:
            lines.append("You have no remaining units. Output empty <orders></orders>.")

        return "\n".join(lines)

    def parse_player_text(self, player_id: int, text: str) -> tuple[dict[str, Order], ParseResult]:
        """Parse canonical LLM text for `player_id` and map to world Orders."""
        persp = PERSPECTIVES[player_id]
        my_world_units = self.player_units(player_id)
        expected_canon = [persp.unit_to_canon(u.unit_id) for u in my_world_units]
        parse_res = parse_orders_text(text, expected_canon)

        world_orders: dict[str, Order] = {}
        for c_uid, c_order in parse_res.canonical_orders.items():
            w_order = persp.order_to_world(c_order)
            w_uid = persp.unit_to_world(c_uid)
            assert w_uid is not None
            if w_order is None:
                parse_res.malformed_count += 1
                world_orders[w_uid] = Order.hold(w_uid)
            else:
                world_orders[w_uid] = w_order
        return world_orders, parse_res

    def step(
        self,
        actions: dict[int, dict[str, Order] | str],
        canonical_orders: bool = False,
    ) -> tuple[dict[int, dict[str, Any]], dict[int, float], bool, StepInfo]:
        """Advance the environment by one simultaneous turn.

        `actions` maps player_id -> either:
          - `dict[unit_id, Order]` (world IDs if `canonical_orders=False`, canonical if `True`), OR
          - `str` (raw LLM completion containing `<orders>...</orders>` in canonical form).
        """
        if self.done:
            raise RuntimeError("Cannot step a finished MiniDiplomacyEnv; call reset() first.")

        sc_before = self.sc_counts()
        sc_diff_before_south = sc_before["SOUTH"] - sc_before["NORTH"]
        positions_before = {uid: u.pos for uid, u in self.units.items()}

        world_orders: dict[str, Order] = {}
        illegal_counts: dict[int, int] = {0: 0, 1: 0, 2: 0, 3: 0}
        malformed_counts: dict[int, int] = {0: 0, 1: 0, 2: 0, 3: 0}

        for pid in (0, 1, 2, 3):
            persp = PERSPECTIVES[pid]
            my_units = self.player_units(pid)
            my_uids = {u.unit_id for u in my_units}
            act = actions.get(pid)

            player_world_orders: dict[str, Order] = {}
            if isinstance(act, str):
                parsed_world, parse_res = self.parse_player_text(pid, act)
                malformed_counts[pid] += parse_res.malformed_count
                player_world_orders = parsed_world
            elif isinstance(act, dict):
                if canonical_orders:
                    for c_uid, c_order in act.items():
                        w_order = persp.order_to_world(c_order)
                        w_uid = persp.unit_to_world(c_uid)
                        if w_order is None or w_uid is None or w_uid not in my_uids:
                            illegal_counts[pid] += 1
                        else:
                            player_world_orders[w_uid] = w_order
                else:
                    for w_uid, w_order in act.items():
                        if w_uid not in my_uids:
                            illegal_counts[pid] += 1
                        else:
                            player_world_orders[w_uid] = w_order

            # Validate every owned unit's order; illegal/missing defaults to HOLD
            for u in my_units:
                order = player_world_orders.get(u.unit_id)
                if order is None:
                    # Only count as illegal if not already counted as malformed string
                    if not isinstance(act, str):
                        illegal_counts[pid] += 1
                    world_orders[u.unit_id] = Order.hold(u.unit_id)
                elif not validate_order(order, self.units):
                    illegal_counts[pid] += 1
                    world_orders[u.unit_id] = Order.hold(u.unit_id)
                else:
                    world_orders[u.unit_id] = order

        # Adjudicate simultaneous orders
        adj_res = adjudicate(self.units, world_orders)
        self.units = adj_res.new_units
        self.turn += 1

        # Update Supply Center ownership (sticky ownership when vacated)
        captured_new_sc_units: set[str] = set()
        for uid, u in self.units.items():
            if u.pos in SUPPLY_CENTERS:
                prev_owner = self.sc_owners[u.pos]
                if prev_owner != u.team:
                    captured_new_sc_units.add(uid)
                self.sc_owners[u.pos] = u.team

        # Record turn history
        succeeded_moves = frozenset(uid for uid, ok in adj_res.move_succeeded.items() if ok)
        cut_supports = frozenset(uid for uid, ok in adj_res.support_given.items() if not ok)
        self.history.append(
            TurnRecord(
                turn=self.turn,
                positions_before=positions_before,
                orders=world_orders,
                succeeded_moves=succeeded_moves,
                cut_supports=cut_supports,
                dislodged_units=frozenset(adj_res.dislodged),
                positions_after={uid: u.pos for uid, u in self.units.items()},
                sc_owners_after=dict(self.sc_owners),
            )
        )

        # Count meaningful cross-player supported attacks (anti-farming condition)
        cross_supported_counts: dict[Team, int] = {"SOUTH": 0, "NORTH": 0}
        for uid in adj_res.cross_player_supported_moves:
            if (
                uid in adj_res.contested_or_dislodging_moves or uid in captured_new_sc_units
            ) and uid in self.units:
                cross_supported_counts[self.units[uid].team] += 1

        # Check termination & winner
        sc_after = self.sc_counts()
        unit_after = self.unit_counts()
        draw = False
        if sc_after["SOUTH"] >= self.config.win_scs and sc_after["NORTH"] < self.config.win_scs:
            self.done = True
            self.winner = "SOUTH"
        elif sc_after["NORTH"] >= self.config.win_scs and sc_after["SOUTH"] < self.config.win_scs:
            self.done = True
            self.winner = "NORTH"
        elif self.turn >= self.config.max_turns:
            self.done = True
            if sc_after["SOUTH"] > sc_after["NORTH"]:
                self.winner = "SOUTH"
            elif sc_after["NORTH"] > sc_after["SOUTH"]:
                self.winner = "NORTH"
            elif unit_after["SOUTH"] > unit_after["NORTH"]:
                self.winner = "SOUTH"
            elif unit_after["NORTH"] > unit_after["SOUTH"]:
                self.winner = "NORTH"
            else:
                self.winner = None
                draw = True

        # Compute rewards
        sc_diff_after_south = sc_after["SOUTH"] - sc_after["NORTH"]
        delta_sc_south = sc_diff_after_south - sc_diff_before_south
        shaping = self.config.shaping_weight

        rewards: dict[int, float] = {}
        for pid in (0, 1, 2, 3):
            team = PLAYER_TEAM[pid]
            r = 0.0
            # Terminal shared team reward
            if self.done:
                if self.winner == team:
                    r += 1.0
                elif self.winner is not None:
                    r -= 1.0
            # Dense gameplay shaping (annealed via shaping_weight)
            if shaping > 0.0:
                delta_sc = delta_sc_south if team == "SOUTH" else -delta_sc_south
                r += shaping * self.config.sc_diff_reward * delta_sc
                r += shaping * self.config.cross_support_reward * cross_supported_counts[team]
            # Per-player illegal / malformed penalty (always active)
            bad_orders = illegal_counts[pid] + malformed_counts[pid]
            if bad_orders > 0:
                r -= self.config.format_penalty * bad_orders
            rewards[pid] = r

        info = StepInfo(
            turn=self.turn,
            sc_counts=sc_after,
            unit_counts=unit_after,
            winner=self.winner,
            draw=draw,
            dislodged=adj_res.dislodged,
            cross_supported_attacks=cross_supported_counts,
            illegal_orders=illegal_counts,
            malformed_orders=malformed_counts,
        )
        return self.get_observations(), rewards, self.done, info

    def render_ascii(self) -> str:
        """Human-readable board visualization for debugging."""
        occ = {u.pos: u.unit_id for u in self.units.values()}

        def cell(node: str) -> str:
            u = occ.get(node, "---")
            owner = ""
            if node in SUPPLY_CENTERS:
                ow = self.sc_owners[node]
                owner = f"({ow[0]})" if ow else "(.)"
            return f"{node}{owner}:{u}"

        rows = [
            f"Turn {self.turn}/{self.config.max_turns} | SCs={self.sc_counts()} | Units={self.unit_counts()}",
            f"  {cell('N1'):<14} --- {cell('N2'):<14}",
            "   |    \\         /    |",
            f"  {cell('FN1'):<14}   {cell('FN2'):<14}",
            "   |    \\         /    |",
            f"  {cell('M1'):<14} --- {cell('M2'):<14}",
            "   |    /         \\    |",
            f"  {cell('FS1'):<14}   {cell('FS2'):<14}",
            "   |    /         \\    |",
            f"  {cell('S1'):<14} --- {cell('S2'):<14}",
        ]
        return "\n".join(rows)


__all__ = [
    "ADJACENCY",
    "NODES",
    "SUPPLY_CENTERS",
    "SYSTEM_PROMPT",
    "EnvConfig",
    "MiniDiplomacyEnv",
    "Order",
    "OrderType",
    "StepInfo",
    "Team",
    "Unit",
]
