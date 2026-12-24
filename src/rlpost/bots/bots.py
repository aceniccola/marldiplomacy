"""Fixed benchmark bots (T0-T3) for 2v2 Zero-Press Mini-Diplomacy.

Tiers:
- T0 (RandomLegalBot): Uniformly samples valid HOLD/MOVE/SUPPORT.
- T1 (IndependentGreedyBot): Moves toward nearest unowned SC; attacks adjacent
  enemies; never issues SUPPORT.
- T2 (HeuristicSupportBot): Coordinates SUPPORT onto contested/defended SCs and
  attempts to cut enemy supports on contested SCs.
- T3 (JointOnePlySearchBot): Evaluates candidate joint team plans via 1-ply
  lookahead against assumed enemy responses (greedy + heuristic support) using
  a heuristic board score (SCs + units + center control + SC proximity).
"""

from __future__ import annotations

import itertools
import random
from abc import ABC, abstractmethod

from rlpost.env.adjudicator import adjudicate
from rlpost.env.canonical import PERSPECTIVES
from rlpost.env.env import MiniDiplomacyEnv
from rlpost.env.graph import (
    ADJACENCY,
    ADJACENCY_SET,
    MIDFIELD_SCS,
    SHORTEST_PATHS,
    SUPPLY_CENTERS,
)
from rlpost.env.parser import format_orders_block
from rlpost.env.types import (
    OPPONENT_TEAM,
    PLAYER_PARTNER,
    PLAYER_TEAM,
    TEAM_PLAYERS,
    Order,
    OrderType,
    Team,
    Unit,
)


class BaseBot(ABC):
    """Abstract base class for deterministic/seeded Mini-Diplomacy bots."""

    name: str = "base"

    @abstractmethod
    def select_orders(
        self,
        env: MiniDiplomacyEnv,
        player_id: int,
        rng: random.Random,
    ) -> dict[str, Order]:
        """Return world-space orders for `player_id`'s alive units."""

    def select_completion(
        self,
        env: MiniDiplomacyEnv,
        player_id: int,
        rng: random.Random,
    ) -> str:
        """Return a canonical `<think>...</think><orders>...</orders>` completion (for SFT)."""
        persp = PERSPECTIVES[player_id]
        world_orders = self.select_orders(env, player_id, rng)
        canon_orders = [
            persp.order_to_canon(world_orders[u.unit_id])
            for u in env.player_units(player_id)
            if u.unit_id in world_orders
        ]
        thought = self._build_thought(env, player_id, canon_orders)
        return f"<think>\n{thought}\n</think>\n{format_orders_block(canon_orders)}"

    def _build_thought(
        self,
        env: MiniDiplomacyEnv,
        player_id: int,
        canon_orders: list[Order],
    ) -> str:
        obs = env.get_observation(player_id)
        sc_s = obs["sc_score"]["SOUTH"]
        sc_n = obs["sc_score"]["NORTH"]
        summary = "; ".join(o.to_str() for o in canon_orders) if canon_orders else "no units"
        return (
            f"Turn {obs['turn'] + 1}: SCs SOUTH {sc_s} vs NORTH {sc_n}. "
            f"Coordinating {self.name} plan: {summary}."
        )


def _unowned_scs(env: MiniDiplomacyEnv, team: Team) -> list[str]:
    return [sc for sc in SUPPLY_CENTERS if env.sc_owners[sc] != team]


def _nearest_sc_dist(node: str, targets: list[str]) -> int:
    if not targets:
        return 0
    return min(SHORTEST_PATHS[node][t] for t in targets)


def _node_priority(env: MiniDiplomacyEnv, node: str, team: Team) -> float:
    """Static desirability of occupying `node` for `team`."""
    enemy_team = OPPONENT_TEAM[team]
    score = 0.0
    if node in SUPPLY_CENTERS:
        owner = env.sc_owners[node]
        if owner == enemy_team:
            score += 10.0
        elif owner is None:
            score += 8.0
        else:
            score += 3.0
    if node in MIDFIELD_SCS:
        score += 1.5
    return score


class RandomLegalBot(BaseBot):
    """T0: Uniformly samples legal HOLD/MOVE/SUPPORT orders."""

    name = "T0_Random"

    def select_orders(
        self,
        env: MiniDiplomacyEnv,
        player_id: int,
        rng: random.Random,
    ) -> dict[str, Order]:
        legal = env.get_legal_actions(player_id, canonical=False)
        return {uid: rng.choice(opts) for uid, opts in legal.items()}


class IndependentGreedyBot(BaseBot):
    """T1: Moves toward nearest unowned SC; attacks adjacent enemies; never supports."""

    name = "T1_Greedy"

    def select_orders(
        self,
        env: MiniDiplomacyEnv,
        player_id: int,
        rng: random.Random,
    ) -> dict[str, Order]:
        team = PLAYER_TEAM[player_id]
        enemy_team = OPPONENT_TEAM[team]
        unowned = _unowned_scs(env, team)
        occ: dict[str, Unit] = {u.pos: u for u in env.units.values()}
        enemy_positions = {u.pos for u in env.units.values() if u.team == enemy_team}

        orders: dict[str, Order] = {}
        claimed_dsts: set[str] = set()

        my_units = env.player_units(player_id)
        # Randomize unit evaluation order slightly to keep symmetry clean
        ordered_units = list(my_units)
        rng.shuffle(ordered_units)

        for u in ordered_units:
            candidates: list[tuple[float, Order]] = []
            cur_dist = _nearest_sc_dist(u.pos, unowned)

            # Evaluate HOLD
            hold_score = 0.0
            if u.pos in SUPPLY_CENTERS and env.sc_owners[u.pos] == team:
                threatened = any(adj in enemy_positions for adj in ADJACENCY[u.pos])
                hold_score += 5.0 if threatened else 1.5
            hold_score += rng.uniform(0.0, 0.25)
            candidates.append((hold_score, Order.hold(u.unit_id)))

            # Evaluate MOVE to each adjacent node (never SUPPORT)
            for adj in ADJACENCY[u.pos]:
                if adj in claimed_dsts:
                    continue
                score = 0.0
                occ_u = occ.get(adj)
                if occ_u is not None and occ_u.team == team:
                    # Don't knowingly bump a friendly unit
                    score -= 6.0
                if adj in SUPPLY_CENTERS:
                    owner = env.sc_owners[adj]
                    if owner == enemy_team:
                        score += 11.0
                    elif owner is None:
                        score += 9.0
                    else:
                        # Defend own SC if threatened
                        if any(n in enemy_positions for n in ADJACENCY[adj]):
                            score += 4.5
                        else:
                            score += 0.5
                if occ_u is not None and occ_u.team == enemy_team:
                    score += 4.5
                new_dist = _nearest_sc_dist(adj, unowned)
                score += 2.5 * (cur_dist - new_dist)
                if adj in MIDFIELD_SCS:
                    score += 1.0
                score += rng.uniform(0.0, 0.25)
                candidates.append((score, Order.move(u.unit_id, adj)))

            best_order = max(candidates, key=lambda x: x[0])[1]
            orders[u.unit_id] = best_order
            if best_order.order_type is OrderType.MOVE and best_order.dst is not None:
                claimed_dsts.add(best_order.dst)

        return orders


def _plan_t2_team_orders(
    env: MiniDiplomacyEnv,
    team: Team,
    rng: random.Random,
    player_filter: int | None = None,
) -> dict[str, Order]:
    """Heuristic Support planner shared across team conventions (zero-chat).

    Because both teammates run the same symmetric canonical logic on the shared
    board state, they implicitly agree on:
      - Who attacks a contested SC and who provides SUPPORT (2v1 push).
      - When to cut an enemy supporter adjacent to a contested SC.
      - When to support a teammate defending a threatened SC.
    """
    enemy_team = OPPONENT_TEAM[team]
    team_units = sorted(
        (u for u in env.units.values() if u.team == team),
        key=lambda u: u.unit_id,
    )
    enemy_units = [u for u in env.units.values() if u.team == enemy_team]
    occ: dict[str, Unit] = {u.pos: u for u in env.units.values()}
    unowned = _unowned_scs(env, team)

    if not team_units:
        return {}

    assigned: dict[str, Order] = {}
    claimed_dsts: set[str] = set()
    used_units: set[str] = set()

    # Deterministic canonical key for a node/unit from team perspective so
    # SOUTH and NORTH break ties identically (symmetrically, using rng only on ties).
    def enemy_threat_count(node: str) -> int:
        return sum(1 for e in enemy_units if e.pos == node or node in ADJACENCY_SET[e.pos])

    # 1. Identify high-value contested SCs (unowned/enemy SCs reachable by >= 2 team units)
    target_scs = sorted(
        unowned,
        key=lambda sc: (
            -(10 if env.sc_owners[sc] == enemy_team else 8),
            -enemy_threat_count(sc),
            rng.random(),
        ),
    )

    for sc in target_scs:
        adj_allies = [
            u for u in team_units if u.unit_id not in used_units and sc in ADJACENCY_SET[u.pos]
        ]
        # Prefer pushing with 2 units if enemy occupies or threatens the SC
        threat = enemy_threat_count(sc)
        if len(adj_allies) >= 2 and threat >= 1:
            # Choose attacker: prefer unit NOT on an owned threatened SC (or non-flank if equal)
            def _attacker_rank(u: Unit) -> tuple[int, int, str]:
                on_owned_sc = 1 if (u.pos in SUPPLY_CENTERS and env.sc_owners[u.pos] == team) else 0
                is_flank = 0 if u.pos not in SUPPLY_CENTERS else 1
                # Prefer moving the unit that is NOT defending a threatened home SC,
                # and prefer slot 0 (home/midfield) to take the SC while flank supports
                return (
                    1 if (on_owned_sc and enemy_threat_count(u.pos) > 0) else 0,
                    0 if u.unit_id.endswith("_0") else 1,
                    is_flank,
                )

            adj_allies.sort(key=_attacker_rank)
            attacker = adj_allies[0]
            supporter = adj_allies[1]

            # Check if a 3rd unit can cut an enemy supporter threatening this SC
            assigned[attacker.unit_id] = Order.move(attacker.unit_id, sc)
            assigned[supporter.unit_id] = Order.support(supporter.unit_id, attacker.unit_id, sc)
            used_units.add(attacker.unit_id)
            used_units.add(supporter.unit_id)
            claimed_dsts.add(sc)

    # 2. Defend owned SCs threatened by >= 2 enemies with HOLD + SUPPORT
    owned_scs = [sc for sc in SUPPLY_CENTERS if env.sc_owners[sc] == team]
    for sc in owned_scs:
        occupant = occ.get(sc)
        if occupant is None or occupant.team != team or occupant.unit_id in used_units:
            continue
        threat = enemy_threat_count(sc)
        if threat >= 2:
            supporters = [
                u
                for u in team_units
                if u.unit_id not in used_units
                and u.unit_id != occupant.unit_id
                and sc in ADJACENCY_SET[u.pos]
            ]
            assigned[occupant.unit_id] = Order.hold(occupant.unit_id)
            used_units.add(occupant.unit_id)
            claimed_dsts.add(sc)
            if supporters:
                sup = supporters[0]
                assigned[sup.unit_id] = Order.support(sup.unit_id, occupant.unit_id, sc)
                used_units.add(sup.unit_id)

    # 3. Cut potential enemy supports on contested SCs
    for u in team_units:
        if u.unit_id in used_units:
            continue
        # Look for adjacent enemy units that are themselves adjacent to a contested SC
        cut_targets = [
            e
            for e in enemy_units
            if e.pos in ADJACENCY_SET[u.pos]
            and any(
                sc in ADJACENCY_SET[e.pos] and sc in SUPPLY_CENTERS
                for sc in SUPPLY_CENTERS
            )
            and e.pos not in claimed_dsts
        ]
        if cut_targets:
            # Prefer cutting an enemy on a flank (non-SC) who is likely supporting an SC push
            cut_targets.sort(
                key=lambda e: (
                    0 if e.pos not in SUPPLY_CENTERS else 1,
                    -len([s for s in SUPPLY_CENTERS if s in ADJACENCY_SET[e.pos]]),
                )
            )
            best_cut = cut_targets[0]
            # Only cut if we don't have a free uncontested SC to grab immediately
            free_scs = [
                adj
                for adj in ADJACENCY[u.pos]
                if adj in unowned
                and adj not in claimed_dsts
                and enemy_threat_count(adj) == 0
            ]
            if not free_scs:
                assigned[u.unit_id] = Order.move(u.unit_id, best_cut.pos)
                used_units.add(u.unit_id)
                claimed_dsts.add(best_cut.pos)

    # 4. Remaining units: support an already-assigned ally push if adjacent, else move greedily
    for u in team_units:
        if u.unit_id in used_units:
            continue
        # Can we add support to an ally moving into a contested SC?
        support_opt: Order | None = None
        for ally_id, ally_ord in assigned.items():
            if (
                ally_ord.order_type is OrderType.MOVE
                and ally_ord.dst in SUPPLY_CENTERS
                and ally_ord.dst in ADJACENCY_SET[u.pos]
                and enemy_threat_count(ally_ord.dst) >= 1
            ):
                support_opt = Order.support(u.unit_id, ally_id, ally_ord.dst)
                break
        if support_opt is not None:
            assigned[u.unit_id] = support_opt
            used_units.add(u.unit_id)
            continue

        # Otherwise move toward nearest unowned SC without colliding with claimed_dsts
        cur_dist = _nearest_sc_dist(u.pos, unowned)
        best_score = -1e9
        best_ord = Order.hold(u.unit_id)

        # Hold option
        h_score = 0.0
        if u.pos in SUPPLY_CENTERS and env.sc_owners[u.pos] == team:
            h_score = 6.0 if enemy_threat_count(u.pos) >= 1 else 2.0
        h_score += rng.uniform(0.0, 0.1)
        best_score = h_score

        for adj in ADJACENCY[u.pos]:
            if adj in claimed_dsts:
                continue
            occ_u = occ.get(adj)
            if occ_u is not None and occ_u.team == team:
                # Only follow if occupant is moving out
                occ_ord = assigned.get(occ_u.unit_id)
                if occ_ord is None or occ_ord.order_type is not OrderType.MOVE:
                    continue
            sc_val = _node_priority(env, adj, team)
            new_dist = _nearest_sc_dist(adj, unowned)
            score = sc_val + 2.5 * (cur_dist - new_dist)
            if occ_u is not None and occ_u.team == enemy_team:
                score += 2.0
            score += rng.uniform(0.0, 0.1)
            if score > best_score:
                best_score = score
                best_ord = Order.move(u.unit_id, adj)

        assigned[u.unit_id] = best_ord
        used_units.add(u.unit_id)
        if best_ord.order_type is OrderType.MOVE and best_ord.dst is not None:
            claimed_dsts.add(best_ord.dst)

    if player_filter is not None:
        return {
            u.unit_id: assigned[u.unit_id]
            for u in env.player_units(player_filter)
            if u.unit_id in assigned
        }
    return assigned


class HeuristicSupportBot(BaseBot):
    """T2: Implicitly coordinates SUPPORT pushes/defenses and cuts enemy supports."""

    name = "T2_Support"

    def select_orders(
        self,
        env: MiniDiplomacyEnv,
        player_id: int,
        rng: random.Random,
    ) -> dict[str, Order]:
        # Derive a shared team seed from the board state so both teammates
        # resolve tie-breaks identically without communication!
        team = PLAYER_TEAM[player_id]
        board_sig = (
            env.turn,
            tuple(sorted((uid, u.pos) for uid, u in env.units.items())),
            tuple(sorted(env.sc_owners.items())),
            team,
        )
        shared_rng = random.Random(hash(board_sig) ^ env.seed)
        return _plan_t2_team_orders(env, team, shared_rng, player_filter=player_id)


def evaluate_board(
    units: dict[str, Unit],
    sc_owners: dict[str, Team | None],
    team: Team,
    win_scs: int = 4,
) -> float:
    """Heuristic board evaluation from `team`'s perspective."""
    enemy = OPPONENT_TEAM[team]
    my_scs = sum(1 for ow in sc_owners.values() if ow == team)
    en_scs = sum(1 for ow in sc_owners.values() if ow == enemy)

    if my_scs >= win_scs and en_scs < win_scs:
        return 100.0 + (my_scs - en_scs)
    if en_scs >= win_scs and my_scs < win_scs:
        return -100.0 + (my_scs - en_scs)

    my_units = [u for u in units.values() if u.team == team]
    en_units = [u for u in units.values() if u.team == enemy]

    sc_diff = my_scs - en_scs
    unit_diff = len(my_units) - len(en_units)

    # Center control (M1, M2 occupancy)
    my_center = sum(1 for u in my_units if u.pos in MIDFIELD_SCS)
    en_center = sum(1 for u in en_units if u.pos in MIDFIELD_SCS)

    # Proximity of alive units to unowned SCs
    my_targets = [sc for sc in SUPPLY_CENTERS if sc_owners[sc] != team]
    en_targets = [sc for sc in SUPPLY_CENTERS if sc_owners[sc] != enemy]

    my_prox = (
        sum(max(0, 3 - _nearest_sc_dist(u.pos, my_targets)) for u in my_units)
        if my_targets
        else 0
    )
    en_prox = (
        sum(max(0, 3 - _nearest_sc_dist(u.pos, en_targets)) for u in en_units)
        if en_targets
        else 0
    )

    # Bonus for protecting owned SCs threatened by enemy units
    en_positions = {u.pos for u in en_units}
    my_positions = {u.pos for u in my_units}
    defended_home = 0.0
    for sc in SUPPLY_CENTERS:
        if sc_owners[sc] == team:
            threatened = any(adj in en_positions for adj in ADJACENCY[sc])
            if threatened and sc in my_positions:
                defended_home += 0.8
            elif threatened and sc not in my_positions:
                defended_home -= 1.2

    return (
        10.0 * sc_diff
        + 5.0 * unit_diff
        + 1.5 * (my_center - en_center)
        + 0.6 * (my_prox - en_prox)
        + defended_home
    )


def _prune_unit_candidates(
    env: MiniDiplomacyEnv,
    unit: Unit,
    top_k: int = 5,
) -> list[Order]:
    """Select top-K tactically meaningful candidate orders for a single unit."""
    team = unit.team
    enemy = OPPONENT_TEAM[team]
    occ = {u.pos: u for u in env.units.values()}
    unowned = _unowned_scs(env, team)
    cur_dist = _nearest_sc_dist(unit.pos, unowned)
    team_units = [u for u in env.units.values() if u.team == team and u.unit_id != unit.unit_id]

    scored: list[tuple[float, Order]] = []

    # HOLD
    h_score = 2.0 if (unit.pos in SUPPLY_CENTERS and env.sc_owners[unit.pos] == team) else 0.5
    scored.append((h_score, Order.hold(unit.unit_id)))

    # MOVE options
    for adj in ADJACENCY[unit.pos]:
        s = _node_priority(env, adj, team) + 2.0 * (cur_dist - _nearest_sc_dist(adj, unowned))
        occ_u = occ.get(adj)
        if occ_u is not None and occ_u.team == enemy:
            s += 3.5  # Attack or support-cut
        elif occ_u is not None and occ_u.team == team:
            s -= 1.5  # Possible follow move, lower priority
        scored.append((s, Order.move(unit.unit_id, adj)))

    # SUPPORT options (supporting allies into SCs, onto enemies, or holding SCs)
    for ally in team_units:
        for adj in ADJACENCY[unit.pos]:
            if adj == ally.pos:
                if adj in SUPPLY_CENTERS or any(
                    occ.get(n) is not None and occ[n].team == enemy for n in ADJACENCY[adj]
                ):
                    scored.append((6.0, Order.support(unit.unit_id, ally.unit_id, adj)))
            elif adj in ADJACENCY_SET[ally.pos]:
                sup_val = _node_priority(env, adj, team)
                occ_u = occ.get(adj)
                if occ_u is not None and occ_u.team == enemy:
                    sup_val += 3.0
                if sup_val >= 3.0:
                    scored.append((sup_val, Order.support(unit.unit_id, ally.unit_id, adj)))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [o for _, o in scored[:top_k]]


def _simulate_step_score(
    env: MiniDiplomacyEnv,
    team: Team,
    team_orders: dict[str, Order],
    enemy_orders: dict[str, Order],
) -> float:
    """Fast 1-ply adjudication + board score without full env overhead."""
    all_orders = {**team_orders, **enemy_orders}
    adj_res = adjudicate(env.units, all_orders)
    sc_owners = dict(env.sc_owners)
    for u in adj_res.new_units.values():
        if u.pos in SUPPLY_CENTERS:
            sc_owners[u.pos] = u.team
    return evaluate_board(adj_res.new_units, sc_owners, team, win_scs=env.config.win_scs)


class JointOnePlySearchBot(BaseBot):
    """T3: Evaluates candidate joint team plans via 1-ply lookahead.

    Tests pruned joint team move combinations against assumed enemy responses
    (T1 greedy + T2 heuristic support) and picks the joint plan maximizing
    worst-case/blended heuristic board score.
    """

    name = "T3_JointSearch"

    def __init__(self, top_k_per_unit: int = 4, max_joint_plans: int = 128) -> None:
        self.top_k_per_unit = top_k_per_unit
        self.max_joint_plans = max_joint_plans
        self._greedy = IndependentGreedyBot()

    def select_orders(
        self,
        env: MiniDiplomacyEnv,
        player_id: int,
        rng: random.Random,
    ) -> dict[str, Order]:
        team = PLAYER_TEAM[player_id]
        enemy_team = OPPONENT_TEAM[team]
        team_units = sorted(
            (u for u in env.units.values() if u.team == team),
            key=lambda u: u.unit_id,
        )
        if not team_units:
            return {}

        # Shared deterministic seed across teammates so both pick the exact same joint plan
        board_sig = (
            env.turn,
            tuple(sorted((uid, u.pos) for uid, u in env.units.items())),
            tuple(sorted(env.sc_owners.items())),
            team,
        )
        shared_rng = random.Random(hash(board_sig) ^ env.seed)

        # Build assumed enemy response models:
        # (1) Enemy T2 Heuristic Support, (2) Enemy T1 Independent Greedy
        enemy_t2 = _plan_t2_team_orders(env, enemy_team, random.Random(shared_rng.randint(0, 10**9)))
        enemy_t1: dict[str, Order] = {}
        for epid in TEAM_PLAYERS[enemy_team]:
            enemy_t1.update(
                self._greedy.select_orders(env, epid, random.Random(shared_rng.randint(0, 10**9)))
            )
        enemy_responses = [enemy_t2, enemy_t1]

        # Generate pruned per-unit candidate orders
        per_unit_opts: list[list[Order]] = [
            _prune_unit_candidates(env, u, top_k=self.top_k_per_unit) for u in team_units
        ]

        # Always include the T2 heuristic plan as a strong baseline candidate
        t2_plan = _plan_t2_team_orders(env, team, random.Random(shared_rng.randint(0, 10**9)))
        candidate_plans: list[dict[str, Order]] = []
        if len(t2_plan) == len(team_units):
            candidate_plans.append(t2_plan)

        # Enumerate Cartesian combinations (filtering invalid/mismatched supports!)
        all_combos = list(itertools.product(*per_unit_opts))
        if len(all_combos) > self.max_joint_plans:
            # Keep first half (highest-scored heuristic combos) + random sample
            keep_top = self.max_joint_plans // 2
            rest = all_combos[keep_top:]
            shared_rng.shuffle(rest)
            all_combos = all_combos[:keep_top] + rest[: self.max_joint_plans - keep_top]

        for combo in all_combos:
            plan = {u.unit_id: ord_ for u, ord_ in zip(team_units, combo, strict=True)}
            # Skip plans containing dead/unmatched supports (strictly dominated by HOLD)
            wasted_support = False
            for ord_ in plan.values():
                if ord_.order_type is OrderType.SUPPORT:
                    tgt_ord = plan.get(ord_.target_unit_id or "")
                    tgt_unit = env.units.get(ord_.target_unit_id or "")
                    if tgt_ord is None or tgt_unit is None:
                        wasted_support = True
                        break
                    if ord_.dst == tgt_unit.pos:
                        if tgt_ord.order_type is OrderType.MOVE:
                            wasted_support = True
                            break
                    else:
                        if tgt_ord.order_type is not OrderType.MOVE or tgt_ord.dst != ord_.dst:
                            wasted_support = True
                            break
            if not wasted_support:
                candidate_plans.append(plan)

        if not candidate_plans:
            candidate_plans.append({u.unit_id: Order.hold(u.unit_id) for u in team_units})

        # Evaluate each candidate joint plan against assumed enemy responses
        best_val = -1e18
        best_plan = candidate_plans[0]

        for plan in candidate_plans:
            scores = [
                _simulate_step_score(env, team, plan, en_resp) for en_resp in enemy_responses
            ]
            # Risk-averse blend: 0.65 * worst-case + 0.35 * average
            val = 0.65 * min(scores) + 0.35 * (sum(scores) / len(scores))
            # Tiny symmetric noise for unbiased tie-breaking
            val += shared_rng.uniform(0.0, 1e-4)
            if val > best_val:
                best_val = val
                best_plan = plan

        # Return only this player's orders (partner executes same shared plan implicitly!)
        partner_id = PLAYER_PARTNER[player_id]
        _ = partner_id
        return {
            u.unit_id: best_plan[u.unit_id]
            for u in env.player_units(player_id)
            if u.unit_id in best_plan
        }


BOT_REGISTRY: dict[str, type[BaseBot]] = {
    "T0": RandomLegalBot,
    "T1": IndependentGreedyBot,
    "T2": HeuristicSupportBot,
    "T3": JointOnePlySearchBot,
}


def make_bot(tier: str) -> BaseBot:
    """Instantiate a benchmark bot by tier key ('T0', 'T1', 'T2', 'T3')."""
    key = tier.upper()
    if key not in BOT_REGISTRY:
        raise ValueError(f"Unknown bot tier {tier!r}; expected one of {sorted(BOT_REGISTRY)}")
    return BOT_REGISTRY[key]()
