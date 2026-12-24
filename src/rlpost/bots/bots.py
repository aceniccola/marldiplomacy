"""Fixed benchmark bots (T0-T3) for 2v2 Zero-Press Mini-Diplomacy.

Tiers:
- T0 (RandomLegalBot): Uniformly samples valid HOLD/MOVE/SUPPORT.
- T1 (IndependentGreedyBot): Moves toward nearest unowned SC; attacks adjacent
  enemies; never issues SUPPORT.
- T2 (HeuristicSupportBot): Coordinates SUPPORT onto contested/defended SCs and
  attempts to cut enemy supports on contested SCs.
- T3 (JointOnePlySearchBot): Evaluates candidate joint team plans via 1-ply
  lookahead against an ensemble of assumed enemy responses (greedy, support-push,
  and support-cut) using a heuristic board score.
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
            f"Executing {self.name} plan: {summary}."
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

        ordered_units = list(env.player_units(player_id))
        rng.shuffle(ordered_units)

        for u in ordered_units:
            candidates: list[tuple[float, Order]] = []
            cur_dist = _nearest_sc_dist(u.pos, unowned)

            # Evaluate HOLD
            hold_score = 0.0
            if u.pos in SUPPLY_CENTERS and env.sc_owners[u.pos] == team:
                threatened = any(adj in enemy_positions for adj in ADJACENCY[u.pos])
                hold_score += 4.0 if threatened else 1.0
            hold_score += rng.uniform(0.0, 1.5)
            candidates.append((hold_score, Order.hold(u.unit_id)))

            # Evaluate MOVE to each adjacent node (never SUPPORT)
            for adj in ADJACENCY[u.pos]:
                if adj in claimed_dsts:
                    continue
                score = 0.0
                occ_u = occ.get(adj)
                if occ_u is not None and occ_u.team == team:
                    score -= 6.0
                if adj in SUPPLY_CENTERS:
                    owner = env.sc_owners[adj]
                    if owner == enemy_team:
                        score += 11.0
                    elif owner is None:
                        score += 8.5
                    else:
                        if any(n in enemy_positions for n in ADJACENCY[adj]):
                            score += 4.0
                        else:
                            score += 0.5
                if occ_u is not None and occ_u.team == enemy_team:
                    score += 5.0
                new_dist = _nearest_sc_dist(adj, unowned)
                score += 2.5 * (cur_dist - new_dist)
                if adj in MIDFIELD_SCS:
                    score += 0.8
                score += rng.uniform(0.0, 2.0)
                candidates.append((score, Order.move(u.unit_id, adj)))

            best_order = max(candidates, key=lambda x: x[0])[1]
            orders[u.unit_id] = best_order
            if best_order.order_type is OrderType.MOVE and best_order.dst is not None:
                claimed_dsts.add(best_order.dst)

        return orders


def _enemy_threat_count(env: MiniDiplomacyEnv, node: str, enemy_team: Team) -> int:
    return sum(
        1
        for u in env.units.values()
        if u.team == enemy_team and (u.pos == node or node in ADJACENCY_SET[u.pos])
    )


def _plan_heuristic_support_orders(
    env: MiniDiplomacyEnv,
    team: Team,
    rng: random.Random,
    cut_prob: float = 0.45,
    player_filter: int | None = None,
) -> dict[str, Order]:
    """Heuristic Support logic: combines SC support pushes, SC defense, and support cutting."""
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

    # 1. Tactical support cutting: a flank unit adjacent to an enemy flank unit that can
    #    support a contested SC will attempt to cut that enemy support with `cut_prob`.
    if cut_prob > 0.0:
        for u in team_units:
            if u.unit_id in used_units or u.pos in SUPPLY_CENTERS:
                continue
            cut_targets = [
                e
                for e in enemy_units
                if e.pos in ADJACENCY_SET[u.pos]
                and e.pos not in SUPPLY_CENTERS
                and any(
                    sc in ADJACENCY_SET[e.pos] and sc in unowned
                    for sc in SUPPLY_CENTERS
                )
            ]
            if cut_targets and rng.random() < cut_prob:
                target = rng.choice(cut_targets)
                assigned[u.unit_id] = Order.move(u.unit_id, target.pos)
                used_units.add(u.unit_id)
                claimed_dsts.add(target.pos)

    # 2. Coordinated 2v1 pushes onto contested/defended unowned or enemy SCs
    target_scs = sorted(
        unowned,
        key=lambda sc: (
            -(10 if env.sc_owners[sc] == enemy_team else 8),
            -_enemy_threat_count(env, sc, enemy_team),
            rng.random(),
        ),
    )

    for sc in target_scs:
        adj_allies = [
            u for u in team_units if u.unit_id not in used_units and sc in ADJACENCY_SET[u.pos]
        ]
        threat = _enemy_threat_count(env, sc, enemy_team)
        if len(adj_allies) >= 2 and threat >= 1:
            # Home/SC unit pushes while flank supports (classic Home-Push convention)
            adj_allies.sort(
                key=lambda u: (
                    0 if u.pos in SUPPLY_CENTERS else 1,
                    0 if u.unit_id.endswith("_0") else 1,
                )
            )
            attacker = adj_allies[0]
            supporter = adj_allies[1]
            assigned[attacker.unit_id] = Order.move(attacker.unit_id, sc)
            assigned[supporter.unit_id] = Order.support(supporter.unit_id, attacker.unit_id, sc)
            used_units.add(attacker.unit_id)
            used_units.add(supporter.unit_id)
            claimed_dsts.add(sc)

    # 3. Defend owned SCs threatened by >= 2 enemies with HOLD + SUPPORT
    owned_scs = [sc for sc in SUPPLY_CENTERS if env.sc_owners[sc] == team]
    for sc in owned_scs:
        occupant = occ.get(sc)
        if occupant is None or occupant.team != team or occupant.unit_id in used_units:
            continue
        if _enemy_threat_count(env, sc, enemy_team) >= 2:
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

    # 4. Remaining units: reinforce an assigned push if adjacent, else advance toward SCs
    for u in team_units:
        if u.unit_id in used_units:
            continue
        support_opt: Order | None = None
        for ally_id, ally_ord in assigned.items():
            if (
                ally_ord.order_type is OrderType.MOVE
                and ally_ord.dst in SUPPLY_CENTERS
                and ally_ord.dst in ADJACENCY_SET[u.pos]
                and _enemy_threat_count(env, ally_ord.dst, enemy_team) >= 1
            ):
                support_opt = Order.support(u.unit_id, ally_id, ally_ord.dst)
                break
        if support_opt is not None:
            assigned[u.unit_id] = support_opt
            used_units.add(u.unit_id)
            continue

        cur_dist = _nearest_sc_dist(u.pos, unowned)
        best_ord = Order.hold(u.unit_id)
        best_score = 0.0
        if u.pos in SUPPLY_CENTERS and env.sc_owners[u.pos] == team:
            best_score = 5.5 if _enemy_threat_count(env, u.pos, enemy_team) >= 1 else 2.0
        best_score += rng.uniform(0.0, 0.3)

        for adj in ADJACENCY[u.pos]:
            if adj in claimed_dsts:
                continue
            occ_u = occ.get(adj)
            if occ_u is not None and occ_u.team == team:
                occ_ord = assigned.get(occ_u.unit_id)
                if occ_ord is None or occ_ord.order_type is not OrderType.MOVE:
                    continue
            sc_val = _node_priority(env, adj, team)
            new_dist = _nearest_sc_dist(adj, unowned)
            score = sc_val + 2.5 * (cur_dist - new_dist)
            if occ_u is not None and occ_u.team == enemy_team:
                score += 2.5
            score += rng.uniform(0.0, 0.3)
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
    """T2: Coordinates SUPPORT on defended/contested SCs and cuts enemy supports."""

    name = "T2_Support"

    def select_orders(
        self,
        env: MiniDiplomacyEnv,
        player_id: int,
        rng: random.Random,
    ) -> dict[str, Order]:
        team = PLAYER_TEAM[player_id]
        # Each player uses its own RNG for decentralized support-cut vs support-push
        # decisions, while sharing board-convention tie-breaking for cross-player SCs.
        return _plan_heuristic_support_orders(
            env,
            team,
            rng,
            cut_prob=0.45,
            player_filter=player_id,
        )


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

    my_center = sum(1 for u in my_units if u.pos in MIDFIELD_SCS)
    en_center = sum(1 for u in en_units if u.pos in MIDFIELD_SCS)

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

    en_positions = {u.pos for u in en_units}
    my_positions = {u.pos for u in my_units}
    defended_home = 0.0
    for sc in SUPPLY_CENTERS:
        if sc_owners[sc] == team:
            threatened = any(adj in en_positions for adj in ADJACENCY[sc])
            if threatened and sc in my_positions:
                defended_home += 1.0
            elif threatened and sc not in my_positions:
                defended_home -= 1.5

    return (
        12.0 * sc_diff
        + 5.5 * unit_diff
        + 2.0 * (my_center - en_center)
        + 0.7 * (my_prox - en_prox)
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
            s += 3.5
        elif occ_u is not None and occ_u.team == team:
            s -= 1.5
        scored.append((s, Order.move(unit.unit_id, adj)))

    # SUPPORT options (including un-cuttable home-unit support for flank moves into M1/M2!)
    for ally in team_units:
        for adj in ADJACENCY[unit.pos]:
            if adj == ally.pos:
                if adj in SUPPLY_CENTERS or any(
                    occ.get(n) is not None and occ[n].team == enemy for n in ADJACENCY[adj]
                ):
                    scored.append((6.5, Order.support(unit.unit_id, ally.unit_id, adj)))
            elif adj in ADJACENCY_SET[ally.pos]:
                sup_val = _node_priority(env, adj, team)
                occ_u = occ.get(adj)
                if occ_u is not None and occ_u.team == enemy:
                    sup_val += 3.5
                # Bonus for supporting from a safe home SC (cannot be cut by enemy flank!)
                if unit.pos in SUPPLY_CENTERS and not any(
                    occ.get(n) is not None and occ[n].team == enemy for n in ADJACENCY[unit.pos]
                ):
                    sup_val += 2.0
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
    """Fast 1-ply adjudication + board score."""
    all_orders = {**team_orders, **enemy_orders}
    adj_res = adjudicate(env.units, all_orders)
    sc_owners = dict(env.sc_owners)
    for u in adj_res.new_units.values():
        if u.pos in SUPPLY_CENTERS:
            sc_owners[u.pos] = u.team
    return evaluate_board(adj_res.new_units, sc_owners, team, win_scs=env.config.win_scs)


class JointOnePlySearchBot(BaseBot):
    """T3: Evaluates candidate joint team moves via 1-ply lookahead.

    Tests pruned joint team plans against an ensemble of assumed enemy responses
    (pure support-push, support-cut + push, and greedy) and picks the joint plan
    maximizing expected + worst-case heuristic board value.
    """

    name = "T3_JointSearch"

    def __init__(self, top_k_per_unit: int = 5, max_joint_plans: int = 160) -> None:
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

        # Canonical-symmetric team seed derived from board state so both teammates
        # converge on the same coordinated joint plan without chat.
        board_sig = (
            env.turn,
            tuple(sorted((uid, u.pos) for uid, u in env.units.items())),
            tuple(sorted(env.sc_owners.items())),
            team,
        )
        shared_rng = random.Random(hash(board_sig) ^ env.seed)

        # Assumed enemy response ensemble:
        # 1) Enemy pure support-push (cut_prob=0.0)
        # 2) Enemy aggressive support-cut + push (cut_prob=1.0)
        # 3) Enemy mixed support-cut (cut_prob=0.5)
        # 4) Enemy independent greedy (T1)
        enemy_push = _plan_heuristic_support_orders(
            env, enemy_team, random.Random(shared_rng.randint(0, 10**9)), cut_prob=0.0
        )
        enemy_cut = _plan_heuristic_support_orders(
            env, enemy_team, random.Random(shared_rng.randint(0, 10**9)), cut_prob=1.0
        )
        enemy_mix = _plan_heuristic_support_orders(
            env, enemy_team, random.Random(shared_rng.randint(0, 10**9)), cut_prob=0.5
        )
        enemy_t1: dict[str, Order] = {}
        for epid in TEAM_PLAYERS[enemy_team]:
            enemy_t1.update(
                self._greedy.select_orders(env, epid, random.Random(shared_rng.randint(0, 10**9)))
            )
        enemy_responses = [enemy_push, enemy_cut, enemy_mix, enemy_t1]

        per_unit_opts: list[list[Order]] = [
            _prune_unit_candidates(env, u, top_k=self.top_k_per_unit) for u in team_units
        ]

        candidate_plans: list[dict[str, Order]] = []
        t2_push = _plan_heuristic_support_orders(
            env, team, random.Random(shared_rng.randint(0, 10**9)), cut_prob=0.0
        )
        if len(t2_push) == len(team_units):
            candidate_plans.append(t2_push)

        all_combos = list(itertools.product(*per_unit_opts))
        if len(all_combos) > self.max_joint_plans:
            keep_top = self.max_joint_plans // 2
            rest = all_combos[keep_top:]
            shared_rng.shuffle(rest)
            all_combos = all_combos[:keep_top] + rest[: self.max_joint_plans - keep_top]

        for combo in all_combos:
            plan = {u.unit_id: ord_ for u, ord_ in zip(team_units, combo, strict=True)}
            # Filter plans with dead/unmatched supports
            wasted = False
            for ord_ in plan.values():
                if ord_.order_type is OrderType.SUPPORT:
                    tgt_ord = plan.get(ord_.target_unit_id or "")
                    tgt_unit = env.units.get(ord_.target_unit_id or "")
                    if tgt_ord is None or tgt_unit is None:
                        wasted = True
                        break
                    if ord_.dst == tgt_unit.pos:
                        if tgt_ord.order_type is OrderType.MOVE:
                            wasted = True
                            break
                    elif tgt_ord.order_type is not OrderType.MOVE or tgt_ord.dst != ord_.dst:
                        wasted = True
                        break
            if not wasted:
                candidate_plans.append(plan)

        if not candidate_plans:
            candidate_plans.append({u.unit_id: Order.hold(u.unit_id) for u in team_units})

        best_val = -1e18
        best_plan = candidate_plans[0]

        for plan in candidate_plans:
            scores = [
                _simulate_step_score(env, team, plan, en_resp) for en_resp in enemy_responses
            ]
            # Balanced minimax + expected value across enemy response distribution
            val = 0.45 * min(scores) + 0.55 * (sum(scores) / len(scores))
            val += shared_rng.uniform(0.0, 1e-3)
            if val > best_val:
                best_val = val
                best_plan = plan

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
