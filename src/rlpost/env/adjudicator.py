"""Strict DATC-subset simultaneous adjudicator (Kruijswijk recursive resolver).

Implements exact land-only DATC rules:
- Base strength = 1 + number of uncut matching supports.
- Support cutting: Any enemy MOVE targeting the supporter's node cuts support,
  EXCEPT a move originating from the supported destination `dst` — unless that
  move from `dst` actually dislodges the supporter.
- Friendly moves never cut friendly supports.
- No head-to-head swapping unless one mover has strictly higher strength
  (and is an enemy).
- No self-dislodgement or teammate dislodgement.
- Ties always bounce; bounced movers defend their origin with strength 1
  (hold supports do NOT apply to moving units).
- Pure circular move cycles (length >= 3) rotate simultaneously when unblocked.
- Dislodged units are immediately destroyed (no retreat/build phase).
"""

from __future__ import annotations

from rlpost.env.graph import is_adjacent
from rlpost.env.types import AdjudicationResult, Order, OrderType, Unit


def validate_order(order: Order, units: dict[str, Unit]) -> bool:
    """Validate whether an order is legal given the current board state."""
    unit = units.get(order.unit_id)
    if unit is None:
        return False
    if order.order_type is OrderType.HOLD:
        return True
    if order.order_type is OrderType.MOVE:
        return order.dst is not None and is_adjacent(unit.pos, order.dst)
    if order.order_type is OrderType.SUPPORT:
        if order.dst is None or order.target_unit_id is None:
            return False
        if order.target_unit_id == order.unit_id:
            return False
        target = units.get(order.target_unit_id)
        if target is None:
            return False
        if target.team != unit.team:
            return False
        if not is_adjacent(unit.pos, order.dst):
            return False
        return order.dst == target.pos or is_adjacent(target.pos, order.dst)
    return False


def adjudicate(
    units: dict[str, Unit],
    raw_orders: dict[str, Order],
) -> AdjudicationResult:
    """Adjudicate simultaneous orders for all alive units using DATC rules."""
    orders: dict[str, Order] = {}
    for uid in units:
        order = raw_orders.get(uid)
        if order is None or not validate_order(order, units):
            orders[uid] = Order.hold(uid)
        else:
            orders[uid] = order

    pos_to_unit: dict[str, str] = {u.pos: uid for uid, u in units.items()}
    moves_to: dict[str, list[str]] = {}
    for uid, order in orders.items():
        if order.order_type is OrderType.MOVE and order.dst is not None:
            moves_to.setdefault(order.dst, []).append(uid)

    hold_supports: dict[str, list[str]] = {}
    move_supports: dict[str, list[str]] = {}
    support_matches: dict[str, bool] = {}

    for sup_id, order in orders.items():
        if order.order_type is not OrderType.SUPPORT:
            continue
        target_id = order.target_unit_id
        dst = order.dst
        assert target_id is not None and dst is not None
        target_unit = units[target_id]
        target_order = orders[target_id]

        if dst == target_unit.pos:
            if target_order.order_type is not OrderType.MOVE:
                hold_supports.setdefault(target_id, []).append(sup_id)
                support_matches[sup_id] = True
            else:
                support_matches[sup_id] = False
        else:
            if target_order.order_type is OrderType.MOVE and target_order.dst == dst:
                move_supports.setdefault(target_id, []).append(sup_id)
                support_matches[sup_id] = True
            else:
                support_matches[sup_id] = False

    def is_head_to_head(uid: str) -> str | None:
        order = orders[uid]
        if order.order_type is not OrderType.MOVE or order.dst is None:
            return None
        occupant_id = pos_to_unit.get(order.dst)
        if occupant_id is None or occupant_id == uid:
            return None
        occ_order = orders[occupant_id]
        if occ_order.order_type is OrderType.MOVE and occ_order.dst == units[uid].pos:
            return occupant_id
        return None

    memo: dict[str, bool] = {}
    in_stack: set[str] = set()
    cycle_detected: set[str] = set()

    def _eval(uid: str, active_guesses: dict[str, bool]) -> bool:
        if uid in memo:
            return memo[uid]
        if uid in active_guesses:
            return active_guesses[uid]

        if uid in in_stack:
            cycle_detected.add(uid)
            return active_guesses.get(uid, False)

        in_stack.add(uid)
        try:
            res = _compute(uid, active_guesses)
        finally:
            in_stack.remove(uid)

        if uid in cycle_detected:
            cycle_detected.remove(uid)
            # Kruijswijk cycle resolution: test both False and True as fixed points.
            g_false = dict(active_guesses)
            g_false[uid] = False
            res_false = _compute_isolated(uid, g_false)

            g_true = dict(active_guesses)
            g_true[uid] = True
            res_true = _compute_isolated(uid, g_true)

            consistent_false = res_false is False
            consistent_true = res_true is True

            if consistent_true and consistent_false:
                # Pure rotation cycle (e.g., A->B->C->A): succeeds in DATC.
                res = True
            elif consistent_true:
                res = True
            elif consistent_false:
                res = False
            else:
                res = False

            if not active_guesses and not cycle_detected:
                memo[uid] = res
            return res

        if not active_guesses and not cycle_detected:
            memo[uid] = res
        return res

    def _compute_isolated(uid: str, active_guesses: dict[str, bool]) -> bool:
        in_stack.add(uid)
        try:
            return _compute(uid, active_guesses)
        finally:
            in_stack.remove(uid)

    def _compute(uid: str, g: dict[str, bool]) -> bool:
        order = orders[uid]
        unit = units[uid]

        if order.order_type is OrderType.HOLD:
            return True

        if order.order_type is OrderType.SUPPORT:
            if not support_matches.get(uid, False):
                return False
            assert order.dst is not None
            for attacker_id in moves_to.get(unit.pos, []):
                attacker = units[attacker_id]
                if attacker.team == unit.team:
                    # Friendly attacks never cut support.
                    continue
                if attacker.pos != order.dst:
                    # Any enemy attack not originating from dst immediately cuts support.
                    return False
                # Exception: attack from dst only cuts support if it dislodges this unit.
                if _eval(attacker_id, g):
                    return False
            return True

        # OrderType.MOVE
        assert order.dst is not None
        dst = order.dst
        h2h_other = is_head_to_head(uid)

        occ_id = pos_to_unit.get(dst)
        if occ_id is not None:
            occ_unit = units[occ_id]
            occ_order = orders[occ_id]
            occ_vacates = (
                (h2h_other != occ_id)
                and occ_order.order_type is OrderType.MOVE
                and _eval(occ_id, g)
            )
            if not occ_vacates and occ_unit.team == unit.team:
                # Cannot dislodge own or teammate unit.
                atk = 0
            else:
                atk = 1 + sum(1 for sid in move_supports.get(uid, []) if _eval(sid, g))
        else:
            atk = 1 + sum(1 for sid in move_supports.get(uid, []) if _eval(sid, g))

        if h2h_other is not None:
            if units[h2h_other].team == unit.team:
                return False
            defend = 1 + sum(1 for sid in move_supports.get(h2h_other, []) if _eval(sid, g))
            if atk <= defend:
                return False
        else:
            if occ_id is None:
                h_str = 0
            else:
                occ_order = orders[occ_id]
                if occ_order.order_type is OrderType.MOVE:
                    h_str = 0 if _eval(occ_id, g) else 1
                else:
                    h_str = 1 + sum(
                        1 for sid in hold_supports.get(occ_id, []) if _eval(sid, g)
                    )
            if atk <= h_str:
                return False

        for other_id in moves_to.get(dst, []):
            if other_id == uid:
                continue
            other_h2h = is_head_to_head(other_id)
            if other_h2h is not None and _eval(other_h2h, g):
                prev = 0
            else:
                prev = 1 + sum(1 for sid in move_supports.get(other_id, []) if _eval(sid, g))
            if atk <= prev:
                return False

        return True

    for uid in units:
        if uid not in memo:
            _eval(uid, {})

    move_succeeded: dict[str, bool] = {}
    support_given: dict[str, bool] = {}
    for uid, order in orders.items():
        if order.order_type is OrderType.MOVE:
            move_succeeded[uid] = memo[uid]
        elif order.order_type is OrderType.SUPPORT:
            support_given[uid] = memo[uid]

    dislodged: set[str] = set()
    entered_by: dict[str, str] = {}
    for uid, succeeded in move_succeeded.items():
        if succeeded:
            dst = orders[uid].dst
            assert dst is not None
            entered_by[dst] = uid

    for uid, unit in units.items():
        stayed = not move_succeeded.get(uid, False)
        if stayed and unit.pos in entered_by and entered_by[unit.pos] != uid:
            dislodged.add(uid)

    cross_player_supported_moves: set[str] = set()
    contested_or_dislodging_moves: set[str] = set()

    for uid, succeeded in move_succeeded.items():
        if not succeeded:
            continue
        order = orders[uid]
        assert order.dst is not None
        dst = order.dst
        unit = units[uid]

        has_teammate_support = any(
            support_given.get(sid, False)
            and units[sid].team == unit.team
            and units[sid].owner != unit.owner
            for sid in move_supports.get(uid, [])
        )
        if has_teammate_support:
            cross_player_supported_moves.add(uid)

        occ_id = pos_to_unit.get(dst)
        dislodged_enemy = occ_id is not None and occ_id in dislodged
        beat_enemy_mover = any(
            other_id != uid and units[other_id].team != unit.team
            for other_id in moves_to.get(dst, [])
        )
        if dislodged_enemy or beat_enemy_mover:
            contested_or_dislodging_moves.add(uid)

    new_units: dict[str, Unit] = {}
    for uid, unit in units.items():
        if uid in dislodged:
            continue
        if move_succeeded.get(uid, False):
            dst = orders[uid].dst
            assert dst is not None
            new_units[uid] = unit.moved_to(dst)
        else:
            new_units[uid] = unit

    return AdjudicationResult(
        new_units=new_units,
        move_succeeded=move_succeeded,
        support_given=support_given,
        dislodged=dislodged,
        cross_player_supported_moves=cross_player_supported_moves,
        contested_or_dislodging_moves=contested_or_dislodging_moves,
    )
