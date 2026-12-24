"""Exhaustive DATC adjudicator unit tests for 2v2 Zero-Press Mini-Diplomacy."""

from __future__ import annotations

from rlpost.env import Order, Unit, adjudicate


def _u(uid: str, owner: int, pos: str) -> Unit:
    team = "SOUTH" if owner in (0, 1) else "NORTH"
    return Unit(unit_id=uid, owner=owner, team=team, pos=pos)


def test_2v1_supported_push_dislodges_enemy() -> None:
    """South pushes M1 with strength 2 vs North holding M1 with strength 1."""
    units = {
        "p0_0": _u("p0_0", 0, "S1"),
        "p0_1": _u("p0_1", 0, "FS1"),
        "p2_0": _u("p2_0", 2, "M1"),
    }
    orders = {
        "p0_0": Order.move("p0_0", "M1"),
        "p0_1": Order.support("p0_1", "p0_0", "M1"),
        "p2_0": Order.hold("p2_0"),
    }
    res = adjudicate(units, orders)
    assert res.move_succeeded["p0_0"] is True
    assert res.support_given["p0_1"] is True
    assert res.dislodged == {"p2_0"}
    assert "p2_0" not in res.new_units
    assert res.new_units["p0_0"].pos == "M1"


def test_1v1_bounce_on_empty_and_occupied_nodes() -> None:
    """Equal strength 1v1 bounces both on an empty node and against a holding defender."""
    # Empty contested M1
    units_empty = {
        "p0_0": _u("p0_0", 0, "S1"),
        "p2_0": _u("p2_0", 2, "N1"),
    }
    res1 = adjudicate(
        units_empty,
        {"p0_0": Order.move("p0_0", "M1"), "p2_0": Order.move("p2_0", "M1")},
    )
    assert res1.move_succeeded["p0_0"] is False
    assert res1.move_succeeded["p2_0"] is False
    assert res1.new_units["p0_0"].pos == "S1"
    assert res1.new_units["p2_0"].pos == "N1"

    # Attacking holding defender 1v1
    units_occ = {
        "p0_0": _u("p0_0", 0, "S1"),
        "p2_0": _u("p2_0", 2, "M1"),
    }
    res2 = adjudicate(
        units_occ,
        {"p0_0": Order.move("p0_0", "M1"), "p2_0": Order.hold("p2_0")},
    )
    assert res2.move_succeeded["p0_0"] is False
    assert res2.dislodged == set()
    assert res2.new_units["p0_0"].pos == "S1"
    assert res2.new_units["p2_0"].pos == "M1"


def test_head_to_head_equal_strength_bounces_no_swap() -> None:
    """Head-to-head A->B and B->A with equal strength both bounce (no swapping)."""
    units = {
        "p0_0": _u("p0_0", 0, "M1"),
        "p2_0": _u("p2_0", 2, "M2"),
    }
    res = adjudicate(
        units,
        {"p0_0": Order.move("p0_0", "M2"), "p2_0": Order.move("p2_0", "M1")},
    )
    assert res.move_succeeded["p0_0"] is False
    assert res.move_succeeded["p2_0"] is False
    assert res.dislodged == set()
    assert res.new_units["p0_0"].pos == "M1"
    assert res.new_units["p2_0"].pos == "M2"


def test_head_to_head_strictly_stronger_wins_and_dislodges() -> None:
    """Head-to-head 2v1 enemy clash: stronger mover succeeds and dislodges weaker mover."""
    units = {
        "p0_0": _u("p0_0", 0, "M1"),
        "p1_0": _u("p1_0", 1, "S2"),
        "p2_0": _u("p2_0", 2, "M2"),
    }
    orders = {
        "p0_0": Order.move("p0_0", "M2"),
        "p1_0": Order.support("p1_0", "p0_0", "M2"),
        "p2_0": Order.move("p2_0", "M1"),
    }
    res = adjudicate(units, orders)
    assert res.move_succeeded["p0_0"] is True
    assert res.move_succeeded["p2_0"] is False
    assert res.dislodged == {"p2_0"}
    assert "p2_0" not in res.new_units
    assert res.new_units["p0_0"].pos == "M2"
    assert "p0_0" in res.cross_player_supported_moves


def test_no_self_or_teammate_dislodgement_even_with_support() -> None:
    """Cannot dislodge own unit or teammate unit even with strength 2+."""
    units = {
        "p0_0": _u("p0_0", 0, "S1"),
        "p0_1": _u("p0_1", 0, "FS1"),
        "p1_0": _u("p1_0", 1, "M1"),  # Teammate holding M1
    }
    orders = {
        "p0_0": Order.move("p0_0", "M1"),
        "p0_1": Order.support("p0_1", "p0_0", "M1"),
        "p1_0": Order.hold("p1_0"),
    }
    res = adjudicate(units, orders)
    assert res.move_succeeded["p0_0"] is False
    assert res.dislodged == set()
    assert res.new_units["p0_0"].pos == "S1"
    assert res.new_units["p1_0"].pos == "M1"


def test_teammate_head_to_head_swap_rejected() -> None:
    """Two friendly units cannot swap places even with support."""
    units = {
        "p0_0": _u("p0_0", 0, "M1"),
        "p1_0": _u("p1_0", 1, "M2"),
        "p0_1": _u("p0_1", 0, "FS2"),
    }
    orders = {
        "p0_0": Order.move("p0_0", "M2"),
        "p1_0": Order.move("p1_0", "M1"),
        "p0_1": Order.support("p0_1", "p0_0", "M2"),
    }
    res = adjudicate(units, orders)
    assert res.move_succeeded["p0_0"] is False
    assert res.move_succeeded["p1_0"] is False
    assert res.dislodged == set()


def test_following_vacating_teammate_succeeds() -> None:
    """A friendly unit CAN move into a teammate's node if the teammate successfully vacates."""
    units = {
        "p0_0": _u("p0_0", 0, "S1"),
        "p1_0": _u("p1_0", 1, "M1"),
    }
    orders = {
        "p0_0": Order.move("p0_0", "M1"),
        "p1_0": Order.move("p1_0", "M2"),
    }
    res = adjudicate(units, orders)
    assert res.move_succeeded["p1_0"] is True
    assert res.move_succeeded["p0_0"] is True
    assert res.new_units["p0_0"].pos == "M1"
    assert res.new_units["p1_0"].pos == "M2"


def test_support_cut_by_enemy_attack_from_non_dst() -> None:
    """Enemy attack from non-dst cuts support even when the cutter bounces 1v1."""
    units = {
        "p0_0": _u("p0_0", 0, "S1"),
        "p0_1": _u("p0_1", 0, "FS1"),
        "p2_0": _u("p2_0", 2, "M1"),
        "p2_1": _u("p2_1", 2, "FN1"),
    }
    orders = {
        "p0_0": Order.move("p0_0", "M1"),
        "p0_1": Order.support("p0_1", "p0_0", "M1"),
        "p2_0": Order.hold("p2_0"),
        "p2_1": Order.move("p2_1", "FS1"),  # Cuts p0_1 from FN1 != M1!
    }
    res = adjudicate(units, orders)
    assert res.support_given["p0_1"] is False
    assert res.move_succeeded["p2_1"] is False  # Cutter bounces 1v1
    assert res.move_succeeded["p0_0"] is False  # Uncut strength drops to 1 -> bounces!
    assert res.dislodged == set()


def test_support_NOT_cut_by_non_dislodging_attack_from_dst() -> None:
    """DATC exception: unit at dst attacking supporter does NOT cut support unless it dislodges."""
    units = {
        "p0_0": _u("p0_0", 0, "S1"),
        "p0_1": _u("p0_1", 0, "FS1"),
        "p2_0": _u("p2_0", 2, "M1"),
    }
    orders = {
        "p0_0": Order.move("p0_0", "M1"),
        "p0_1": Order.support("p0_1", "p0_0", "M1"),
        "p2_0": Order.move("p2_0", "FS1"),  # Attack originates from dst=M1, strength 1!
    }
    res = adjudicate(units, orders)
    assert res.move_succeeded["p2_0"] is False
    assert res.support_given["p0_1"] is True  # NOT cut!
    assert res.move_succeeded["p0_0"] is True  # Breaks through 2v1!
    assert res.dislodged == {"p2_0"}


def test_support_IS_cut_when_attack_from_dst_dislodges_supporter() -> None:
    """DATC 6.D.15: If enemy at dst has support and dislodges the supporter, support IS cut."""
    units = {
        "p0_0": _u("p0_0", 0, "S1"),
        "p0_1": _u("p0_1", 0, "FS1"),
        "p2_0": _u("p2_0", 2, "M1"),
        "p2_1": _u("p2_1", 2, "FN1"),
    }
    orders = {
        "p0_0": Order.move("p0_0", "M1"),
        "p0_1": Order.support("p0_1", "p0_0", "M1"),
        "p2_0": Order.move("p2_0", "FS1"),  # Supported attack from dst=M1 -> dislodges p0_1!
        "p2_1": Order.support("p2_1", "p2_0", "FS1"),
    }
    res = adjudicate(units, orders)
    assert res.move_succeeded["p2_0"] is True
    assert res.dislodged == {"p0_1"}
    assert res.support_given["p0_1"] is False
    # p0_0 moves into now-vacated M1 with strength 1 (since p2_0 left M1!)
    assert res.move_succeeded["p0_0"] is True
    assert res.new_units["p0_0"].pos == "M1"
    assert res.new_units["p2_0"].pos == "FS1"


def test_friendly_attack_never_cuts_friendly_support() -> None:
    """A teammate bumping a supporter never cuts its support."""
    units = {
        "p0_0": _u("p0_0", 0, "S1"),
        "p0_1": _u("p0_1", 0, "FS1"),
        "p1_0": _u("p1_0", 1, "M1"),
        "p2_0": _u("p2_0", 2, "M2"),
    }
    # Let p1_0 support p0_0 -> M2? No, M2 adj to M1, S2, FS2, FN2, N2.
    # Setup: p1_0 at S2 attacks M2, p0_1 at FS2 supports p1_0 -> M2, p0_0 at M2?
    units = {
        "p1_0": _u("p1_0", 1, "S2"),
        "p1_1": _u("p1_1", 1, "FS2"),
        "p0_0": _u("p0_0", 0, "S1"),
        "p2_0": _u("p2_0", 2, "M2"),
    }
    # p0_0 at S1 moves to S2 (teammate); p1_0 supports p1_1 -> M2
    orders = {
        "p0_0": Order.move("p0_0", "S2"),
        "p1_0": Order.support("p1_0", "p1_1", "M2"),
        "p1_1": Order.move("p1_1", "M2"),
        "p2_0": Order.hold("p2_0"),
    }
    res = adjudicate(units, orders)
    assert res.move_succeeded["p0_0"] is False
    assert res.support_given["p1_0"] is True
    assert res.move_succeeded["p1_1"] is True
    assert res.dislodged == {"p2_0"}


def test_hold_support_does_not_protect_bounced_mover() -> None:
    """In strict DATC, a unit ordered to MOVE that bounces cannot receive hold support."""
    units = {
        "p0_0": _u("p0_0", 0, "M1"),
        "p0_1": _u("p0_1", 0, "FS1"),
        "p2_0": _u("p2_0", 2, "N1"),
        "p2_1": _u("p2_1", 2, "FN1"),
        "p3_0": _u("p3_0", 3, "M2"),
    }
    orders = {
        "p0_0": Order.move("p0_0", "M2"),  # Bounces against p3_0 holding M2
        "p0_1": Order.support("p0_1", "p0_0", "M1"),  # Invalid hold support for a mover!
        "p3_0": Order.hold("p3_0"),
        "p2_0": Order.move("p2_0", "M1"),  # Strength 2 push into M1
        "p2_1": Order.support("p2_1", "p2_0", "M1"),
    }
    res = adjudicate(units, orders)
    assert res.support_given["p0_1"] is False
    assert res.move_succeeded["p2_0"] is True
    assert res.dislodged == {"p0_0"}


def test_three_unit_rotation_cycle_succeeds() -> None:
    """Uncontested 3-unit circular movement S1 -> M1 -> FS1 -> S1 rotates simultaneously."""
    units = {
        "p0_0": _u("p0_0", 0, "S1"),
        "p0_1": _u("p0_1", 0, "M1"),
        "p1_0": _u("p1_0", 1, "FS1"),
    }
    orders = {
        "p0_0": Order.move("p0_0", "M1"),
        "p0_1": Order.move("p0_1", "FS1"),
        "p1_0": Order.move("p1_0", "S1"),
    }
    res = adjudicate(units, orders)
    assert res.move_succeeded["p0_0"] is True
    assert res.move_succeeded["p0_1"] is True
    assert res.move_succeeded["p1_0"] is True
    assert res.new_units["p0_0"].pos == "M1"
    assert res.new_units["p0_1"].pos == "FS1"
    assert res.new_units["p1_0"].pos == "S1"
