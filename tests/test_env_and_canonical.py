"""Tests for graph symmetry, canonicalization, prompt rendering, parsing, and env rules."""

from __future__ import annotations

from rlpost.env import (
    ADJACENCY_SET,
    NODES,
    PERSPECTIVES,
    EnvConfig,
    MiniDiplomacyEnv,
    Order,
    OrderType,
    parse_orders_text,
    transform_node,
)


def test_graph_is_strictly_symmetric() -> None:
    """Graph adjacency is invariant under S<->N, 1<->2, and both combined."""
    for u in NODES:
        for v in ADJACENCY_SET[u]:
            assert u in ADJACENCY_SET[v], f"Adjacency not undirected: {u} - {v}"

    for flip_team in (False, True):
        for flip_side in (False, True):
            for u in NODES:
                tu = transform_node(u, flip_team, flip_side)
                # Involution check
                assert transform_node(tu, flip_team, flip_side) == u
                expected_neighbors = {
                    transform_node(v, flip_team, flip_side) for v in ADJACENCY_SET[u]
                }
                assert ADJACENCY_SET[tu] == expected_neighbors


def test_canonicalization_roundtrip_all_seats() -> None:
    """All 4 seats see identical initial canonical observations and round-trip orders."""
    env = MiniDiplomacyEnv(EnvConfig(units_per_player=2))
    obs = env.reset(seed=123)

    # Every player must see the exact same canonical initial prompt!
    prompts = [obs[pid]["prompt"] for pid in (0, 1, 2, 3)]
    assert len(set(prompts)) == 1
    assert len(prompts[0].split()) < 220  # Well under ~280 tokens

    for pid in (0, 1, 2, 3):
        persp = PERSPECTIVES[pid]
        assert obs[pid]["my_units"] == ["u0", "u1"]
        assert obs[pid]["units"]["u0"] == "S1"
        assert obs[pid]["units"]["u1"] == "FS1"
        assert obs[pid]["units"]["p0"] == "S2"
        assert obs[pid]["units"]["p1"] == "FS2"
        assert obs[pid]["units"]["e0"] == "N1"
        assert obs[pid]["units"]["e1"] == "FN1"
        assert obs[pid]["units"]["f0"] == "N2"
        assert obs[pid]["units"]["f1"] == "FN2"

        # Round-trip all legal orders
        legal_world = env.get_legal_actions(pid, canonical=False)
        for orders in legal_world.values():
            for w_ord in orders:
                c_ord = persp.order_to_canon(w_ord)
                back = persp.order_to_world(c_ord)
                assert back == w_ord


def test_units_per_player_1_config() -> None:
    """Config flag units_per_player=1 spawns exactly 1 unit per player on home SCs."""
    env = MiniDiplomacyEnv(EnvConfig(units_per_player=1))
    obs = env.reset(seed=7)
    assert len(env.units) == 4
    assert env.unit_counts() == {"SOUTH": 2, "NORTH": 2}
    for pid in (0, 1, 2, 3):
        assert obs[pid]["my_units"] == ["u0"]
        assert obs[pid]["units"]["u0"] == "S1"


def test_parser_strict_and_malformed_fallback() -> None:
    """Valid XML parses cleanly; malformed/missing orders default to HOLD with penalty."""
    valid_text = "<think>Push M1 with flank support.</think>\n<orders>\nu0: MOVE M1\nu1: SUPPORT u0 M1\n</orders>"
    res = parse_orders_text(valid_text, ["u0", "u1"])
    assert res.has_orders_tag is True
    assert res.malformed_count == 0
    assert res.canonical_orders["u0"] == Order.move("u0", "M1")
    assert res.canonical_orders["u1"] == Order.support("u1", "u0", "M1")

    # Missing block
    bad_res = parse_orders_text("I want to move to M1!", ["u0", "u1"])
    assert bad_res.has_orders_tag is False
    assert bad_res.malformed_count == 2
    assert bad_res.canonical_orders["u0"].order_type is OrderType.HOLD
    assert bad_res.canonical_orders["u1"].order_type is OrderType.HOLD

    # Env step penalty for illegal non-adjacent move + malformed text
    env = MiniDiplomacyEnv(EnvConfig(units_per_player=2, shaping_weight=0.0, format_penalty=0.05))
    env.reset(seed=0)
    _, rewards, _, info = env.step(
        {
            0: "<orders>\nu0: MOVE N2\nu1: HOLD\n</orders>",  # N2 not adjacent to S1 -> illegal
            1: "garbage output without tags",  # 2 malformed orders
            2: "<orders>\nu0: HOLD\nu1: HOLD\n</orders>",
            3: "<orders>\nu0: HOLD\nu1: HOLD\n</orders>",
        }
    )
    assert info.illegal_orders[0] == 1
    assert info.malformed_orders[1] == 2
    assert abs(rewards[0] - (-0.05)) < 1e-9
    assert abs(rewards[1] - (-0.10)) < 1e-9
    assert abs(rewards[2]) < 1e-9


def test_sticky_sc_and_4sc_win_condition() -> None:
    """Capturing 4 of 6 SCs ends the game immediately with +1/-1 team rewards."""
    env = MiniDiplomacyEnv(EnvConfig(units_per_player=2, shaping_weight=0.0))
    env.reset(seed=0)
    # Turn 1: South moves P0 onto M1 and P1 onto world M2 (canonical M1 for P1!)
    _, rewards, done, info = env.step(
        {
            0: "<orders>\nu0: MOVE M1\nu1: HOLD\n</orders>",
            1: "<orders>\nu0: MOVE M1\nu1: HOLD\n</orders>",
            2: "<orders>\nu0: HOLD\nu1: HOLD\n</orders>",
            3: "<orders>\nu0: HOLD\nu1: HOLD\n</orders>",
        }
    )
    assert env.units["p0_0"].pos == "M1"
    assert env.units["p1_0"].pos == "M2"
    assert done is True
    assert info.winner == "SOUTH"
    assert info.sc_counts == {"SOUTH": 4, "NORTH": 2}
    assert rewards[0] == 1.0 and rewards[1] == 1.0
    assert rewards[2] == -1.0 and rewards[3] == -1.0


def test_env_clone_is_independent() -> None:
    """Cloning env creates an isolated copy that does not mutate the parent."""
    env = MiniDiplomacyEnv(EnvConfig(units_per_player=2))
    env.reset(seed=1)
    cloned = env.clone()
    cloned.step(
        {
            0: "<orders>\nu0: MOVE M1\nu1: HOLD\n</orders>",
            1: "<orders>\nu0: HOLD\nu1: HOLD\n</orders>",
            2: "<orders>\nu0: HOLD\nu1: HOLD\n</orders>",
            3: "<orders>\nu0: HOLD\nu1: HOLD\n</orders>",
        }
    )
    assert cloned.turn == 1
    assert env.turn == 0
    assert env.units["p0_0"].pos == "S1"
    assert cloned.units["p0_0"].pos == "M1"
