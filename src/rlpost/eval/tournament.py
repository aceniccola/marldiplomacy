"""Tournament, Elo rating, Team Performance, and Ad-Hoc Cross-Play evaluation suite."""

from __future__ import annotations

import argparse
import math
import random
from dataclasses import dataclass

from rlpost.bots import BaseBot, make_bot
from rlpost.env import EnvConfig, MiniDiplomacyEnv, Team


@dataclass(slots=True)
class MatchupStats:
    south_name: str
    north_name: str
    games: int = 0
    team_a_wins: int = 0
    team_b_wins: int = 0
    draws: int = 0
    total_turns: int = 0
    total_cross_supports_a: int = 0
    total_cross_supports_b: int = 0

    @property
    def team_a_score(self) -> float:
        """Win rate counting draws as 0.5."""
        if self.games == 0:
            return 0.5
        return (self.team_a_wins + 0.5 * self.draws) / self.games

    @property
    def team_a_win_rate(self) -> float:
        return self.team_a_wins / self.games if self.games else 0.0

    @property
    def avg_turns(self) -> float:
        return self.total_turns / self.games if self.games else 0.0


def play_game(
    seat_bots: dict[int, BaseBot],
    seed: int,
    config: EnvConfig | None = None,
) -> tuple[Team | None, int, dict[Team, int]]:
    """Play one full 2v2 game with assigned bots per seat (0,1=SOUTH; 2,3=NORTH)."""
    env = MiniDiplomacyEnv(config=config)
    env.reset(seed=seed)
    seat_rngs = {pid: random.Random(seed * 1009 + pid * 97 + 13) for pid in (0, 1, 2, 3)}
    cross_supports: dict[Team, int] = {"SOUTH": 0, "NORTH": 0}

    while not env.done:
        actions = {
            pid: seat_bots[pid].select_orders(env, pid, seat_rngs[pid]) for pid in (0, 1, 2, 3)
        }
        _, _, _, info = env.step(actions, canonical_orders=False)
        cross_supports["SOUTH"] += info.cross_supported_attacks["SOUTH"]
        cross_supports["NORTH"] += info.cross_supported_attacks["NORTH"]

    return env.winner, env.turn, cross_supports


def evaluate_matchup(
    team_a: tuple[BaseBot, BaseBot],
    team_b: tuple[BaseBot, BaseBot],
    num_games: int = 100,
    base_seed: int = 42,
    swap_sides: bool = True,
    config: EnvConfig | None = None,
    name_a: str | None = None,
    name_b: str | None = None,
) -> MatchupStats:
    """Evaluate Team A vs Team B over `num_games` (swapping SOUTH/NORTH sides)."""
    label_a = name_a or f"{team_a[0].name}+{team_a[1].name}"
    label_b = name_b or f"{team_b[0].name}+{team_b[1].name}"
    stats = MatchupStats(south_name=label_a, north_name=label_b)

    for g in range(num_games):
        swapped = swap_sides and (g % 2 == 1)
        if not swapped:
            seats = {0: team_a[0], 1: team_a[1], 2: team_b[0], 3: team_b[1]}
            a_team: Team = "SOUTH"
            b_team: Team = "NORTH"
        else:
            seats = {0: team_b[0], 1: team_b[1], 2: team_a[0], 3: team_a[1]}
            a_team = "NORTH"
            b_team = "SOUTH"

        winner, turns, cross = play_game(seats, seed=base_seed + g, config=config)
        stats.games += 1
        stats.total_turns += turns
        stats.total_cross_supports_a += cross[a_team]
        stats.total_cross_supports_b += cross[b_team]
        if winner == a_team:
            stats.team_a_wins += 1
        elif winner == b_team:
            stats.team_b_wins += 1
        else:
            stats.draws += 1

    return stats


def compute_elo_ratings(
    tiers: list[str],
    matrix: dict[tuple[str, str], MatchupStats],
    iterations: int = 500,
    lr: float = 16.0,
) -> dict[str, float]:
    """Compute centered Bradley-Terry / Elo ratings from round-robin matchup stats."""
    elos = {t: 1000.0 for t in tiers}
    for _ in range(iterations):
        deltas = {t: 0.0 for t in tiers}
        for (a, b), st in matrix.items():
            if a == b or st.games == 0:
                continue
            expected_a = 1.0 / (1.0 + math.pow(10.0, (elos[b] - elos[a]) / 400.0))
            actual_a = st.team_a_score
            diff = actual_a - expected_a
            deltas[a] += lr * diff
            deltas[b] -= lr * diff
        for t in tiers:
            elos[t] += deltas[t] / max(1, len(tiers) - 1)
        mean_elo = sum(elos.values()) / len(elos)
        for t in tiers:
            elos[t] = elos[t] - mean_elo + 1000.0
    return elos


def run_round_robin(
    tiers: list[str] | None = None,
    games_per_pair: int = 100,
    seed: int = 42,
    units_per_player: int = 2,
) -> tuple[dict[tuple[str, str], MatchupStats], dict[str, float]]:
    """Run full round-robin (including mirror matches for symmetry check)."""
    tier_list = tiers or ["T0", "T1", "T2", "T3"]
    cfg = EnvConfig(units_per_player=units_per_player)
    bots = {t: make_bot(t) for t in tier_list}
    matrix: dict[tuple[str, str], MatchupStats] = {}

    for i, ta in enumerate(tier_list):
        for j, tb in enumerate(tier_list):
            if j < i:
                continue
            st = evaluate_matchup(
                (bots[ta], bots[ta]),
                (bots[tb], bots[tb]),
                num_games=games_per_pair,
                base_seed=seed + i * 10000 + j * 1000,
                swap_sides=True,
                config=cfg,
                name_a=ta,
                name_b=tb,
            )
            matrix[(ta, tb)] = st
            if ta != tb:
                rev = MatchupStats(
                    south_name=tb,
                    north_name=ta,
                    games=st.games,
                    team_a_wins=st.team_b_wins,
                    team_b_wins=st.team_a_wins,
                    draws=st.draws,
                    total_turns=st.total_turns,
                    total_cross_supports_a=st.total_cross_supports_b,
                    total_cross_supports_b=st.total_cross_supports_a,
                )
                matrix[(tb, ta)] = rev

    elos = compute_elo_ratings(tier_list, matrix)
    return matrix, elos


def main() -> None:
    parser = argparse.ArgumentParser(description="Run T0-T3 Mini-Diplomacy round-robin tournament.")
    parser.add_argument("--games", type=int, default=100, help="Games per pair (sides swapped).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--units-per-player", type=int, default=2, choices=[1, 2])
    parser.add_argument(
        "--ad-hoc",
        action="store_true",
        help="Also run Ad-Hoc Cross-Play check: (T3, T2) vs (T2, T2).",
    )
    args = parser.parse_args()

    tiers = ["T0", "T1", "T2", "T3"]
    matrix, elos = run_round_robin(
        tiers=tiers,
        games_per_pair=args.games,
        seed=args.seed,
        units_per_player=args.units_per_player,
    )

    print(
        f"\n=== 2v2 Zero-Press Mini-Diplomacy Round-Robin "
        f"({args.games} games/pair, units_per_player={args.units_per_player}) ==="
    )
    header = f"{'Row vs Col':<12}" + "".join(f"{t:>14}" for t in tiers) + f"{'Elo':>10}"
    print(header)
    print("-" * len(header))
    for ta in tiers:
        row = f"{ta:<12}"
        for tb in tiers:
            st = matrix[(ta, tb)]
            row += f"{st.team_a_score * 100:6.1f}% ({st.draws:2d}d)"
        row += f"{elos[ta]:10.1f}"
        print(row)

    print("\nMirror-Match Symmetry Check (target ~50.0%):")
    for t in tiers:
        st = matrix[(t, t)]
        print(
            f"  {t} vs {t}: A={st.team_a_wins}, B={st.team_b_wins}, "
            f"Draws={st.draws} -> Score={st.team_a_score * 100:.1f}% "
            f"(avg turns={st.avg_turns:.1f})"
        )

    if args.ad_hoc:
        cfg = EnvConfig(units_per_player=args.units_per_player)
        t2, t3 = make_bot("T2"), make_bot("T3")
        ah = evaluate_matchup(
            (t3, t2),
            (t2, t2),
            num_games=args.games,
            base_seed=args.seed + 99999,
            swap_sides=True,
            config=cfg,
            name_a="T3+T2",
            name_b="T2+T2",
        )
        print(
            f"\nAd-Hoc Cross-Play (T3+T2 vs T2+T2): "
            f"Score={ah.team_a_score * 100:.1f}% "
            f"(W={ah.team_a_wins}, L={ah.team_b_wins}, D={ah.draws})"
        )


if __name__ == "__main__":
    main()
