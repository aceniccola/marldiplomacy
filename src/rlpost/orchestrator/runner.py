"""Batched lockstep multi-game rollout runner supporting multi-LoRA serving & bots."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Protocol

from rlpost.bots import BaseBot, make_bot
from rlpost.env import PLAYER_TEAM, SYSTEM_PROMPT, EnvConfig, MiniDiplomacyEnv, Team
from rlpost.orchestrator.buffer import TrajectoryBuffer, Transition
from rlpost.orchestrator.pfsp import OpponentSpec, PFSPMatchmaker


@dataclass(slots=True)
class GenerationRequest:
    prompt: str
    adapter_name: str  # "latest", snapshot_id, or "base"
    adapter_path: str | None


@dataclass(slots=True)
class GenerationResponse:
    text: str
    prompt_ids: list[int] = field(default_factory=list)
    completion_ids: list[int] = field(default_factory=list)
    logprobs: list[float] = field(default_factory=list)


class PolicyEngine(Protocol):
    """Protocol implemented by VLLMPolicyEngine (and lightweight mock engines for tests)."""

    def generate_batch(self, requests: list[GenerationRequest]) -> list[GenerationResponse]: ...


@dataclass(slots=True)
class SeatAgent:
    kind: str  # "llm" or "bot"
    trainable: bool
    adapter_name: str = "latest"
    adapter_path: str | None = None
    bot: BaseBot | None = None


@dataclass(slots=True)
class RolloutSummary:
    num_games: int
    num_transitions: int
    latest_wins: int = 0
    latest_losses: int = 0
    draws: int = 0
    total_turns: int = 0
    malformed_orders: int = 0
    illegal_orders: int = 0
    total_trainable_orders: int = 0
    total_completion_chars: int = 0
    cross_supported_attacks: int = 0

    @property
    def win_rate(self) -> float:
        return self.latest_wins / self.num_games if self.num_games else 0.0

    @property
    def score_rate(self) -> float:
        return (self.latest_wins + 0.5 * self.draws) / self.num_games if self.num_games else 0.5

    @property
    def malformed_rate(self) -> float:
        return (
            self.malformed_orders / self.total_trainable_orders
            if self.total_trainable_orders
            else 0.0
        )

    @property
    def illegal_rate(self) -> float:
        return (
            self.illegal_orders / self.total_trainable_orders
            if self.total_trainable_orders
            else 0.0
        )

    @property
    def avg_turns(self) -> float:
        return self.total_turns / self.num_games if self.num_games else 0.0

    @property
    def avg_completion_chars(self) -> float:
        return (
            self.total_completion_chars / self.num_transitions if self.num_transitions else 0.0
        )


def build_chat_prompt(user_prompt: str) -> str:
    """Format system + turn prompt for chat/instruct models (or plain fallback)."""
    return f"{SYSTEM_PROMPT}\n\n{user_prompt}"


class BatchedRolloutRunner:
    """Runs N games in parallel, batching all LLM seats across games per turn."""

    def __init__(
        self,
        engine: PolicyEngine,
        env_config: EnvConfig | None = None,
        seed: int = 42,
    ) -> None:
        self.engine = engine
        self.env_config = env_config or EnvConfig()
        self.rng = random.Random(seed)
        self._bot_cache: dict[str, BaseBot] = {}

    def _get_bot(self, tier: str) -> BaseBot:
        if tier not in self._bot_cache:
            self._bot_cache[tier] = make_bot(tier)
        return self._bot_cache[tier]

    def run_episodes(
        self,
        num_games: int,
        matchmaker: PFSPMatchmaker,
        latest_adapter_path: str | None,
        base_seed: int = 0,
        train_both_sides_on_selfplay: bool = True,
    ) -> tuple[TrajectoryBuffer, RolloutSummary]:
        """Execute `num_games` in parallel lockstep and return filled TrajectoryBuffer."""
        envs: list[MiniDiplomacyEnv] = []
        seat_configs: list[dict[int, SeatAgent]] = []
        opp_specs: list[OpponentSpec] = []
        latest_teams: list[Team] = []
        bot_rngs: list[dict[int, random.Random]] = []

        for g in range(num_games):
            env = MiniDiplomacyEnv(config=self.env_config)
            env.reset(seed=base_seed + g)
            envs.append(env)

            opp = matchmaker.sample_opponent(latest_adapter_path=latest_adapter_path)
            opp_specs.append(opp)

            # Alternate SOUTH/NORTH for symmetry
            latest_team: Team = "SOUTH" if (g % 2 == 0) else "NORTH"
            latest_teams.append(latest_team)

            seats: dict[int, SeatAgent] = {}
            for pid in (0, 1, 2, 3):
                p_team = PLAYER_TEAM[pid]
                if p_team == latest_team:
                    seats[pid] = SeatAgent(
                        kind="llm",
                        trainable=True,
                        adapter_name="latest",
                        adapter_path=latest_adapter_path,
                    )
                elif opp.kind == "latest":
                    seats[pid] = SeatAgent(
                        kind="llm",
                        trainable=train_both_sides_on_selfplay,
                        adapter_name="latest",
                        adapter_path=latest_adapter_path,
                    )
                elif opp.kind == "snapshot":
                    seats[pid] = SeatAgent(
                        kind="llm",
                        trainable=False,
                        adapter_name=opp.name,
                        adapter_path=opp.adapter_path,
                    )
                else:
                    assert opp.bot_tier is not None
                    seats[pid] = SeatAgent(
                        kind="bot",
                        trainable=False,
                        bot=self._get_bot(opp.bot_tier),
                    )
            seat_configs.append(seats)
            bot_rngs.append(
                {pid: random.Random((base_seed + g) * 1009 + pid * 97 + 17) for pid in (0, 1, 2, 3)}
            )

        buffer = TrajectoryBuffer()
        summary = RolloutSummary(num_games=num_games, num_transitions=0)

        active_indices = list(range(num_games))
        while active_indices:
            # 1. Gather one fat batch of all LLM prompts across all active games
            batch_requests: list[GenerationRequest] = []
            batch_meta: list[tuple[int, int, str]] = []  # (game_idx, pid, full_prompt)

            for g in active_indices:
                env = envs[g]
                seats = seat_configs[g]
                for pid in (0, 1, 2, 3):
                    agent = seats[pid]
                    if agent.kind == "llm":
                        prompt_text = build_chat_prompt(env.render_prompt(pid))
                        batch_requests.append(
                            GenerationRequest(
                                prompt=prompt_text,
                                adapter_name=agent.adapter_name,
                                adapter_path=agent.adapter_path,
                            )
                        )
                        batch_meta.append((g, pid, prompt_text))

            # 2. Run single batched inference call
            responses = self.engine.generate_batch(batch_requests) if batch_requests else []
            llm_outputs: dict[tuple[int, int], tuple[str, GenerationResponse]] = {}
            for (g, pid, prompt_text), resp in zip(batch_meta, responses, strict=True):
                llm_outputs[(g, pid)] = (prompt_text, resp)

            # 3. Step every active environment simultaneously
            still_active: list[int] = []
            for g in active_indices:
                env = envs[g]
                seats = seat_configs[g]
                turn_idx = env.turn
                unit_counts_before = {pid: len(env.player_units(pid)) for pid in (0, 1, 2, 3)}

                actions: dict[int, dict | str] = {}
                for pid in (0, 1, 2, 3):
                    agent = seats[pid]
                    if agent.kind == "llm":
                        _, resp = llm_outputs[(g, pid)]
                        actions[pid] = resp.text
                    else:
                        assert agent.bot is not None
                        actions[pid] = agent.bot.select_orders(env, pid, bot_rngs[g][pid])

                _, rewards, done, info = env.step(actions, canonical_orders=False)
                summary.cross_supported_attacks += info.cross_supported_attacks[latest_teams[g]]

                for pid in (0, 1, 2, 3):
                    agent = seats[pid]
                    if agent.kind == "llm" and agent.trainable:
                        prompt_text, resp = llm_outputs[(g, pid)]
                        buffer.add(
                            Transition(
                                game_id=g,
                                turn_idx=turn_idx,
                                player_id=pid,
                                team_id=PLAYER_TEAM[pid],
                                matchup_key=opp_specs[g].name,
                                prompt_text=prompt_text,
                                completion_text=resp.text,
                                reward=rewards[pid],
                                is_trainable=True,
                                prompt_ids=list(resp.prompt_ids),
                                completion_ids=list(resp.completion_ids),
                                old_logprobs=list(resp.logprobs),
                                malformed_orders=info.malformed_orders[pid],
                                illegal_orders=info.illegal_orders[pid],
                            )
                        )
                        summary.num_transitions += 1
                        summary.malformed_orders += info.malformed_orders[pid]
                        summary.illegal_orders += info.illegal_orders[pid]
                        summary.total_trainable_orders += max(1, unit_counts_before[pid])
                        summary.total_completion_chars += len(resp.text)

                if not done:
                    still_active.append(g)
                else:
                    summary.total_turns += env.turn
                    lt = latest_teams[g]
                    if env.winner == lt:
                        summary.latest_wins += 1
                        score = 1.0
                    elif env.winner is None:
                        summary.draws += 1
                        score = 0.5
                    else:
                        summary.latest_losses += 1
                        score = 0.0
                    if opp_specs[g].kind == "snapshot":
                        matchmaker.update_result(opp_specs[g].name, score)

            active_indices = still_active

        return buffer, summary

    def evaluate_vs_fixed_bots(
        self,
        adapter_path: str | None,
        tiers: tuple[str, ...] = ("T0", "T1", "T2", "T3"),
        games_per_tier: int = 100,
        base_seed: int = 10000,
        include_adhoc_t2: bool = True,
    ) -> dict[str, RolloutSummary]:
        """Evaluate (π_θ, π_θ) vs T0-T3 and Ad-Hoc Cross-Play (π_θ, T2) vs (T2, T2)."""
        results: dict[str, RolloutSummary] = {}
        for idx, tier in enumerate(tiers):
            mm = PFSPMatchmaker(fixed_bot_tier=tier, seed=base_seed + idx)
            _, summary = self.run_episodes(
                num_games=games_per_tier,
                matchmaker=mm,
                latest_adapter_path=adapter_path,
                base_seed=base_seed + idx * 1000,
                train_both_sides_on_selfplay=False,
            )
            results[f"team_vs_{tier}"] = summary

        if include_adhoc_t2:
            results["adhoc_pi_T2_vs_T2"] = self._evaluate_adhoc_crossplay(
                adapter_path=adapter_path,
                partner_tier="T2",
                opponent_tier="T2",
                num_games=games_per_tier,
                base_seed=base_seed + 50000,
            )
        return results

    def _evaluate_adhoc_crossplay(
        self,
        adapter_path: str | None,
        partner_tier: str,
        opponent_tier: str,
        num_games: int,
        base_seed: int,
    ) -> RolloutSummary:
        """Evaluate (π_θ, partner_bot) vs (opponent_bot, opponent_bot) with swapped sides."""
        partner_bot = self._get_bot(partner_tier)
        opp_bot = self._get_bot(opponent_tier)

        envs: list[MiniDiplomacyEnv] = []
        seat_configs: list[dict[int, SeatAgent]] = []
        pi_teams: list[Team] = []
        bot_rngs: list[dict[int, random.Random]] = []

        for g in range(num_games):
            env = MiniDiplomacyEnv(config=self.env_config)
            env.reset(seed=base_seed + g)
            envs.append(env)

            pi_team: Team = "SOUTH" if (g % 2 == 0) else "NORTH"
            pi_teams.append(pi_team)
            # Also alternate left vs right seat for π_θ
            pi_seat = (0 if (g // 2) % 2 == 0 else 1) if pi_team == "SOUTH" else (
                2 if (g // 2) % 2 == 0 else 3
            )

            seats: dict[int, SeatAgent] = {}
            for pid in (0, 1, 2, 3):
                if pid == pi_seat:
                    seats[pid] = SeatAgent(
                        kind="llm",
                        trainable=True,
                        adapter_name="latest",
                        adapter_path=adapter_path,
                    )
                elif PLAYER_TEAM[pid] == pi_team:
                    seats[pid] = SeatAgent(kind="bot", trainable=False, bot=partner_bot)
                else:
                    seats[pid] = SeatAgent(kind="bot", trainable=False, bot=opp_bot)
            seat_configs.append(seats)
            bot_rngs.append(
                {pid: random.Random((base_seed + g) * 1009 + pid * 97 + 29) for pid in (0, 1, 2, 3)}
            )

        summary = RolloutSummary(num_games=num_games, num_transitions=0)
        active = list(range(num_games))

        while active:
            reqs: list[GenerationRequest] = []
            meta: list[tuple[int, int]] = []
            for g in active:
                env = envs[g]
                for pid in (0, 1, 2, 3):
                    if seat_configs[g][pid].kind == "llm":
                        reqs.append(
                            GenerationRequest(
                                prompt=build_chat_prompt(env.render_prompt(pid)),
                                adapter_name="latest",
                                adapter_path=adapter_path,
                            )
                        )
                        meta.append((g, pid))

            resps = self.engine.generate_batch(reqs) if reqs else []
            out_map = {key: resp for key, resp in zip(meta, resps, strict=True)}

            still_active: list[int] = []
            for g in active:
                env = envs[g]
                actions: dict[int, dict | str] = {}
                for pid in (0, 1, 2, 3):
                    agent = seat_configs[g][pid]
                    if agent.kind == "llm":
                        actions[pid] = out_map[(g, pid)].text
                    else:
                        assert agent.bot is not None
                        actions[pid] = agent.bot.select_orders(env, pid, bot_rngs[g][pid])

                _, _, done, info = env.step(actions, canonical_orders=False)
                for pid in (0, 1, 2, 3):
                    if seat_configs[g][pid].kind == "llm":
                        summary.num_transitions += 1
                        summary.malformed_orders += info.malformed_orders[pid]
                        summary.illegal_orders += info.illegal_orders[pid]
                        summary.total_trainable_orders += max(1, len(env.player_units(pid)))
                        summary.total_completion_chars += len(out_map[(g, pid)].text)

                if not done:
                    still_active.append(g)
                else:
                    summary.total_turns += env.turn
                    if env.winner == pi_teams[g]:
                        summary.latest_wins += 1
                    elif env.winner is None:
                        summary.draws += 1
                    else:
                        summary.latest_losses += 1
            active = still_active

        return summary
