# `rlpost`: Multi-Agent RL Post-Training via 2v2 Zero-Press Mini-Diplomacy

A single-GPU (**RTX 5090, 32GB VRAM**) research & engineering codebase for **Multi-Agent Reinforcement Learning (MARL) post-training** of LLMs using **LoRA**, **Dr. GRPO / GRPO / RLOO**, **Prioritized Fictitious Self-Play (PFSP)**, and **vLLM Sleep Mode + Multi-LoRA hot-swapping**.

See [RESEARCH.md](RESEARCH.md) for the full 2025–2026 literature survey (SPIRAL, MARS/MARSHAL, PopuLoRA, GiGPO, Dr. GRPO, TextArena, Hanabi/Overcooked/Diplomacy benchmarks).

---

## Project Layout

```text
rlpost/
├── pyproject.toml                  # uv project & optional [train] / [vllm] extras
├── RESEARCH.md                     # MARL LLM post-training survey & design rationale
├── configs/
│   ├── phase2_sft.yaml             # Phase 2: Fast LoRA SFT warmup on T2/T3 trajectories
│   ├── phase3_vs_bots.yaml         # Phase 3: RL verification strictly vs fixed bots
│   └── phase4_selfplay.yaml        # Phase 4: Full multi-LoRA PFSP self-play
├── src/rlpost/
│   ├── env/                        # Pure-Python 10-node Mini-Diplomacy & DATC adjudicator
│   │   ├── graph.py                # Strictly symmetric 10-node topology + automorphisms
│   │   ├── types.py                # Unit, Order, EnvConfig, TurnRecord
│   │   ├── adjudicator.py          # Kruijswijk exact land-only DATC adjudicator
│   │   ├── canonical.py            # Bidirectional 4-seat perspective canonicalizer
│   │   ├── parser.py               # Strict <think> + <orders> parser with HOLD fallback
│   │   └── env.py                  # MiniDiplomacyEnv (reset, step, clone, render_prompt)
│   ├── bots/
│   │   └── bots.py                 # Fixed benchmark bots: T0 Random, T1 Greedy, T2 Support, T3 1-Ply Search
│   ├── eval/
│   │   └── tournament.py           # Round-robin tournament, Elo ratings & Ad-Hoc Cross-Play
│   ├── orchestrator/
│   │   ├── buffer.py               # TrajectoryBuffer + discounted G_t + GRPO/Dr. GRPO/RLOO
│   │   ├── pfsp.py                 # PFSP matchmaker (50% latest / 30% p(1-p) snaps / 20% bots)
│   │   └── runner.py               # Lockstep N-game batched rollout & eval runner
│   ├── trainer/
│   │   ├── config.py               # Pydantic run & SFT configs (with shaping annealing)
│   │   ├── vllm_engine.py          # Multi-LoRA vLLM wrapper with Sleep/Wake & cache busting
│   │   ├── grpo_trainer.py         # PyTorch + PEFT LoRA GRPO/Dr. GRPO + free disable_adapter KL
│   │   ├── sft_warmup.py           # Phase 2 LoRA SFT warmup
│   │   └── run_rl.py               # 4-phase alternating single-GPU RL training loop
│   └── scripts/
│       └── generate_sft_data.py    # Synthetic T2/T3 SFT trajectory generator
└── tests/                          # Exhaustive DATC, canonicalization, bot & orchestrator tests
```

---

## Quickstart (`uv`)

### 1. Core CPU Environment (Phase 1: Env, Bots, Tests, Tournament)

```bash
uv sync
uv run pytest
uv run rlpost-tournament --games 100 --ad-hoc
```

### 2. GPU Training & vLLM Rollout Dependencies (Phases 2–4 on RTX 5090)

> **Disk Space Note:** Installing CUDA PyTorch + vLLM + `bitsandbytes` requires ~7–9 GB, and downloading `Qwen/Qwen3-4B` requires ~8 GB. Make sure you have **25+ GB free** on `/` before running the full GPU install (or use `UV_NO_CACHE=1` to avoid keeping wheel caches).

```bash
uv sync --extra train --extra vllm
# Or without wheel cache if disk is tight:
# UV_NO_CACHE=1 uv sync --extra train --extra vllm
```

### 3. Phased Training Workflow

1. **Phase 1 — Verify Environment & Bot Hierarchy (CPU):**
   ```bash
   uv run pytest
   uv run rlpost-tournament --games 100 --ad-hoc
   ```
2. **Phase 2 — Optional SFT Warmup (eliminates syntax/XML errors before RL):**
   ```bash
   uv run rlpost-gen-sft --output data/sft_trajectories.jsonl --num-samples 800 --teacher T3 --opponent T2
   uv run rlpost-sft --config configs/phase2_sft.yaml
   ```
3. **Phase 3 — RL Loop Verification vs. Fixed Bots (T1 -> T2):**
   ```bash
   uv run rlpost-train --config configs/phase3_vs_bots.yaml
   ```
4. **Phase 4 — Multi-LoRA PFSP Self-Play + Eval Dashboard:**
   ```bash
   uv run rlpost-train --config configs/phase4_selfplay.yaml
   ```
