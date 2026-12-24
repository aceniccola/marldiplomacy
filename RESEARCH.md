# Multi-Agent RL Post-Training for LLMs: Research Survey & Task Design

This document summarizes the 2025–2026 research landscape on **Multi-Agent Reinforcement Learning (MARL) post-training for LLMs**, covering foundational benchmarks, newly released self-play frameworks, optimization algorithms, and why **2v2 Zero-Press Mini-Diplomacy** is an ideal single-GPU (RTX 5090, 32GB VRAM) testbed.

---

## 1. Why Multi-Agent RL Post-Training?

Single-agent RL with Verifiable Rewards (**RLVR**, e.g., DeepSeek-R1 style math/code GRPO) relies on static prompt datasets and hits a ceiling once problems are saturated. Multi-agent self-play post-training removes the static-dataset bottleneck by turning other agents into a **non-stationary autocurriculum**:

1. **Theory of Mind (ToM) & Opponent/Partner Modeling:** Optimal moves depend on predicting both hostile opponents and independent teammates.
2. **Transferable Reasoning:** Recent 2025–2026 results (**SPIRAL**, **MARS/MARSHAL**) show that training LLMs via self-play on multi-turn strategic games induces generalizable cognitive patterns (case analysis, expected value, counterfactual reasoning) that transfer zero-shot to math and science benchmarks (AIME, GPQA-Diamond).
3. **Implicit Coordination & Zero-Shot Coordination (ZSC):** Unlike natural-language debate or multi-agent chat pipelines, *zero-press* (no-chat) simultaneous-move team games force agents to coordinate purely through shared state, conventions, and trajectory inference—exposing the difference between true strategic coordination and brittle "secret handshakes."

---

## 2. Frontier Papers & Frameworks (2025–2026)

| Framework / Paper | Core Idea | Key Algorithmic Contribution | Relevance to `rlpost` |
| :--- | :--- | :--- | :--- |
| **SPIRAL** (2025–2026) | Self-play on multi-turn zero-sum text games (Tic-Tac-Toe, Kuhn Poker, Negotiation) | **Role-Conditioned Advantage Estimation (RAE)** to stabilize variance across asymmetric/alternating roles | Role/team-aware advantage normalization in multi-turn games |
| **MARS / MARSHAL** (ICLR 2026) | Multi-agent strategic self-play across cooperative & competitive games | **Turn-level advantage estimator** + **agent-specific advantage normalization** | Solving multi-turn credit assignment without a heavy critic |
| **PopuLoRA** (2025–2026) | Co-evolving populations of LoRA adapters on a single frozen base model | Weight-space evolution (mutation/crossover) across Teacher/Student LoRA adapters to avoid self-calibration collapse | Multi-LoRA hot-swapping on a single 5090; Phase 5 population extension |
| **MARTI / MARTI-v2** (Tsinghua C3I, 2025–2026) | Open-source LLM Multi-Agent Reinforced Training & Inference | Multi-agent tree search RL (`MARS²`), CTDE support, heterogeneous agent loops | Reference architecture for decoupled rollout vs. update phases |
| **GiGPO** (NeurIPS 2025) & **AT-GRPO** | Hierarchical / tree-structured GRPO for multi-turn agents | Episode-level macro advantages + step-level anchor-state grouping without critic memory overhead | Future upgrade path if turn-level credit assignment needs lower variance |
| **Dr. GRPO** ("GRPO Done Right", 2025) | Fixing length & difficulty biases in standard GRPO | Removes per-response length division (uses fixed $L_{\max}$) and optionally drops $\sigma$ division to avoid verbosity hacking on losses | Directly implemented in `rlpost` (`advantage_mode: dr_grpo`) so `<think>` blocks don't ramble on losing games |
| **RLOO** (REINFORCE Leave-One-Out) | Unbiased, low-variance critic-free baseline | Leave-one-out group mean baseline; mathematically close to Dr. GRPO | Supported alongside GRPO/Dr. GRPO in `rlpost` |
| **PFSP** (AlphaStar -> LLM Self-Play) | Prioritized Fictitious Self-Play | Samples historical snapshots weighted by $f(p) = p(1-p)$ where $p$ is current win rate | Prevents Rock-Paper-Scissors cycling and catastrophic forgetting |

---

## 3. Common & Newly Released Multi-Agent Benchmarks

### A. Pure Cooperative / Implicit Coordination Benchmarks
- **Hanabi (`LLM-Hanabi`, 2025–2026):** Imperfect-information cooperative card game requiring recursive Theory of Mind. Even frontier LLMs struggle without specialized scaffolding or RL self-play; great for pure cooperation, but lacks an opposing team.
- **Overcooked-AI / `Collab-Overcooked` (2025):** Real-time spatial coordination and ad-hoc teamwork. Tests implicit coordination well, but lacks adversarial competition.
- **Zero-Shot Coordination (ZSC) Suites (Other-Play, Off-Belief Learning):** Evaluate whether an agent trained via self-play can cooperate with *unseen* partners rather than relying on arbitrary symmetry-breaking conventions. We mirror this directly via our **Ad-Hoc Cross-Play** metric: $(\pi_\theta, T2)$ vs. $(T2, T2)$.

### B. Competitive & Mixed-Motive Benchmarks
- **TextArena (2025):** 100+ Gym-compatible single-, two-, and multi-player text games (board games, social deduction, negotiations). Popularized as the rollout harness for SPIRAL and MARSHAL.
- **OpenSpiel (DeepMind):** Classic C++/Python game-theoretic suite (Kuhn/Leduc Poker, Liar's Dice, Phantom Tic-Tac-Toe, Goofspiel, Bridge). High speed, though mostly 1v1 or non-team unless customized.
- **Full Diplomacy / Cicero / Diplomacy Arena (2025–2026):** 7-player simultaneous-move board game with press (negotiation) or no-press variants. Full 7-player Diplomacy has 75 provinces and 30–100+ turns—too large in context and episode length for fast LoRA RL iteration on a single RTX 5090.
- **Social Deduction (`CK-Arena`, Werewolf, Avalon, Undercover):** Strong Theory-of-Mind and deception tests, but primarily dialogue-driven (explicit communication) rather than pure simultaneous implicit coordination.

### C. Alternative Candidate Tasks Considered for a Single RTX 5090
If you later want to expand beyond Mini-Diplomacy, these also fit your requirements (simultaneous moves, team-based coop+comp, pure implicit coordination, LoRA-friendly):
1. **2v2 Zero-Press Mini-Diplomacy (Selected Primary Task):** 10-node strictly symmetric graph, simultaneous `HOLD`/`MOVE`/`SUPPORT`, DATC adjudication, 10-turn max horizon, ~250-token prompts. Cross-player `SUPPORT` creates an immediate, mathematically crisp coordination requirement: a lone unit bounces `1v1`, whereas a coordinated `MOVE` + teammate `SUPPORT` breaks through `2v1`—unless the enemy cuts the support!
2. **2v2 Simultaneous Capture-the-Flag / Grid-Tag (Zero-Chat):** 7×7 grid with simultaneous cardinal moves and shared vision; requires pincer flanking and role splitting (offense vs. defense) without communication.
3. **2v2 Bidding / Colonel Blotto + Resource Allocation:** Multi-round simultaneous allocation across battlefields where teammates must avoid over-committing to the same battlefield while outbidding the enemy pair.
4. **2v2 No-Chat Codenames / Bridge-Lite (Contract Trick-Taking):** Imperfect-information team trick-taking (e.g., Mini-Spades or Mini-Bridge without table talk) where card plays implicitly signal suit strength to a partner while defending against two opponents.

---

## 4. Why 2v2 Zero-Press Mini-Diplomacy Is Ideal Here

1. **Exact Match to All 6 Constraints:**
   - Simultaneous cooperative + competitive moves every turn.
   - Team-based 2v2 (extensible to 3v3 on a 15-node graph).
   - Pure implicit coordination: zero chat; teammates infer intent from board geometry and the last 2 turns of simultaneous order history.
   - Non-trivial optimal play: requires modeling both partner intent (will they support my push on `M1`?) and opponent counterplay (will `FN1` cut my support at `FS1`?).
   - Crisp episodes ($\le 10$ turns, <300-token prompts, capped `<think>` budget) enabling high-throughput batched rollouts on a single 32GB RTX 5090.
2. **Exact Symmetry & Verifiable Evaluation:**
   - Left–Right and South–North graph automorphisms allow perspective canonicalization (acting player is always `SOUTH`, left seat = `YOU`, right seat = `PARTNER`), doubling sample efficiency and guaranteeing a ~50% baseline for identical policies.
   - Four deterministic/seeded fixed bot tiers (`T0` Random → `T1` Greedy → `T2` Heuristic Support → `T3` Joint 1-Ply Search) plus Ad-Hoc Cross-Play `(π_θ, T2)` vs `(T2, T2)` make progress objectively measurable without self-play illusions.

---

## 5. Single-GPU (RTX 5090, 32GB VRAM) Engineering Insights

- **Colocated Two-Phase Loop:** Running vLLM and PyTorch training simultaneously OOMs a 32GB GPU. Using **vLLM Sleep Mode** (`enable_sleep_mode=True`, `sleep(level=1)` or `level=2`) frees KV cache and GPU weights between rollouts and LoRA updates.
- **CUDA Graph Caution:** Set `enforce_eager=True` on single-GPU colocated setups to prevent CUDA graph memory pool collisions with PyTorch's caching allocator across sleep/wake cycles.
- **Multi-Adapter Hot-Swapping:** Keep one frozen 3B–4B BF16 base model (~8 GB) in vLLM with `enable_lora=True`. Serving $\pi_\theta$ (Team A) and historical PFSP snapshots $\pi_{\theta'}$ (Team B) in the same batch costs only ~50–150 MB per LoRA adapter.
- **Zero-Cost Reference Model for KL:** In PEFT, `with model.disable_adapter():` evaluates the frozen base policy $\pi_{\text{ref}}$ with zero extra VRAM.
- **Exact On-Policy Logprobs:** Recomputing `old_logprobs` inside the PyTorch trainer before the clipped PPO/GRPO epochs avoids numerical drift between vLLM kernels and PyTorch FlashAttention/SDPA.
