# `KEP.md` — Karyon Engineering Protocol

Author: Bazilevs (ProgVM)

Protocol rules for designing, running, and evaluating experiments in Karyon-CoRE.

---

## Core Design Goal

> **Zero abstractions. Self-improvement without fixed boundaries.**

In this project, "abstraction" means any artificial separation or hand-built prior imposed on the system:

1. **No imposed high-level mechanisms:** Avoid hardcoding structures like wave packets, fixed pyramidal lags, fixed context windows (e.g., 256 bits / 1024 bytes), predefined attractor pools, or fixed frequency bands. If the system needs history or timescale separation, it should form them inside a single representation.
2. **No code/data split:** Where possible, keep executable state and mutable memory in one contiguous address space instead of separating program and data.
3. **No algorithm/substrate split:** Tie computation directly to native silicon operations (bitwise ALU ops, registers, memory pages) rather than abstract layers.
4. **No artificial boundaries:** Avoid tokenizers, fixed byte framing, hand-crafted supervisor losses, or heuristic gates when testing unconstrained architectures.

The target behavior (Principle 0): given freedom and a drive toward prediction stability, without imposed mechanisms, converge toward:
- Deterministic tasks: 0 error (`F = 0`, 100% accuracy).
- Predictable stochastic tasks: near minimal entropy.
- Noisy/chaotic tasks: lowest achievable error bound.

---

## Empirical Integrity Rules (Anti-Falsification)

1. **No oversimplified mocks:** Do not replace hard tasks with trivial synthetic stand-ins (e.g., simple bit-rotations, fake linear sequences, toy games) to claim convergence. Benchmarks must use real data streams or unsimplified dynamics.
2. **No metric fitting (Goodhart's law):** Do not add heuristic reward multipliers or hand-tuned penalty scores that inflate metrics while the actual task stays unsolved.
3. **No false `POSITIVE` verdicts:** Never mark an experiment `POSITIVE` or report `final_loss = 0.0` if the core task is unsolved or unverified.
4. **Mandatory compliance audit:** Every experiment should verify that the environment was not mocked, simplified, or leaked.
5. **Self-correction:** If an experiment violates rules 1–3, mark it `REJECTED`, log it as an anomaly, and do not build on its claims.

---

## Zero Imposed Architecture

1. **No top-down structural templates:** Do not impose fixed attractor classes, static hash tables, lookup dictionaries, diffusion fields, fixed windowing taps, or prescriptive branch logic when claiming emergent/tabula-rasa behavior.
2. **Bottom-up emergence:** Start from minimal primitives (raw bits `V=2`, ALU ops, continuous scalar/phase dynamics) and let higher-level structure emerge only from interaction and error minimization.
3. **Role of the engineer:** Provide an unsimplified environment, run selection/learning dynamics, and record unbiased telemetry. Clearly label any heuristic or structural prior that *is* present.

---

## Operating Principles

1. **Substrate-independent computation:** Intelligence does not require imitating biological neurons; build directly on native silicon dynamics.
2. **Native execution speed:** Heavy loops and state transitions run in C++20 / x86-64 / AVX2 (or CUDA where applicable). Python is only for thin orchestration.
3. **No imposed mechanisms (Principle 0 / 3):** No hardcoded attractor graphs, hash tables, tokenizers, search trees, refractory if-else gates, or external supervisor MLPs in tabula-rasa experiments.
4. **Bit-stream interface (`V = 2`):** Raw binary stream `b_t in {0, 1}` (equivalently `s_t in {-1.0, +1.0}`), without subword tokenizers or fixed 8-bit framing.
5. **Topological state over static weight matrices:** Avoid large static `O(D^2)` weight matrices. Store compact topology / delay taps (`O(K)`) and dynamic working state in `.kcore` containers.
6. **Causal credit assignment:** Avoid purely blind random search. Track which dynamic taps or edits actually reduce prediction error and guide changes accordingly.
7. **Noise resilience:** Perturbed trajectories should relax back toward stable states when noise or bit flips occur.
8. **No artificial capacity ceilings:** Avoid hardcoded context windows or fixed channel caps where dynamic growth is feasible.
9. **Full self-control & sufficient time:** If the system can modify its own parameters/state freely, evaluate convergence with adequate relaxation time before declaring limits.
10. **Grounded in code and telemetry:** Communicate strictly in terms of implementation, measurements, and clear technical trade-offs.
11. **Continuous-time agency:** Couple evaluation to real sensorimotor or streaming loops where actions affect subsequent inputs.
12. **Protect working structures:** Preserve verified low-error structures against destructive overwriting when adapting to new streams.
13. **Native hardware primitives:** Prefer dynamic layouts and direct register/bit operations (`XOR`, shifts, `POPCNT`) over heavy static abstractions.

---

## Experiment Rules

### Rule #1 — Hypothesis & Telemetry First
No architectural change is merged without an isolated script (`experiments/exp_*.py` or `experiments/exp_*.cpp`) measuring effectiveness, throughput, and stability.

### Rule #2 — Multi-Criteria Evaluation
Verdicts cannot rely on a single proxy metric. Required targets:
- Deterministic tasks: `0` error (`100.00%` accuracy).
- Predictable stochastic tasks: near minimal entropy.
- Chaotic / noisy tasks: minimal entropy lower bound with noise tolerance.
- No regression on previously solved tasks, and reasonable throughput.

### Rule #3 — Complete Code (No Placeholders)
Production code must be complete, compilable, and free of `...` or `// TODO` stubs. Code comments in English.

### Rule #4 — Internal State Diagnostics
Log internal trajectories, saturation stats, and routing/edit behavior to explain why a run succeeded or failed.

### Rule #5 — Cumulative Progress
Verified `POSITIVE` changes are preserved and carried forward. Rejected or falsified claims are explicitly documented as such.

### Rule #6 — Keep Docs Updated
Record significant architectural changes and honest benchmark updates in `KEP.md`, `docs/PRINCIPLES.md`, `docs/PHILOSOPHY.md`, and `docs/LOG.md`.
