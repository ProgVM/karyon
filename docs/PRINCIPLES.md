# `docs/PRINCIPLES.md` — Engineering Principles

Author: Bazilevs (ProgVM)

Non-negotiable engineering rules for Karyon-CoRE.

---

## Core Design Goal

> **Zero abstractions. Self-improvement without fixed boundaries.**

1. **No separation of code and data/memory:** Prefer a single contiguous address space (`RWX` pages + shared registers) over split program/data layouts.
2. **No separation of algorithm and substrate:** Build directly on silicon operations instead of high-level abstractions.
3. **No artificial boundaries:** No tokenizers, fixed byte framing, spatial coordinate boxes, external supervisor losses, or hand-crafted task heuristics in tabula-rasa experiments.

Target (Principle 0): give the system freedom and a drive toward stability, without imposed mechanisms, and converge to 0 error on deterministic tasks and near the entropy floor on non-deterministic tasks.

---

## No Temporary Hacks (Anti-PVA)

Do not add temporary workarounds, surrogate heuristics, or "we'll remove it later" crutches into core architectures. If a component is a cheat or violates the design constraints, either leave it out or explicitly mark the experiment as a diagnostic / non-compliant baseline — never present it as a finished solution.

---

## Three Hard Prohibitions

### 1. No Temporary Scaffolding
No surrogate heuristics or intermediate hacks disguised as the target architecture.

### 2. No Imposed Functional Mechanisms
Do not hand-craft:
- Static attractor pools or hardcoded discrete graph nodes;
- Fixed hash tables, lookup dictionaries, or token registries;
- Artificial reward scalers, Goodhart-exploiting penalties, or supervisor networks;
- Pre-engineered loop branches or virtual machine opcodes (when claiming zero-imposition).

Required operators, memory topologies, and stability regimes must emerge bottom-up.

### 3. No Metric Falsification (Anti-Goodhart)
Do not optimize a proxy metric that hides failure on the actual task. Never mark an experiment `POSITIVE` if the core task is unverified or simplified into a toy mock.

---

## Target Substrate Properties

1. **Native silicon execution:** x86-64 / AVX2 instructions, direct ALU bitwise ops, `RWX` executable memory.
2. **Unity of code and state:** Instructions and mutable state share the same memory and registers.
3. **Bit-stream interface (`V = 2`):** Raw `b_t in {0, 1}` stream without tokenizer or byte boundaries.
4. **Autonomous memory management:** Allocation, retrieval, and pruning driven by internal dynamics rather than fixed external lookup tables.
5. **Causal drive toward stability:** Changes guided by actual prediction error reduction (`F -> 0`).
