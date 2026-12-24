# `docs/PHILOSOPHY.md` — Design Rationale

Author: Bazilevs (ProgVM)

Why Karyon-CoRE avoids conventional ML abstractions and tries to operate directly on native silicon dynamics.

---

## Core Idea: Zero Abstractions

In this project, "abstraction" includes any artificial separation between layers that physically interact:

1. **Program vs. memory (code/data split):** Standard von Neumann separation detaches execution from state. Karyon experiments aim to keep executable machine instructions and mutable state inside one shared memory region (`RWX` pages).
2. **Algorithm vs. substrate:** Computation is constrained and shaped by hardware reality. Instead of ignoring silicon behind high-level abstractions, we work directly with bitwise ALU instructions, registers, and cache/memory behavior.
3. **Training vs. inference:** Instead of splitting the lifecycle into frozen weights and a separate training phase, the system updates continuously online as bits arrive.
4. **Input / hidden / output boxes:** Instead of fixed vector layers and token boundaries, the interface is a continuous binary stream (`V = 2`).

---

## 1. Beyond Biological Imitation and Standard Transformers

Biological neural circuits evolved under strict metabolic and latency limits (low spiking frequency, glucose constraints). Copying neurons literally onto silicon ignores what silicon is actually good at.

Standard deep learning stacks rely on BPE tokenizers, large static `O(D^2)` weight matrices, and softmax attention over fixed context windows. They do not easily support continuous single-pass online adaptation without catastrophic forgetting or high compute cost.

Working assumptions of Karyon-CoRE:
1. Intelligence is substrate-independent and can emerge from causal error-minimization dynamics.
2. Native silicon primitives (bitwise logic, shifts, registers, memory pages) are a valid computational medium in their own right.

---

## 2. Unity of Code and State

In target `RWX` architectures:
- Executable instructions and mutable state share the same physical address space.
- Editing behavior and updating state happen in the same relaxation loop.
- Hardware faults (`SIGILL`, `SIGSEGV`) can be caught and treated as instability signals during search/mutation.

---

## 3. Raw Bit Stream (`V = 2`)

No tokenizer, ASCII framing, or fixed embedding dimensions:

`b_t in {0, 1}`  <=>  `s_t in {-1.0, +1.0}`

Any higher-level structure (bytes, grammar, periodicity, state machines) must be discovered by the system directly from the bit stream.

---

## 4. Bottom-Up Structure Formation

Given minimal primitives and a causal drive to reduce prediction error (`F -> 0`), the goal is for the system to synthesize its own delay taps, routing, and stable regimes — aiming for 0 error on deterministic tasks and the entropy floor on stochastic ones, without hand-built task-specific crutches.
