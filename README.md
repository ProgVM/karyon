# Karyon-CoRE

Author: Bazilevs (ProgVM)

Experimental C++20 / x86-64 research project exploring single-pass online bit-stream prediction (`V = 2`) with minimal abstractions — aiming to move away from tokenizers, static weight matrices, CTW/hash trees, and code/data separation toward self-modifying `RWX` native machine code.

---

## Design Goal

> Zero abstractions. Self-improvement without fixed boundaries.

Key rules (see [`KEP.md`](KEP.md)):
- **Raw bit interface (`V = 2`):** Predict `b_t in {0, 1}` directly, without tokenizers or fixed byte framing.
- **No static weight matrices or lookup trees:** No CTW, hash tables, `c0/c1` probability tables, floats, or LUTs in pure hardware experiments.
- **No code/data split (target):** Move from C++ struct/array simulators toward unified `RWX` executable memory where code and mutable state live together.
- **Honest benchmarks & ceilings:** Evaluate on real Wikipedia UTF-8 bits, cellular automata (`Rule30`, `Rule110`), `LFSR`, delayed `XOR`, `Dyck`, `Grid2D`, and regime-switching streams, checking against hard/unbiased variants.

---

## Benchmarks

Common test streams used in experiments:
- `NOT1`, `LFSR16` / `LFSR24`, delayed `XOR` (`TXOR`, `XOR96`, `XOR150`)
- `Rule30`, `Rule110` (note: internal CA width matters for exact ceiling due to boundary wrapping)
- `Dyck` (balanced parentheses / stack depth)
- `Grid2D` (2D stochastic process)
- `SWITCH` (non-stationary regime switching)
- Real Wikipedia UTF-8 raw bit stream
- White noise (sanity check -> should stay at ~50%)

---

## Current Status

See [`docs/LOG.md`](docs/LOG.md) for the honest retrospective and latest audit findings.

---

## Documentation

- [`KEP.md`](KEP.md) — Engineering protocol, experiment rules, and anti-falsification criteria.
- [`docs/PHILOSOPHY.md`](docs/PHILOSOPHY.md) — Design rationale and zero-abstraction goals.
- [`docs/PRINCIPLES.md`](docs/PRINCIPLES.md) — Core engineering principles and prohibitions.
- [`docs/ANTI_DOGMA.md`](docs/ANTI_DOGMA.md) — Checklist for avoiding conventional ML defaults and hidden crutches.
- [`docs/WORKFLOW.md`](docs/WORKFLOW.md) — Collaboration and experiment workflow.
- [`docs/LOG.md`](docs/LOG.md) — Honest engineering log and audit notes.
