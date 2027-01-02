# `MANIFEST_V2.md` — Karyon Active Specification & Boundary Law

Author: Bazilevs (ProgVM)  
Status: ACTIVE (sole active architectural manifesto; supersedes archived `BLUEPRINT.md`, `KEP.md`, `PRINCIPLES.md`, `PHILOSOPHY.md`, `ANTI_DOGMA.md`, `WORKFLOW.md`)  
Baseline repo state: `karyon` @ `20538d6` (no core code modified by this document)

---

## 1. Core Law: Boundary Between External Mechanisms and the Substrate

> **External side (outside Karyon):** abstractions, mechanisms, tooling, build systems, ISA representation adapters, snapshots + frequent deltas, observer, and reactor are **allowed**.
>
> **Internal side (inside Karyon):** using external mechanisms, abstractions, or hidden levers to **impose topology**, **steer mutations**, **override output behavior (A -> B)**, or **place artificial ceilings** is **forbidden**.

Operational filter for every change:
- Is this a **representation adapter / external observer / boundary contract**, or a **hidden lever controlling internal topology**?
- Changing bit layout (e.g., for another CPU ISA) is permitted **only if logical input-output behavior and verified invariants remain identical**.

---

## 2. Inside the Substrate

1. **Bits and hardware operations only:** raw bit-level state and native silicon transformations (`AND`, `OR`, `XOR`, `NOT`, shifts, loads/stores, cache lines, registers, page boundaries).
2. **No metaphor entities:** no hardcoded ontological classes/objects representing "neurons", "cells", "atoms", "waves", "strings", "layers", "modules", or fixed role-assigned variable hierarchies inside the core.
3. **No imposed continuity or discrete framing:** do not inject an explicit "continuity variable", internal step/epoch counter `for t in ...`, fixed context window, train/eval split, or episode reset into the substrate. Any continuity or discreteness emerges solely from closed-loop operation and hardware execution.
4. **No hardcoded selection rules or loss functions inside topology:** no embedded fitness/penalty weights, reward tables, magic thresholds, or branch-routed task heuristics inside the core.
5. **No artificial RNG or TRNG inside the core:** do not insert PRNGs (`xorshift`, `splitmix`, `rand`, etc.) or hardware TRNG (`RDRAND`/`RDSEED`) inside the core as a "novelty button". Trajectory divergence comes from internal state/history, finite-space interference/aliasing, and real physical/environmental dynamics.
6. **No code/data split (within the OS contract):** executable instructions and mutable state are treated as a single substrate without artificial logical separation between "program" and "memory/data". Where the host OS/MMU enforces `W^X` / `PROT_EXEC` page permissions (non-writable executable mappings, non-executable data pages), transitions occur strictly via explicit OS permission flips or unified mapped pages at the boundary — this is a **host OS contract constraint**, not a logical code/data split inside Karyon's design.
7. **Hardware as the only real boundary:** do not impose artificial software caps beyond actual hardware limits (memory, pages, alignment, OS contract `W^X`/`PROT_EXEC`, resource budgets enforced externally).

---

## 3. Reactor Contract (External Consequence Channel)

The reactor is **not** a teacher, controller, or loss function embedded in topology. It is a narrow external consequence channel at the boundary:

1. **Output port (substrate -> boundary):** fixed raw buffer / register window / mapped region without semantic interpretation inside the core.
2. **Permitted reactor feedback (boundary -> input port):** narrow physical/environmental response signals only:
   - admissibility / pass-fail flag (whether the output satisfied the environment contract without fatal fault),
   - latency / resource response (cycles, counters, external quantized `resource_bucket` — **never** `errno` codes or raw reactor timers),
   - collision or window-exhaustion event.
3. **Forbidden in reactor -> substrate:** addresses/indices of "wrong" words, ready-made patches, mutation masks, weight/reward lookup tables, "bad iteration" IDs, or any gradient/hint directing *how* to edit topology.
4. **Access isolation:** the reactor holds **no pointer** to internal topology and performs **no direct writes** into internal state; it writes only into the same external input port as the rest of the environment.
5. **Anti-prompter check:** replacing the reactor output with a constant signal or pure noise must reveal any hidden hint leak as a drop in adaptation at equal compute budget.

---

## 4. Persistence & Cross-Platform Representation (External Side)

1. **Rare snapshots + frequent deltas:** persistence across crashes, timeouts, and rollbacks is an external concern (disk). Use rare full verified snapshots (e.g., `.kcore v2` with CRC64-ECMA-182 and 4096-byte page alignment) plus frequent external deltas (page/offset diffs) with atomic rollback to the last valid snapshot.
2. **Rollback boundary:** rollback is triggered strictly by **survival boundaries** (illegal/faulting state, broken integrity CRC, hang/budget exhaustion) — never by an internal aesthetic judge or "ugly output" filter.
3. **Cross-platform ISA adaptation:** a portable snapshot/container may store canonical topology alongside an optional ISA-bound cached native code image (`code_isa_id` + `code_crc64`). Adapting bit representation for another ISA is allowed only as an external representation adapter preserving identical behavioral invariants.

---

## 5. Anti-Substitution & Honest Measurement

1. **Strict separation of artifacts:**
   - **Transport/container metrics** (`cold_ns`, `warm_ns`, `mincore`, `CRC64`, `ISA` check, `mmap` throughput) belong solely in container/adapter reports.
   - **Loop/substrate metrics** (output divergence/reproducibility on identical stimuli, post-fault/post-rollback stability, response to environment shift) must be measured on the **actual closed loop receiving real reactor feedback**.
2. **No counter optimization:** benchmarking a standalone hardcoded `sweep_*` loop is **never** evidence of substrate intelligence or superiority over another architecture.
3. **No stubbing / observer drift:** the observer may not suppress `ERR`, alter thresholds, or substitute a stub output buffer between runs without an explicit git diff and checksum record.
4. **No "spirit of the law" grading:** audits must cite exact file paths, function names, side effects (allocations, copies, branches, RNG/TRNG calls, thresholds), and explicit gaps — marking anything unverified as **`not confirmed`**.

---

## 6. Start Without Hidden Help

- Initial state is a **minimal valid bit image** (aligned, integrity-verified), not a hand-tuned "smart model" and not seeded with hidden internal selection heuristics.
- Any curriculum or staging lives **strictly outside** in the environment/reactor schedule and external resource/rollback limits.
- Inside the substrate there is no semantic distinction between "fault" and "novelty" — only current state and the next transformation.

---

## 7. Archived Legacy Documents & DB Directives Note

- Archived in `karyon/docs/archive/`: `KEP.md`, `ANTI_DOGMA.md`, `PHILOSOPHY.md`, `PRINCIPLES.md`, `WORKFLOW.md` (history preserved via `git mv`).
- Archived in `karyon_agent_runtime/agent_data/master_docs/archive/`: `BLUEPRINT.md`, `KEP.md` (history preserved via `git mv`).
- Active SQLite memory directives in `karyon_agent_runtime/agent_data/agent_state_v2.db`: 5 legacy manifest/creed directives + 1 situational flag (`active_user_directive`) moved to category `legacy_archived` (no deletions) and `canonical_manifest_path` set to `MANIFEST_V2.md` (byte-identical copy at `karyon_agent_runtime/agent_data/master_docs/MANIFEST_V2.md`); `karyon_public_repo_secrets_policy` and `honest_log_path` retained active.
