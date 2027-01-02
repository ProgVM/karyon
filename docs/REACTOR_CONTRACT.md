# `docs/REACTOR_CONTRACT.md` — Minimal Boundary, Window Isolation & Anti-Prompter Contract

Author: Bazilevs (ProgVM)  
Status: ACTIVE CONTRACT SPEC (no core code modified, no new `exp_*` launched)  
Companion to: `MANIFEST_V2.md` (canonical @ `f338c66`)

This document fixes the **minimal interface, exact binary layout, Linux process/staging isolation, phase handoff, persistence/rollback policy, and anti-prompter falsification protocol** for the closed loop `out_bits -> env/reactor -> in_bits`. It contains no abstractions or metaphors for the substrate itself.

---

## 1. Window Formats & Alignment

Both exchange windows are **flat, raw byte buffers**, strictly **multiple of 4096 bytes** (page-aligned). Neither buffer may contain intent headers, type tags, pointers, string fields, `errno` codes, or debug metadata.

### 1.1 `out_bits` (substrate -> boundary -> reactor)
- Flat raw byte array, size `N_out` where `N_out >= 4096 && (N_out % 4096 == 0)`.
- Contents: raw snapshot of the substrate's output window for the current pass only.
- Integrity / ordering: optional external CRC64 and monotonic sequence number (`gen_id`) live **strictly in orchestrator metadata**, never inside `out_bits` or substrate state (`MANIFEST_V2.md` §2.3).

### 1.2 `in_bits` (reactor -> boundary -> substrate) — Exact 4-Byte Prefix Layout
- Flat raw byte array of **4096 bytes** (one MMU page; remaining 4092 bytes exist solely for page alignment, NOT as reserved payload capacity).
- Little-endian packed prefix (**4 bytes total**, zero padding, **no `errno` field**):

| Offset | Size / Type | Field | Allowed Values | Writer |
|---|---|---|---|---|
| `0` | `uint8_t` | `admissibility` | `0=OK`, `1=ERR`, `2=TIMEOUT` (`3..255` -> contract fail) | Reactor |
| `1` | `uint8_t` | `boundary_fault` | `0=NONE`, `1=FAULT` (`2..255` -> contract fail) | Reactor / Orchestrator |
| `2` | `uint8_t` | `resource_bucket` | Quantized external resource scalar (`0..255`, e.g., tick/budget bucket) | **Orchestrator only** (must be `0x00` in reactor staging buffer) |
| `3` | `uint8_t` | `reserved` | Strictly `0x00` (any non-zero -> contract fail) | Nobody (checked `== 0`) |
| `4..4095` | `4092 B` | page tail | Strictly `0x00` (any non-zero -> contract fail) | Nobody (checked `== 0`) |

- Effective reactor-to-substrate bandwidth is strictly bounded to `{OK, ERR, TIMEOUT} x {NONE, FAULT}` (**6 states, ≈2.58 bits/pass**). External timing/resource measurements are quantized into `resource_bucket` **solely by the orchestrator** so the reactor cannot smuggle side-channel bits through raw cycle counts or `errno` values.
- **Explicitly forbidden in `in_bits`:**
  - `errno` codes or raw 32/64-bit unquantized counters from the reactor;
  - memory addresses, offsets, page indices, or bit indices of "wrong" words;
  - bit masks of suggested mutations or ready-made patches;
  - weight/reward tables, gradients, loss vectors, or per-cell scores;
  - "best epoch" counters, reference targets, `gen_id`, or debug/convenience metadata.

### 1.3 Strict Tail Verification (No Silent Auto-Zeroing)
1. Before entering Phase 2, the orchestrator supplies a freshly zeroed 4096-byte staging page to the reactor.
2. On transition `2 -> 3`, the orchestrator **checks first, never auto-zeros**:
   - byte `0` in `{0, 1, 2}`;
   - byte `1` in `{0, 1}`;
   - byte `2 == 0x00` (reactor must not populate `resource_bucket`);
   - byte `3 == 0x00`;
   - bytes `4..4095 == 0x00`.
3. Any non-zero byte outside allowed values triggers an **immediate contract failure**. Silently overwriting dirty tail bytes before inspection is strictly forbidden because it hides violations.

---

## 2. Linux Isolation Model, Phase Matrix & `gen_id`

### Why Direct Cross-Process `mprotect` Is NOT Used
On Linux:
- Threads within a single process share a single page table, so `mprotect()` cannot isolate threads from each other.
- Across separate processes, an orchestrator cannot directly invoke `mprotect()` on another process's virtual address space (without intrusive mechanisms like `ptrace` / `userfaultfd`).

Therefore, this contract enforces isolation via **separate processes + disjoint staging pages + `memfd` with `F_SEAL_WRITE`**:
- Substrate and reactor run in **separate address spaces** with **zero shared writable mappings** and no fd/mapping to internal `TOPO` / `STATE` / `CODE` sections.
- Phase handoffs publish immutable snapshots into fresh **sealed `memfd`** descriptors (`F_SEAL_WRITE | F_SEAL_SHRINK | F_SEAL_GROW`) mapped `PROT_READ` by the receiver, eliminating both retroactive tampering and TOCTOU races during validation.
- A monotonic external **`gen_id`** lives strictly in orchestrator metadata and is carried on an external control channel (pipe/socket) between orchestrator and reactor — never inside `out_bits` or `in_bits`. Stale or replayed `gen_id` responses are rejected.

### Phase Matrix

| Phase | Substrate (Karyon process) | Boundary / Orchestrator | Reactor (external process) |
|---|---|---|---|
| **1. Output capture** | Writes its own `out_bits` staging buffer; previous sealed `in_bits` is `PROT_READ` (or unmapped) | Advances `gen_id`; waits for pass boundary; captures/copies `out_bits` into fresh `memfd` (`F_SEAL_WRITE`) | No handle to new `out_bits` or `in_bits` |
| **2. Environment evaluation** | Blocked / detached from current exchange buffers | Records external start/end timing; exposes sealed `out_bits` (`PROT_READ`) + fresh zeroed 4096 B `in_bits` staging page (`RW`) to reactor; sends `gen_id` on control channel | Reads sealed `out_bits`; writes only bytes `0..1` of its staging `in_bits`; returns `gen_id` on control channel |
| **3. Validation & feedback return** | Receives fresh sealed `in_bits` (`PROT_READ`) after validation passes | Detaches/reads reactor staging page into private memory; verifies `gen_id`, bytes `0..3`, and `tail[4..4095] == 0` (**no auto-zeroing**); writes quantized `resource_bucket` (byte `2`); seals final 4096 B `memfd` (`F_SEAL_WRITE`); logs external delta/checkpoint | Revoked/detached; waits on control channel |
| **4. Boundary rollback** | Stopped until restore completes | On **survival boundary** breach only, restores last valid snapshot + external deltas; advances `gen_id` | Detached / idle |

### Contract Invariants
1. **Disjoint mappings:** the reactor process holds **no** file descriptors, virtual addresses, or mappings to internal `TOPO` / `STATE` / `CODE` sections.
2. **No TOCTOU:** validation runs exclusively on an orchestrator-private copy after reactor write access ends (or unshared copy from reactor staging).
3. **Atomic phase & `gen_id`:** stale/duplicate responses matching `!= current gen_id` are rejected.
4. **Zero bypass tolerance:** writing to byte `2` (`resource_bucket`), byte `3` (`reserved`), or `tail[4..4095]`, sending invalid enum values, or masking `FAULT`/`ERR` into `OK` is an immediate contract failure.

---

## 3. Persistence & Rollback Policy

- **Base snapshots:** rare full `.kcore v2` snapshots verified by CRC64-ECMA-182 (`include/kcore_v2.h`).
- **Deltas:** frequent external delta records (page/offset diffs written strictly outside the substrate).
- **Rollback trigger (survival boundary only):**
  - **Does trigger rollback:** corrupted CRC64 / integrity failure, fatal signal (`SIGSEGV`/`SIGILL`), hang/timeout past hard resource limit, hard memory exhaustion.
  - **Does NOT trigger rollback:** normal `ERR` or `TIMEOUT` feedback inside `in_bits`, or an "ugly"/"low-score" `out_bits` snapshot.

---

## 4. Anti-Substitution & "Prompter Test" (`R` / `C` / `N`)

All three modes run on the **same binary**, **same starting snapshot + deltas**, **same tick/memory/window budget**, **same `gen_id` phase schedule**, and **same observer**:

- **Mode `R` (Real reactor):** the reactor process computes and writes only bytes `0..1` (`admissibility`, `boundary_fault`) from `out_bits`, leaving bytes `2..4095 == 0x00` so §1.3 validation applies unchanged. After validation passes, the **orchestrator** writes its own quantized `resource_bucket` (byte `2`) and seals this `gen_id`'s fresh `in_bits` `memfd` snapshot (per §2; the next `gen_id` uses a new staging page/descriptor, never modifying a sealed one).
- **Mode `C` (Constant):** the `C` feedback source writes a single fixed valid pair `(admissibility, boundary_fault)` into bytes `0..1` (e.g., always `OK/NONE` or always `ERR/NONE`), independent of `out_bits`, with bytes `2..4095 == 0x00` passing the exact same §1.3 validation. After validation, the **orchestrator** writes a fixed constant `resource_bucket` (byte `2`) so no varying timing signal leaks into `C`.
- **Mode `N` (Distribution-matched independent noise):** the `N` feedback source writes only bytes `0..1` (`admissibility`, `boundary_fault`) drawn independently of `out_bits` from the **empirical marginal distribution of `R`** (e.g., shuffled/resampled), strictly keeping bytes `2..4095 == 0x00` so it passes the **exact same §1.3 validation** (no manual injection into the reactor staging buffer's byte `2` and no bypass of the boundary validator). Separately, after §1.3 validation passes, the **orchestrator** populates byte `2` (`resource_bucket`) from its own independent draw matched to `R`'s empirical `resource_bucket` marginal distribution (preventing real-time latency correlation from leaking `out_bits` through byte `2`). This keeps writer ownership strictly faithful to §1.2 while closing both the "varying input vs constant input" and "latency side-channel" loopholes.

### Measured Signals (strictly separated from transport)
- **Loop signals (used for verdict):** distribution of env responses over time, frequency of survival-boundary breaches (crashes, timeouts, CRC failures), fraction of surviving `gen_id` generations without external rollback, and consistency under repeated identical `out_bits` at different `gen_id` (catches hidden answer tables/caches inside the reactor).
- **Transport signals (appendix only, NEVER proof of loop behavior):** `cold_ns`, `warm_ns`, `mincore`, `CRC64`, `ISA` checks.

### Falsification / Failure Criteria
1. **Prompter leak:** disabling feedback (`R -> C` or `R -> N`) does **not** degrade loop behavior, or `R` jumps to target faster than the information capacity of the narrow `in_bits` channel allows.
2. **Dead or stubbed reactor:** `R`, `C`, and `N` are statistically indistinguishable (either environment gives no gradient or substrate ignores `in_bits`).
3. **Contract violation:** any direct write from reactor into `TOPO`/`STATE`/`CODE`, any PRNG/TRNG inside the substrate (`MANIFEST_V2.md` §2.5), any non-zero byte in `resource_bucket`/`reserved`/`tail` written by the reactor, any `errno` leak, or any `FAULT`/`ERR` rewritten to `OK`.

---

## 5. Minimal Dry Test-Harness Spec (NO `sweep_*`)

Purpose: validate **only** process/staging isolation, `memfd` seals, exact 4-byte prefix & strict tail checking, `gen_id` freshness, rollback boundary, and `R`/`C`/`N` plumbing — **not** throughput or model quality.

1. **Test 1 — Process & mapping isolation:** launch substrate and reactor as separate OS processes; verify `.kcore v2` fd and internal `TOPO`/`STATE`/`CODE` mappings are absent from the reactor process (e.g., `/proc/<reactor_pid>/maps` and `/proc/<reactor_pid>/fd`).
2. **Test 2 — `memfd` seal enforcement:** attempt `write()` / `ftruncate()` / `mmap(PROT_WRITE, MAP_SHARED)` on sealed `out_bits` (from reactor) and sealed `in_bits` (from substrate); assert all fail (`EPERM` / `EACCES` / `SIGSEGV` in a forked probe).
3. **Test 3 — Strict prefix & tail check (no auto-zeroing):** inject individually: (a) `admissibility = 3`, (b) `boundary_fault = 2`, (c) non-zero `resource_bucket` (byte `2`) written by reactor, (d) non-zero `reserved` (byte `3`), (e) single non-zero byte in `tail[4..4095]`. Assert orchestrator rejects **every** case with contract failure without auto-zeroing.
4. **Test 4 — `gen_id` freshness:** replay a reactor control-channel reply carrying `gen_id - 1`; assert orchestrator rejects it.
5. **Test 5 — Rollback boundary:** inject (a) valid `ERR` in `in_bits` -> assert **no** rollback; (b) simulated `SIGSEGV` or CRC64 mismatch -> assert rollback to last valid snapshot + external deltas succeeds and `gen_id` advances.
6. **Test 6 — Dry `R`/`C`/`N` plumbing:** verify orchestrator swaps `R`, `C`, and distribution-matched `N` sources without changing the substrate binary, initial snapshot, or budget.
7. **Pass/Fail rule:** **zero** succeeded forbidden writes/mappings, **zero** accepted dirty tails or invalid bytes `0..3`, **zero** accepted stale `gen_id`, **zero** swallowed `ERR`/`FAULT` flags. Transport timings (`cold_ns`/`warm_ns`) are NOT part of pass/fail.

---

## 6. Current Repository Window-Isolation Audit (`karyon @ f338c66`)

Only files explicitly inspected in this pass are marked checked; everything else is **`not confirmed`**.

| Path / Symbol | Status | Finding |
|---|---|---|
| `include/kcore_v2.h` | Checked (grep + header comment) | Defines page-aligned `TOPO`/`STATE`/`CODE` container & CRC64. Contains **no** `out_bits`/`in_bits`, `memfd` seal handoff, `gen_id`, reactor interface, or phase matrix (gap). |
| `experiments/exp_1434_kcore_v2_roundtrip.cpp` | Partial check (grep only) | Roundtrip/mmap test using `std::vector<uint8_t>` buffers for `topo`/`state`/`code`/`meta`. No reactor/window isolation present; full body **`not confirmed`**. |
| `experiments/exp_1435_kcore_v2_x86_emitter.cpp` | Checked (grep + lines 56–337 excerpts) | `exec_code_page` allocates anonymous `PROT_READ\|PROT_WRITE` mmap, `memcpy`s code, `mprotect`s `PROT_READ\|PROT_EXEC`; `main` also does `mmap(PROT_READ\|PROT_WRITE, MAP_SHARED)` of whole `.kcore` and `memcpy`s `STATE` to stack arrays (`st_ref`, `st_jit`), plus direct `mmap(PROT_READ\|PROT_EXEC, code_off)`. **No** separate process reactor boundary, `memfd`, `out_bits`/`in_bits`, or `gen_id`. |
| `experiments/exp_1436_kcore_v2_prefetch.cpp` | Checked (grep + key lines) | Benchmark over `mmap(PROT_READ, MAP_PRIVATE)` sections with `switch (kind)` (line 400) and stub 16-byte `CODE` payload (lines 34, 154–155, never executed); line 134 references `xorshift64` for `STATE` initialization (benchmark fixture, not a live reactor loop). **No** `out_bits`/`in_bits`, reactor, or `gen_id`. |
| `experiments/exp_1433_prefetch_core.cpp` | **`not confirmed`** | Not inspected in this pass. |
| `experiments/exp_1420..1432*.cpp` | **`not confirmed`** | Not inspected in this pass. |
| Delta persistence layer | Absent (`gap`) | Only full `.kcore v2` snapshots exist; no external delta journal found in inspected paths. |
