# `docs/LOG.md` — Honest Engineering Log

Author: Bazilevs (ProgVM)

Unvarnished retrospective of what actually worked, what was a disguised crutch, and what failed under harder audits.

---

## Summary of Three Epochs

### Epoch 1: CTW / GainNode / Bit-Sliced C++ Models (`EXP-1186` – `EXP-1197`)
- Early strong scores on `Rule30`, `Rule110`, `LFSR16`, and Wikipedia bits relied heavily on tree/counter/LUT-like machinery (`CTW`, `GainNode`, `c0/c1` probability tables, or fixed structural templates).
- Useful as empirical upper-bound baselines, **not** zero-abstraction architectures.

### Epoch 2: C++ SoA CMOS TriGate Arrays (`EXP-1207`, `EXP-1217`, `EXP-1231`)
- Removed CTW, trees, hash tables, `float`, and LUTs.
- Used `TriGate` struct arrays (up to `528,384` gates), signed `int16_t q` + `age`, fixed 256-bit windows `W[0..3]`, and fixed `W0 & 63` lane demuxing.
- **Reported metrics (from ledger):**
  - `EXP-1217` (`266k` gates): 8-domain avg `87.30%` vs `88.10%` ceiling (`Wiki 86.52%`, `Grid2D 86.32%`, `Rule30 99.00%`, `Rule110 98.68%`, `SWITCH 93.73%`, `XOR96 76.54% odd`).
  - `EXP-1231` (`528k` gates, multi-tier cascade `d=0..48` + melt): 8-domain avg `87.64%` (`Wiki 88.26%`, `Grid2D 87.03%`, `Dyck 53.18%`, `SWITCH 97.86%`, `LFSR16 99.69%`, `Rule110 98.87%`, `XOR96 87.15% odd`).
- **Honest caveat:** Still a C++ SoA simulator with fixed 256-bit windows and fixed lane routing — not unified `RWX` code+state. Also `Rule30`/`Rule110` exact ceilings on `W=64` are `99.03%`/`99.25%` due to wraparound at `i%64 in {0, 63}`.

### Epoch 3: Pure `RWX` x86-64 Continuum Prototypes (`EXP-1232` – `EXP-1276`)
- Moved code and mutable state into a single `mmap(RWX)` arena with a `PROT_NONE` guard page.
- `EXP-1240`–`EXP-1243` proved fast raw execution (`0.86–7.80 us/bit`) and `NOT1 100%`, `Rule110 96.68%`, `TXOR ~75%`, `Grid2D ~81–87%`, `Wiki ~72–73%`, but `EXP-1243` still lagged sharply (`72.70%` 8-dom avg; `LFSR16 49.90%`, `Rule30 50.02%`).
- **`EXP-1276` audit (`EXP-1276-AUDIT`, verdict: `REJECTED`):**
  - Initial `EXP-1276` looked `POSITIVE` on the original suite (`switch_tail_acc=99.43`, `wiki_400k_tail_acc=89.3`, `rule110_tail_acc=99.12`, `whitenoise_tail_acc=49.82`).
  - Under harder unbiased tests, it collapsed:
    - `lfsr24_tail_acc = 49.55%` (chance)
    - `xor150_odd_acc = 50.19%` (chance)
    - `rule30_w128_tail_acc = 49.94%` (chance)
    - `dyck_boundary_acc = 72.74%`
  - Verdict reclassified to **`REJECTED`**.

---

## Known Open Problems

1. Close the accuracy gap between pure `RWX` x86-64 code+state and C++ SoA CMOS arrays without sneaking back `TriGate` structs, fixed `W[0..3]` windows, or `W0 & 63` demuxing.
2. Solve genuinely long-range / high-period tasks (`LFSR24`, `XOR150`, `Rule30 W=128`) where previous `RWX` prototypes collapsed to ~50%.
3. Handle true stack/depth structure (`Dyck` boundaries) without hand-coded counters.
4. Note on repo state: this container is checked out at `fc08ef9` (`origin/main`); local `exp_12*` source files from earlier unpushed runs are not present in this working tree.

---

## Honest Audit: First-Principles Pause (`EXP-1333..1347`)

Full thinking notes saved in `docs/KARYON_THINKING_NOTES.md` (no permanent architecture claimed yet).

### Drift Caught in `EXP-1333..1344`
- Despite moving the mutator inside `RWX`, `EXP-1333..1344` still depended on a **host C++ GA (`K=256` arenas)**, an **external Laplace e-process (`Q32 + exp2`)**, **fixed `12B` slot framing**, and a **`mem_off` code/data split** (while fully unguarded `U1` self-write hit `1980/2000` eval faults and killed `5/5` isolated children).
- Across epochs we swung between **Smart Frankenstein** (`EXP-1296`: 3 separate walled modules `SplitCell` + `GF(2)` with `mode 2` cubic features + `EnvelopeUnit` + `stride` + `if/else` router) and **Blind Soup** (`EXP-1344`: blind random mutations with zero causal credit assignment → `Wiki 68.37%`, `Rule30 50%`, `LFSR24 50%`, `Dyck 64.45%`).

### Key Mathematical & Diagnostic Findings (`EXP-1345..1347` + bipolar check)
1. **Kearns (1998) SQ / parity lower bound**: blind/Hebbian/GA/TriGate substrates cannot solve arbitrary zero-gradient parity (`LFSR24+`) in polynomial time without exact `XOR` cancellation (`a ^ a = 0`).
2. **All 256/256 ECAs solve at `depth <= 2` (`0/8` errors)** with zero `mode 2` cubic features by splitting on the single lag maximizing residual-error separation (`|P(e=1|x=1) - P(e=1|x=0)|`) over affine `GF(2)` leaves.
3. **1.5% CA boundary-wrap poisoning**: dense `D=256` `GF(2)` fails `98.2%` of the time (`0.985^256 = 1.77%`), solved by protecting `GF(2)` hypotheses with out-of-sample integer Wald charge `q^2/(n+1)` + overconfident heat melt (`+2/-1`).
4. **Honest `Dyck-2` ceiling audit**: fixed my own ceiling bug (`65.59%` was wrong; true conditional LIFO-stack Bayes optimum is **`76.49%`**). `Dyck2+Q = 66.74%` is honestly **`-9.75%`** below the true stack ceiling because a scalar charge `Q_t` is not a LIFO stack.
5. **Single uniform diagnostic prototype (`EXP-1346/1347` — NOT claimed as final Karyon; still C++ structs/tree/`GF(2)`/`c0,c1`):**
   - `NOT1 100.00%`, `Period5 100.00%`, `LFSR24 100.00%` (1 node), `XOR_d3 75.92%` (`odd=100.00%`, 0 clock bits), `Rule30_W128 99.54%` (11 nodes), `Rule110_W128 99.55%` (17 nodes), `StickyDyck12+Q 71.83%` (15 nodes, no `EnvelopeUnit`), `SWITCH 100.00%`, `WhiteNoise 50.19%` (1 node, 0 splits), `Wiki_1M 84.48%` (867 nodes, 670ms).
   - Pure bipolar variant (0 `c0/c1` counters, only `q, fq, eq`): `WhiteNoise 50.19%` (1 node, 0 splits), `Wiki_1M D=32+T 85.29%` (16,729 nodes, 680ms), `StickyDyck12+Q 66.59%` (regression).
   - Still honestly unsolved: `XOR150` (`odd=50.50%`), `Dyck-2` (`-9.75%` vs stack Bayes ceiling `76.49%`), and compiling the unified substrate natively inside one contiguous `RWX` arena without C++ structs.
