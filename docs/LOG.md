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
