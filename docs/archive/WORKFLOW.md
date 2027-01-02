# `docs/WORKFLOW.md` — Collaboration & Experiment Workflow

Author: Bazilevs (ProgVM)

Working conventions for Karyon-CoRE experiments and communication.

---

## 1. Communication Style

- Be direct, concrete, and honest. No hype, no buzzwords, no lecturing.
- Show actual numbers, deltas, and failure modes.
- Keep responses focused on architecture, measurements, and next steps — avoid dumping large unmodified code blocks into chat.

---

## 2. Experiment Workflow

1. Write an isolated diagnostic script under `experiments/exp_<id>_<name>.cpp` (or `.py` when thin orchestration is needed).
2. Compile with `-O3` (and native SIMD flags where appropriate) and run on unsimplified benchmarks.
3. Audit results against honest ceilings (including hard/unbiased tests such as `LFSR24`, `XOR150`, `Rule30 W=128`, `Dyck` boundaries, real Wikipedia UTF-8 bits).
4. Record exact metrics and verdict (`POSITIVE`, `NEGATIVE`, `REJECTED`, or `DIAGNOSTIC`) in the empirical ledger and `docs/LOG.md`.
5. Keep only verified improvements; revert or archive dead ends.
6. Update docs and commit cleanly to git with descriptive conventional commit messages.

---

## 3. Honesty & Documentation Hygiene

- If a prior experiment is later found to rely on a shortcut, ceiling mismatch, or hidden prior, reclassify it (`REJECTED` / `PARTIAL`) and note why in `docs/LOG.md`.
- Keep file names short, plain, and descriptive.
- Sync persistent runtime/ledger state after major milestones so progress survives container resets.
