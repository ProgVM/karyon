# `docs/ANTI_DOGMA.md` — Avoiding ML Defaults & Staying On-Spec

Author: Bazilevs (ProgVM)

Checklist to catch drift toward conventional ML defaults or over-engineered abstractions during Karyon-CoRE experiments.

---

## Common Drift Patterns to Reject

When troubleshooting a failing experiment, avoid reflexively falling back to:
- "Standard practice is to add a tokenizer / embedding / MLP / Adam optimizer."
- "Let's just add a hash table, lookup dict, or fixed context window temporarily."
- "Let's add a hand-crafted heuristic gate or extra penalty term to make the metric move."
- "Let's write a simplified toy benchmark to verify it converges."

Instead:
1. Inspect the exact failure mode in internal telemetry (which bits fail, why, at what lag/period).
2. Fix the underlying dynamics without sneaking in task-specific priors.
3. If a temporary diagnostic probe *is* needed, keep it isolated, label it clearly as a diagnostic, and do not report it as a substrate result.

---

## Reset Checklist

If an experiment drifts off-spec, verify:
1. **Interface:** Raw bit stream `V = 2` (`b_t in {0, 1}`), no byte/token framing.
2. **Code/data separation:** Are we accidentally building a fixed C++ struct/array machine instead of moving toward unified `RWX` code+state?
3. **No hidden crutches:** Zero CTW, trees, hash tables, `float`, LUTs, or hardcoded task rules.
4. **Honest benchmark:** Real unsimplified data streams (Wikipedia UTF-8 bits, un-mocked CA rules, non-trivial generators), with ceiling math verified honestly.
5. **No hype:** Report exact numbers, failures, and regressions plainly.
