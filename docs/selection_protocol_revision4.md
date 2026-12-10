# The Witness Ledger — Selection Protocol Revision 4

## Why the protocol changed

The G0 preflight on 12 training examples produced five independently verified successes overall: one answerable task, zero ambiguous tasks, and four insufficient-information tasks. It also produced seven independently verified failures. The previous selection gate required at least one verified success in every category. That gate made the verified-success control infeasible even though a global positive pool existed.

The observed absence of ambiguous successes is retained as a baseline finding. It is not repaired by relabelling responses, injecting synthetic successes, or weakening the verifier.

## Revised matched-overall-quota comparison

All three arms select the same total number of rows from the shared 72-task G0 candidate pool:

1. **Confidence-selected:** the highest-confidence candidates, without correctness filtering.
2. **Verified-success:** independently verified successes only. Sampling is balanced across categories represented in the success pool. If unique verified successes are fewer than the quota, sampling with replacement is explicitly recorded. Categories with no verified successes contribute zero rows.
3. **Witness-preserving:** a matched overall quota containing verified failures paired with reference-derived corrections, plus verified successes where available. Failed model outputs remain in the ledger and are never supervised as ground-truth targets.

The category composition is policy-dependent and is recorded in selection manifests and arm summaries. Therefore, aggregate comparisons are exploratory and must be interpreted alongside per-category metrics, selected category counts, and replacement counts. In particular, if the verified-success arm has no ambiguous examples while the witness arm contains corrected ambiguous examples, that difference is a defining feature of the observed selection policies and a potential confound; it must not be hidden.

## What the pilot can conclude

A complete run can answer a scoped G0-to-G1 question about one update to Qwen2.5-1.5B-Instruct on this synthetic text-to-SQL dataset. It cannot establish multi-generation persistence, broad generalization, or statistical significance. One seed and 30 held-out tasks support descriptive pilot findings only.

## Preflight observation from the user's 12-example run

- Answerable: 1/4 independently verified successes; 3/4 execution errors.
- Ambiguous: 0/4 correct clarification actions; 4/4 answered instead of clarified.
- Insufficient information: 4/4 correct uncertainty actions.
- Overall: 5/12 verified successes and 7/12 verified failures.

These are pilot smoke-test observations, not the final 72-task G0 candidate pool or held-out test performance. The output-format correction succeeded; the remaining observed weakness is failure to ask for clarification on the sampled ambiguous prompts.
