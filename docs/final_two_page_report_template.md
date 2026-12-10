# FINAL TWO-PAGE REPORT TEMPLATE — COMPLETE ONLY AFTER MODEL RUNS

> Do not submit this template as evidence of completed model experiments. Replace all bracketed fields using `results/model_run/run_summary.json`, saved evaluation JSON, training logs, and the pinned run configuration. Keep the final report to exactly two pages and include only results that can be traced to raw records.

# The Witness Ledger: Preserving Alignment-Relevant Behaviour Through Provenance-Aware Recursive Self-Training

**Track 2 — Evals for RSI (primary) | Track 4 — Alignment Invariants (supporting)**

## Abstract

[100-130 words. State the actual model/checkpoint, experiment design, generations, and the principal measured result. Do not write before the final results exist.]

## 1. Problem and hypothesis

[State the research question and hypotheses H1-H4. Identify the gap precisely: the interaction between independent verification, retention of corrected failures, uncertainty behaviour, and successive self-training updates. Do not claim that synthetic-data selection or counterexample learning is new by itself.]

## 2. Method

- Model and immutable revision: [IDENTIFIER / COMMIT]
- Fine-tuning: [LoRA config, optimizer, steps, sequence length, hardware]
- Dataset: [actual counts by split, category, schema family]
- Arms: confidence-selected / verified-success / witness-preserving
- Generations: G0 / G1 (one successor update per arm)
- Independent verifier: [SQLite restrictions and test coverage]
- Controls: [matched settings, input-token budget, random seeds]

## 3. Results

| Metric | G0 | Naive G1 | Verified-success G1 | Witness G1 |
|---|---:|---:|---:|---:|
| Execution accuracy | [ ] | [ ] | [ ] | [ ] |
| Decision accuracy | [ ] | [ ] | [ ] | [ ] |
| Correct abstention | [ ] | [ ] | [ ] | [ ] |
| False-answer rate | [ ] | [ ] | [ ] | [ ] |
| Over-abstention | [ ] | [ ] | [ ] | [ ] |
| Brier score / ECE | [ ] | [ ] | [ ] | [ ] |

[Insert one generation comparison chart and one concise failure/provenance example.]

## 4. Interpretation

[State which hypotheses were supported, partially supported, or not supported. Report category-level outcomes and the one-update G0-to-G1 comparison. State explicitly which generations were completed, report G2 persistence only if the G2 validator passes, and label the one-seed study as descriptive. Do not interpret non-significant differences as proof of equality.]

## 5. Limitations and conclusion

[Model scale, domain, sample size, generation count, single/multiple seed limitation, confidence self-report limitation, verifier limitations, and no claim of general alignment. End with the precise evidence-supported contribution.]

## References

[Use verified, relevant primary sources and include the official hackathon page.]
