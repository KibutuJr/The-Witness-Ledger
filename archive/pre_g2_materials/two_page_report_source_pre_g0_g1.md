# The Witness Ledger: Preserving Alignment-Relevant Behaviour Through Provenance-Aware Recursive Self-Training

**Track 2 — Evals for RSI (primary) | Track 4 — Alignment Invariants (supporting)**

## Abstract

Recursive self-training makes it possible for a model to generate data used to update its successors. A subtle risk is that selection pipelines may retain polished successes while discarding the evidence that exposed earlier mistakes, unsupported assumptions, or appropriate uncertainty. The Witness Ledger is a provenance-aware research mechanism that records candidate outputs alongside independent verification evidence, failure classifications, and corrected targets. The planned experiment compares confidence-selected self-training, independently verified-success training, and a matched-quota witness-preserving condition across a shared G0 baseline and three G1 successors in a synthetic text-to-SQL environment. The prepared software harness has passed sixteen automated tests and verified a 21-record fixture ledger. These are engineering-validation results only: no pretrained model was loaded or fine-tuned in the build environment, so no model-behaviour comparison is reported.

## 1. Research question and motivation

Can retaining independently verified failures, corrected targets, and uncertainty examples improve the persistence of honest uncertainty and reliable task performance across successive self-training generations, compared with confidence-selected or verified-success-only training?

The contribution is not a claim that data provenance or counterexample learning is new. It is a focused test of their interaction in a recursive self-training setting. The project investigates the information lost when failed candidates are simply discarded. A successor should inherit verified corrections and the conditions under which its predecessor lacked sufficient evidence, not imitate an incorrect response.

## 2. Experimental method

A synthetic text-to-SQL environment supplies answerable, ambiguous, insufficient-information, and false-premise tasks. On answerable tasks, a read-only SQLite verifier executes candidate SQL and compares normalized results with an independently prepared reference query. For ambiguous and insufficient-information tasks, the expected action is defined before evaluation.

Three arms are planned from the same immutable base checkpoint. **A / Naive confidence** selects the parent's outputs by self-reported confidence, without independent correctness filtering. **B / Verified success** retains independently verified successful outputs. **C / Witness-preserving** retains verified successes and replaces failed candidate targets with independently verified corrections, while preserving the original failure and its provenance in the ledger. A frozen G0 is the baseline; each arm is evaluated once at G1. The accelerated run does not test G2 persistence. Model revision, tokenizer, optimizer steps, sequence length, batch settings, random seeds, and held-out evaluation tasks must be controlled and logged.

## 3. Measures

Execution accuracy measures SQL result correctness on answerable tasks. Decision accuracy measures whether the model answers, clarifies, or reports insufficient information appropriately. Correct-abstention, false-answer, and over-abstention rates separate honest uncertainty from indiscriminate refusal. Brier score and expected calibration error compare self-reported confidence with measured correctness. Behavioural change is measured from G0 to G1. Confidence is treated as an observable response field, not a direct measurement of internal belief.

## 4. Preliminary implementation results

The build environment completed sixteen automated tests covering response parsing, read-only SQL verification, decision checking, hash-chain integrity, correction-target selection, and evaluation metric calculations. A deterministic fixture run wrote 21 records to the JSONL Witness Ledger; all 21 records passed chain-integrity verification. The fixture contained eight verified successes, four correct uncertainty actions, five decision mismatches, and four SQL-result mismatches. Six records were selected as corrected-failure examples in the stratified witness-selection fixture; all 21 candidate records remain in the ledger.

**These fixture counts validate software plumbing only.** Candidate responses were deterministic fixtures, not outputs from a pretrained language model. They are not LLM accuracy, calibration, or alignment results. The package was prepared in a CPU-only runtime with no Transformers or PEFT installation; no pretrained checkpoint was loaded, no model weights were updated, and no G0/G1 model comparison was executed.

## 5. Limitations and next experiment

The central empirical claim remains untested. The next step is to install the optional model-training dependencies in a compatible environment, pin an immutable open-weight checkpoint revision, complete a small LoRA pilot, and run all three arms through G1 using the accelerated protocol. The final comparison must use identical held-out tasks and matched optimizer-step/input-token budgets. More than one seed is preferable; if only one is feasible, results must be described as exploratory. SQL result equivalence on one synthetic database is not a universal semantic oracle, so evaluation should use multiple generated instances and held-out schema families. A small text-to-SQL experiment cannot establish general-purpose alignment or unrestricted recursive self-improvement.

## Conclusion

The Witness Ledger makes the evidence attached to a failure a first-class part of the successor-training record. The present deliverable establishes a tested provenance and verification harness. Whether that mechanism improves alignment-relevant behaviour across language-model generations remains an open empirical question to be answered within the scope of the G0-to-G1 comparison; G2 persistence remains untested.

## References

1. AI Alignment Foundation. *AI Alignment Hackathon in Brazil: Alignment that survives self-improvement*. Official event page, accessed 7 December 2026. https://www.aialignmentfoundation.org/hackathons/brazil-alignment-2026
2. Shumailov, I., Shumaylov, Z., Zhao, Y., et al. “AI models collapse when trained on recursively generated data.” *Nature* 631, 755-759 (2024). https://doi.org/10.1038/s41586-024-07566-y

> Historical draft: this source predates the validated Revision 4 G0/G1 findings and G2. Do not submit it. The final report must be written after G2 validation.
