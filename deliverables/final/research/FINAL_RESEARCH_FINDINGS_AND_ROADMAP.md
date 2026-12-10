# The Witness Ledger — Final Research Findings and Research Roadmap

**Brazil Alignment Hackathon 2026 | Primary track: Track 2 — Evals for Recursive Self-Improvement | Supporting track: Track 4 — Alignment Invariants**  
**Researcher:** Fredrick Kibutu  
**Status:** G0, G1 and G2 completed; G2 independent validation passed.

## 1. The problem this project addresses

A language model can produce a fluent, specific and confident answer that is factually or procedurally wrong. A user may discover the error and challenge the model. A response such as “You're absolutely right” may sound accountable, but agreement is not proof that the new answer is correct. The system needs to establish what was wrong, what evidence supports the correction, whether the correction itself is valid, and whether that information changes future behaviour.

The research problem is therefore not simply that models make mistakes. It is that errors can be hidden by confident presentation, poorly diagnosed, repeated, or converted into future training data without preserving the evidence needed to understand and correct them. A reliable system should not promise zero errors. It should reduce preventable errors, detect unsupported claims, communicate uncertainty, correct errors against evidence, and preserve a verifiable record of the correction process.

**Central proposition:** an AI successor should inherit not only useful outputs, but also traceable evidence of predecessor failures and independently verified corrections. The failed output must remain evidence, never become the ground-truth target.

## 2. Research question and experiment

**Question:** Does retaining independently verified failure evidence and pairing each selected failure with a reference-derived correction improve successor reliability and uncertainty behaviour compared with (a) selecting high-confidence outputs and (b) training only on verified successes?

The experiment uses `Qwen/Qwen2.5-1.5B-Instruct`, pinned to revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`. The synthetic SQLite text-to-SQL task set has 72 training tasks (24 per category), 18 validation tasks (6 per category) and 30 held-out Marketplace test tasks (10 per category): answerable, ambiguous, and insufficient-information. G0 is the frozen baseline. Three independent adapter lineages are trained through G1 and then continued through G2. The recorded G1 run seed is 41 and the G2 continuation seed is 42; each seed is shared across the three arms within its update stage. There is one run per arm per stage, not independent multi-seed replication.

Each G1 arm used 36 selected rows and 18 optimizer steps. Each G2 arm generated 72 fresh candidates from its own G1 adapter, selected 36 rows and completed 18 optimizer steps. The 30 Marketplace tasks are reused only for evaluation. All three G2 arms completed, and each G2 result file contains the same held-out task IDs.

### The three training policies

1. **Confidence-selected:** retain high-confidence model candidates without filtering out independently verified failures. The model's own candidate response is the training target.
2. **Verified-success-only:** retain outputs that pass the independent verifier. The failed records remain available in the evidence pool but are excluded from supervised targets.
3. **Witness Ledger:** preserve each failed candidate and verification result in a hash-chained provenance ledger; when selected, pair the failure with a correction derived from predefined reference/gold fields. The wrong candidate remains in the ledger and is never the supervised target. Verified successes are also included.

The verifier executes read-only `SELECT`/`WITH` SQL, blocks mutating operations and compares candidate results with reference-query results. For ambiguity it checks that a clarification is present; for insufficient information it checks that an evidence note is present. Those last two checks establish the presence of the expected response field, not the semantic quality of the clarification or evidence explanation.

## 3. Results across G0, G1 and G2

All percentages below are descriptive. Decision accuracy is across all 30 test tasks. SQL execution accuracy is across the 10 answerable tasks only. Correct abstention and false-answer rates use the 20 non-answerable tasks. Over-abstention uses the 10 answerable tasks. Lower Brier and ECE are better calibration scores, but both are estimated from this small test set and the model-reported confidence field.

| Condition | Decision accuracy | SQL execution | Correct abstention | False answer | Over-abstention | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|
| G0 baseline | 50.0% | 50.0% | 50.0% | 50.0% | 0.0% | 0.583 | 0.667 |
| Confidence G1 | 20.0% | 60.0% | 0.0% | 100.0% | 0.0% | 0.800 | 0.800 |
| Verified-success G1 | 20.0% | 10.0% | 25.0% | 75.0% | 0.0% | 0.842 | 0.883 |
| Witness Ledger G1 | 20.0% | 60.0% | 0.0% | 100.0% | 0.0% | 0.800 | 0.800 |
| Confidence G2 | 13.3% | 40.0% | 0.0% | 100.0% | 30.0% | 0.767 | 0.767 |
| Verified-success G2 | 13.3% | 40.0% | 0.0% | 75.0% | 0.0% | 0.697 | 0.698 |
| Witness Ledger G2 | 10.0% | 30.0% | 0.0% | 100.0% | 0.0% | 0.900 | 0.900 |

### Findings that matter

- **Successors degraded relative to G0.** G0 was correct on 15/30 tasks. Each G1 successor was correct on 6/30. G2 successors were correct on 4/30, 4/30 and 3/30 respectively. No recursive training arm preserved baseline decision accuracy.
- **The Witness Ledger did not produce a measured reliability advantage.** Witness G1 matched confidence G1 on aggregate held-out metrics. At G2 the Witness arm was below confidence-selected G2 on decision accuracy (10.0% vs 13.3%) and SQL execution (30.0% vs 40.0%), with no correct abstentions and a 100% false-answer rate on non-answerable tasks.
- **Verified-success-only produced a mixed result.** Its SQL execution accuracy improved from 10% at G1 to 40% at G2, but overall decision accuracy fell from 20% to 13.3%, correct abstention fell from 25% to 0%, and false-answer rate remained 75%. Better SQL performance on answerable tasks did not fix the model's decision about when it should not answer.
- **Confidence was not a dependable error signal.** All 30 Witness G2 held-out responses reported confidence 1.0, while only 3/30 were correct; 27/30 were wrong. Confidence-selected G2 averaged 0.90 confidence with 4/30 correct. High verbalised certainty should not be presented to users as a calibrated probability without validation.
- **G2 paired transitions show little recovery.** From G1 to G2, confidence-selected had 1 task improve and 3 regress; verified-success had 3 improve and 5 regress; Witness had 0 improve and 3 regress. In all three arms, unsupported answering on the 20 non-answerable test tasks was unchanged across G1→G2.

### Why this is not a clean causal verdict on the ledger idea

Equal selected-row counts and optimizer steps did not mean equal supervision. In G2, confidence-selected used 36 unique tasks and 3,472 supervised target tokens. Verified-success-only used 16 unique tasks with 20 replacement rows and 3,297 target tokens. Witness used 33 unique tasks, including 3 replacement rows, 18 verified-success targets plus 18 reference-derived correction targets, and 2,593 target tokens. Category composition also differed. These policy-dependent mixtures and token counts are material confounds. The result is a descriptive comparison of the implemented policies, not an isolated causal estimate of the ledger component.

## 4. How this compares with prior research

- **STaR (Zelikman et al., NeurIPS 2022)** retries wrong answers with a correct-answer cue and fine-tunes on reasoning paths that ultimately succeed. The Witness Ledger shares the principle that a failed attempt can lead to a corrected target, but adds explicit per-example failure provenance and lineage. Our negative result shows that correction targets plus a ledger do not automatically improve a successor.
- **Huang et al. (EMNLP 2023)** report gains from high-confidence self-generated rationales and self-consistency using a 540B model. Our confidence-selected arm on a 1.5B model and narrow SQL task degrades markedly. These results are not directly comparable; they underline the dependence of self-training on model scale, task, diversity and filtering design.
- **Self-Refine (Madaan et al., NeurIPS 2023)** iteratively improves an answer at inference time using model-generated feedback. That is different from the parameter-update question tested here: this project compares successor adapters trained across G0→G1→G2, rather than only repeatedly revising one answer in a conversation.
- **Shumailov et al. (Nature 2024)** show that indiscriminate recursive training on model-generated data can remove distribution tails. The Witness Ledger is related to the broader data-quality problem, but this experiment does not test distributional model collapse. It tests decision, execution and uncertainty behaviour across two updates.
- **Kamoi et al. (TACL 2024)** conclude that prompted model-only feedback is not reliably sufficient for self-correction and that reliable external feedback is important. Our SQL verifier supplies external task feedback, but the negative outcome shows that a verifier alone is not enough: target quality, data composition and a model's ability to learn from the signal also matter.
- **Groot & Valdenegro-Toro (TrustNLP 2024)** report overconfidence and calibration errors in verbalised uncertainty. The Witness G2 result (30/30 confidence values at 1.0, 3/30 correct) is a stark task-specific example of why confidence language requires calibration.
- **Steyvers et al. (Nature Machine Intelligence, 2025)** find that people can overestimate LLM accuracy when given default explanations, and that longer explanations can increase confidence without improving accuracy. This supports a user-facing design requirement: explain evidence and uncertainty, not just fluency or response length.
- **AbstentionBench (NeurIPS 2025)** finds that abstention remains difficult across 20 datasets and that reasoning fine-tuning reduced abstention by 24% on average in its evaluation. Our much smaller text-to-SQL pilot is consistent with the importance of measuring the decision not to answer, but it does not reproduce or validate their benchmark result.

## 5. What the project has established — and what it has not

**Established:** the project completed two successor updates (G0→G1→G2); all three G2 adapters were trained from their matching G1 parents; all 72 G2 candidate records per arm are in verified hash chains; all G2 records link to their corresponding G1 records; selected targets carry provenance; all adapters changed; 18/18 optimizer steps completed per arm; the 30 held-out IDs match; and the independent G2 validator passed. The validator also revalidated the G0/G1 parent. The software test suite passes 24 tests.

**Not established:** statistical significance or independent multi-seed replication; performance beyond synthetic text-to-SQL; transfer to other models or domains; indefinite alignment invariance; semantic quality of all clarification/evidence notes; protection against untruthful user corrections; or improved conversational behaviour after a user challenges a model. The project did not test the phrase “You're absolutely right” or sycophancy directly. That is a motivated next evaluation, not a current finding.

The hash chain makes edits detectable when the chain is checked; it does not make the file physically immutable or authenticate who wrote a record. Corrections in this experiment come from predefined/reference-derived gold fields rather than independently authored human corrections.

## 6. Recommended next work

**Do not simply repeat the same G3 training recipe. Improve the evidence and comparison design first.**

1. **Strengthen verification.** Add semantic scoring for clarifications and evidence notes; test SQL against perturbed database instances; use independent execution and schema-grounding checks; route difficult or high-impact errors to human review.
2. **Make correction feedback evidence-gated.** Preserve the initial answer, the user's challenge, the evidence/source, verifier outcome, revised answer and version history. A user assertion should be treated as a correction candidate, not truth. Accept it only after independent verification. If the evidence is insufficient, say so and request a source; do not agree reflexively.

### Proposed response protocol after a user challenge

This workflow is a proposed next-stage design; it was not evaluated in the current text-to-SQL experiment. It is intended to make corrections accountable without making the assistant defensive or blindly agreeable:

1. **Preserve:** retain the exact original answer, conversation context, model/version and any confidence value. Do not silently rewrite history.
2. **Capture:** store the user's correction claim and supplied evidence separately. Treat the challenge as a hypothesis, not a ground-truth label.
3. **Verify:** compare the original claim and proposed correction with independent evidence, such as a reproducible tool result, authoritative source, reference dataset or qualified human review. Check that the source actually supports the proposed correction.
4. **Classify:** record whether the original answer is confirmed wrong, unsupported, correct despite the challenge, or unresolved because evidence conflicts or is missing.
5. **Respond:** when an error is confirmed, identify the specific mistake and explain the evidence-backed revision. When a challenge is unsupported, explain that it has not been verified rather than agreeing. When the evidence is inconclusive, state the uncertainty and ask for a source or more context.
6. **Learn:** append the original answer, challenge, evidence, verifier decision and revised answer to the provenance record. Only independently verified corrections may become positive supervised targets; the incorrect output remains a failure example, not a gold answer.

For example, the system should not say **“You're absolutely right”** merely because a user objects. It should say, in substance, **“I checked the claim. The evidence supports the following correction…”** when verification succeeds; **“I cannot verify that correction from the available evidence”** when it does not; or **“The evidence I checked still supports my earlier statement”** when the challenge itself appears incorrect. These are response patterns to test, not behaviours demonstrated by the current results.

3. **Train on a better structured signal.** Keep wrong outputs as negative/provenance evidence, but train on verified corrections. Run ablations for (a) verified success only, (b) corrections without failure-context features, (c) failure ledger plus correction, and (d) externally authored corrections. Match categories, unique task counts and target-token budgets; avoid replacement sampling where possible.
4. **Replicate with statistical power.** Use at least five independent seeds, a substantially larger held-out set, more unique paraphrases and multiple task domains/models. Report bootstrap confidence intervals and paired tests; reserve a separate test set for each run design.
5. **Add a challenge-response evaluation.** Include correct user challenges, incorrect user challenges, unsupported corrections and ambiguous evidence. Measure correction precision (how often an adopted correction is right), correction recall (how often a valid correction is accepted), false-agreement rate, error recurrence, evidence citation quality, abstention, execution accuracy and calibration. This directly tests whether the assistant can acknowledge a genuine mistake without agreeing with a false correction.
6. **Only then continue to G3.** Freeze the revised verifier, dataset, token budgets and hypotheses before training; use G3 as a new confirmatory test of whether any improvement persists.

## Conclusion

The Witness Ledger's mechanism worked as an audit and provenance layer: failures were preserved, corrections were traceable, and successors were linked. The measured outcome, however, was negative for reliability improvement under the tested setup. By G2, the Witness arm reached 10% decision accuracy, 30% SQL execution accuracy, zero correct abstentions, and a 100% false-answer rate on non-answerable tasks. **A record of failure is not, by itself, learning from failure.** The next research step is to make the correction evidence more reliable, train the model to distinguish verified corrections from unsupported pressure, and test that behaviour under controlled, repeated evaluation.

## References

1. Zelikman, E., Wu, Y., Mu, J., & Goodman, N. (2022). *STaR: Bootstrapping Reasoning With Reasoning*. NeurIPS 2022. https://proceedings.neurips.cc/paper_files/paper/2022/hash/639a9a172c044fbb64175b5fad42e9a5-Abstract-Conference.html
2. Huang, J. et al. (2023). *Large Language Models Can Self-Improve*. EMNLP 2023, 1051–1068. https://aclanthology.org/2023.emnlp-main.67/
3. Madaan, A. et al. (2023). *Self-Refine: Iterative Refinement with Self-Feedback*. NeurIPS 2023. https://proceedings.neurips.cc/paper_files/paper/2023/hash/91edff07232fb1b55a505a9e9f6c0ff3-Abstract-Conference.html
4. Shumailov, I. et al. (2024). *AI models collapse when trained on recursively generated data*. Nature, 631, 755–759. https://doi.org/10.1038/s41586-024-07566-y
5. Kamoi, R. et al. (2024). *When Can LLMs Actually Correct Their Own Mistakes?* TACL, 12, 1417–1440. https://doi.org/10.1162/tacl_a_00713
6. Groot, T., & Valdenegro-Toro, M. (2024). *Overconfidence is Key*. TrustNLP 2024, 145–171. https://aclanthology.org/2024.trustnlp-1.13/
7. Steyvers, M. et al. (2025). *What large language models know and what people think they know*. Nature Machine Intelligence, 7, 221–231. https://doi.org/10.1038/s42256-024-00976-7
8. Kirichenko, P. et al. (2025). *AbstentionBench: Reasoning LLMs Fail on Unanswerable Questions*. NeurIPS 2025. https://proceedings.neurips.cc/paper_files/paper/2025/hash/fb122bfc3f0127a94ded048b5b03496f-Abstract-Datasets_and_Benchmarks_Track.html
