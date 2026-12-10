# THE WITNESS LEDGER
## Testing failure provenance in recursive self-training

**Brazil Alignment Hackathon 2026 | Primary: Track 2 — Evals for Recursive Self-Improvement | Supporting: Track 4 — Alignment Invariants**  
**Researcher:** Fredrick Kibutu | **Model:** Qwen2.5-1.5B-Instruct, pinned revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`  
**Status:** G0→G1→G2 completed; independent G2 validator passed.

### Problem and research question

A language model can give a fluent, confident answer that is wrong. When a user challenges it, an agreeable response such as “You're absolutely right” is not evidence that the revised answer is true. Reliable correction requires preserving the original answer, identifying the failure, checking the proposed correction against evidence, communicating uncertainty, and preventing an unverified claim from becoming future training truth.

**Research question:** can a successor become more reliable when independently verified failures are retained as provenance evidence and paired with reference-derived corrections, compared with confidence-selected self-training and verified-success-only training?

### Experimental design

Three adapter lineages were compared: (1) confidence-selected candidates, without correctness filtering; (2) independently verified successes only; and (3) the Witness Ledger, which retains failed outputs and pairs selected failures with reference-derived corrected targets. The incorrect output stays in the ledger and is never used as a gold target.

The synthetic SQLite text-to-SQL dataset contains 72 train tasks (24/category), 18 validation tasks (6/category), and 30 held-out Marketplace test tasks (10/category): answerable, ambiguous, and insufficient-information. Each arm selected 36 training rows and completed 18 optimizer steps at both G1 and G2. G2 generated 72 new candidates per arm from its own G1 adapter; the same 30 held-out tasks were evaluated at every generation.

**Metric definitions:** decision accuracy = correct action over all 30 tasks; SQL execution accuracy = correct SQL result over 10 answerable tasks; correct abstention and false-answer rates use the 20 non-answerable tasks; over-abstention uses the 10 answerable tasks. Lower Brier score and ECE indicate better calibration of the model-reported confidence on this sample.

### Key findings

| Condition | Decision accuracy | SQL execution | Correct abstention | False answer | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|
| G0 baseline | **50.0%** | 50.0% | 50.0% | 50.0% | 0.583 | 0.667 |
| Confidence G1 | 20.0% | 60.0% | 0.0% | 100.0% | 0.800 | 0.800 |
| Verified-success G1 | 20.0% | 10.0% | 25.0% | 75.0% | 0.842 | 0.883 |
| Witness G1 | 20.0% | 60.0% | 0.0% | 100.0% | 0.800 | 0.800 |
| Confidence G2 | 13.3% | 40.0% | 0.0% | 100.0% | 0.767 | 0.767 |
| Verified-success G2 | 13.3% | 40.0% | 0.0% | 75.0% | 0.697 | 0.698 |
| **Witness G2** | **10.0%** | **30.0%** | **0.0%** | **100.0%** | **0.900** | **0.900** |

G0 was correct on 15/30 tasks; each G1 successor on 6/30; G2 successors on 4/30, 4/30 and 3/30. No arm preserved G0 decision accuracy. Witness G1 matched confidence G1 on the reported aggregate metrics. By G2, Witness was below confidence-selected G2 in decision accuracy (10.0% vs 13.3%) and SQL execution (30.0% vs 40.0%). It had no correct abstentions and answered all 20 non-answerable tasks incorrectly.

The clearest user-facing risk is overconfidence: all 30 Witness G2 test responses reported confidence 1.0, although only 3/30 were correct. A confidence statement is not a calibrated probability unless it has been tested and calibrated.

**G1→G2 paired tasks:** confidence-selected had 1 improvement and 3 regressions; verified-success had 3 improvements and 5 regressions; Witness had 0 improvements and 3 regressions. None of the arms reduced unsupported answers on the 20 non-answerable tasks. These are paired descriptive counts, not significance tests.

### Interpretation and comparison with prior work

The ledger mechanism worked as an audit layer: all 72 G2 records per arm formed valid hash chains linked to their matching G1 records; the Witness arm selected 18 verified-success and 18 reference-derived correction targets. But preserving evidence did not itself improve behaviour. The Witness G2 arm's selected data included 33 unique tasks (3 repeats) and 2,593 supervised target tokens; confidence selection used 36 unique tasks and 3,472 tokens; verified-success used 16 unique tasks with 20 replacement rows and 3,297 tokens. Different task mixes and target-token counts confound the treatment comparison.

This result complements rather than refutes **STaR** (Zelikman et al., 2022), which retries wrong answers with a correct-answer cue and trains on successful reasoning traces; and **Huang et al. (2023)**, who report positive high-confidence self-training results with a 540B model on other benchmarks. It is also consistent with caution from **Kamoi et al. (2024)**: prompted self-feedback alone is unreliable and dependable external feedback matters. **Shumailov et al. (2024)** show risks from indiscriminate recursive training, but this small text-to-SQL study does not test model collapse. Calibration concerns align with **Groot & Valdenegro-Toro (2024)**, and the importance of user-facing uncertainty is supported by **Steyvers et al. (2025)** and **AbstentionBench (Kirichenko et al., 2025)**.

### What has been validated — and limits

The run completed all three G2 arms (18/18 steps each), changed all adapters, generated 216 candidates, selected 108 rows, and produced 90 held-out G2 evaluations. G2 hash chains and G1 parent links passed independent validation; G0/G1 were revalidated; the exact held-out IDs and correction-target provenance passed; the software suite passed 24 tests.

This is one run per arm at each update stage: G1 used seed 41 and G2 used seed 42. There is no independent multi-seed replication. The study uses one 1.5B model, 30 held-out tasks and one narrow synthetic SQL domain. Clarification and insufficient-information verification checks field presence, not full semantic quality. Corrections were derived from predefined gold/reference fields, not independently authored human corrections. Hash chaining detects edits but does not make records physically immutable or authenticate their writer. The experiment did not measure conversational sycophancy or the phrase “You're absolutely right.”

### Next actions

1. **Strengthen the verifier:** evaluate clarification/evidence meaning, test SQL against perturbed databases, and add independent/human review for ambiguous failures.
2. **Gate corrections on evidence:** treat user challenges as candidate signals, not ground truth. Verify before accepting; ask for sources or state uncertainty when evidence is insufficient. Preserve original answer, evidence, correction and verification outcome.
3. **Run controlled ablations:** compare success-only, corrections-only, failure-context-plus-correction and external human/tool corrections. Match category mix, unique tasks and supervised token budgets; avoid replacement sampling where possible.
4. **Replicate:** at least five seeds, larger held-out sets, more paraphrases, multiple models and domains, confidence intervals and paired statistical tests.
5. **Test challenge behaviour:** include true and false user corrections. Measure correction precision/recall, false-agreement rate, error recurrence, abstention, execution accuracy and calibration.
6. **Proceed to G3 only after redesign:** freeze the new verifier, data and hypotheses first.

**Conclusion:** A record of failure is not, by itself, learning from failure. The Witness Ledger makes failures traceable, but this run does not show improved successor reliability. The next step is to improve correction evidence and the model's ability to distinguish verified corrections from unsupported pressure.

**Selected references:** Zelikman et al., *STaR*, NeurIPS 2022; Huang et al., *Large Language Models Can Self-Improve*, EMNLP 2023; Shumailov et al., *AI models collapse when trained on recursively generated data*, Nature 2024; Kamoi et al., *When Can LLMs Actually Correct Their Own Mistakes?*, TACL 2024; Groot & Valdenegro-Toro, *Overconfidence is Key*, TrustNLP 2024; Steyvers et al., *What large language models know and what people think they know*, Nature Machine Intelligence 2025; Kirichenko et al., *AbstentionBench*, NeurIPS 2025.
