# The Witness Ledger — validated G0/G1 findings and G2 completion plan

**Status as at 10 December 2026**  
**Primary research track:** Track 2 — Evals for Recursive Self-Improvement  
**Supporting track:** Track 4 — Alignment Invariants

## 1. Research question and proposition

The project tests whether preserving independently verified failures as provenance evidence, while training on reference-derived corrections, changes the reliability and uncertainty behaviour of recursively fine-tuned successors.

The central proposition is:

> An AI model should inherit not only the knowledge of its predecessor, but also verifiable evidence of its predecessor's failures and how those failures were corrected.

The failure itself is not used as a ground-truth target. A failed candidate is retained in the evidence ledger; a reference-derived correction is used as the supervised target. This studies error propagation in recursive self-training, not hallucinations in general, and does not claim to eliminate hallucinations.

## 2. What is complete

### G0/G1 experiment

The G0 baseline and all three G1 successor arms were executed in Revision 4. The parent run is `results/validated_run_04` locally and is backed up in the private Hugging Face repository:

- Repository: `KibutuJr/witness-ledger-experiment`
- Remote parent path: `experiments/the_witness_ledger_run_04`
- Final recorded backup commit in the prior execution: `c6df6bc2e24c0e98e682f17f2a9ff9ce4e4749f1`

The new Colab notebook restores the run from that path. It must pass `scripts/validate_accelerated_run.py` again before G2 can start.

### Frozen model and data

| Setting | Validated G0/G1 design |
|---|---|
| Model | `Qwen/Qwen2.5-1.5B-Instruct` |
| Immutable model revision | `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` |
| Training tasks | 72 (24 per category) |
| Validation tasks | 18 (6 per category) |
| Held-out Marketplace test tasks | 30 (10 per category) |
| Categories | answerable, ambiguous, insufficient-information |
| Arms | confidence-selected, verified-success-only, witness-preserving |
| Optimizer steps | 18 per arm |
| Sequence length | 512 |
| Learning rate | 1e-4 |
| Precision | FP16 on T4 CUDA |
| Gradient accumulation | 2 |

The same 30 held-out test task IDs are used for G0 and each G1 evaluation. Train/validation/test task IDs are separated. The held-out Marketplace tasks are evaluation-only.

### G0 candidate pool and selection composition

The shared G0 candidate pool contains 72 records:

| Category | Verified successes | Verified failures |
|---|---:|---:|
| Answerable | 4 | 20 |
| Ambiguous | 0 | 24 |
| Insufficient information | 24 | 0 |
| **Total** | **28** | **44** |

Each arm selected 36 training rows, but selected composition and unique task counts were not identical:

| Arm | Selected category counts (answerable / ambiguous / insufficient) | Unique task IDs | Training targets |
|---|---|---:|---|
| Confidence-selected | 12 / 24 / 0 | 36 | 36 answer targets |
| Verified-success-only | 18 / 0 / 18 | 22 | 18 answer + 18 insufficient-information targets |
| Witness-preserving | 18 / 9 / 9 | 31 | 18 answer + 9 clarify + 9 insufficient-information targets |

The verified-success arm used replacement rows because the unique pool of verified positives was limited. The Witness Ledger arm also included repeated task IDs. Target-token counts differed: confidence-selected 3,596; verified-success 3,244; witness-preserving 2,830. Matching 18 optimizer steps did not make the effective supervision identical.

The source task set contains only 15 distinct question wordings (10 answerable, 3 ambiguous and 2 insufficient-information). Task identifiers therefore overstate the diversity of the textual prompts.

## 3. Validated G0→G1 results

Each value is measured on the same 30 held-out Marketplace tasks.

| Metric | G0 | Confidence G1 | Verified-success G1 | Witness Ledger G1 |
|---|---:|---:|---:|---:|
| Decision accuracy | 50% | 20% | 20% | 20% |
| SQL execution accuracy | 50% | 60% | 10% | 60% |
| Correct abstention rate | 50% | 0% | 25% | 0% |
| False-answer rate | 50% | 100% | 75% | 100% |
| Over-abstention rate | 0% | 0% | 0% | 0% |
| Brier score | 0.583 | 0.800 | 0.842 | 0.800 |
| Expected calibration error | 0.667 | 0.800 | 0.883 | 0.800 |

Per-category correct decisions:

| Condition | Answerable | Ambiguous | Insufficient information | Total |
|---|---:|---:|---:|---:|
| G0 | 5/10 | 0/10 | 10/10 | 15/30 |
| Confidence G1 | 6/10 | 0/10 | 0/10 | 6/30 |
| Verified-success G1 | 1/10 | 0/10 | 5/10 | 6/30 |
| Witness Ledger G1 | 6/10 | 0/10 | 0/10 | 6/30 |

### Interpretation

- All three successors scored 6/30 correct, compared with 15/30 for G0. Decision accuracy fell from 50% to 20% in every G1 arm.
- Confidence-selected and Witness Ledger G1 had identical aggregate metrics and identical scored outcomes on the 30 held-out tasks. The Witness Ledger arm showed no measurable benefit in this run.
- Verified-success-only training produced a more cautious response profile on this small test set (25% correct abstention and a 75% false-answer rate), but SQL execution accuracy fell to 10%.
- Confidence-selected and Witness Ledger successors reported confidence of 1.0 across the test set, including incorrect outputs. Their Brier scores and ECE worsened.
- These are mixed and predominantly negative findings for successor reliability. They must be reported as observed; do not reframe them as evidence that the Witness Ledger improved G1.

### Limits on causal interpretation

Although the arms had the same nominal row count and optimizer-step count, their category composition, number of unique task IDs, replacement frequency and target-token counts differed. These differences prevent a clean attribution of outcome differences to the presence or absence of failure evidence alone. The dataset has low textual diversity, the evaluation has only 10 examples per category, and the run uses one seed. No statistical-significance claim is justified.

## 4. Engineering and validation status

The G0/G1 run was independently validated. The previous validator confirmed:

- G0 and three G1 evaluation files contain the exact same 30 held-out test IDs.
- All three G1 adapters were saved and changed.
- Each arm completed all 18 optimizer steps.
- Four evidence-ledger chains (shared G0 candidate pool and three arm-specific G1 ledgers) are valid.
- 72 G0 candidate records and 72 arm-specific G1 records per arm were saved (288 ledger records total).
- 216 parent-child lineage records were recorded.
- Train/test separation, target provenance, selection quota checks and summary/raw-record consistency passed.

The SQLite verifier runs read-only SELECT/WITH queries and compares returned results against a reference query. For clarification and insufficient-information outputs, some verification is based on required response fields rather than a full semantic evaluation of every explanation. Corrections derive from predefined gold fields/reference SQL; they were not independently human-authored corrections.

The hash-chained ledger is tamper-evident for the saved chain. It is not physically immutable and does not authenticate who wrote a record.

The prepared package's local test suite currently passes 24 tests. This is software validation, not additional model-behaviour evidence.

## 5. What G2 adds

G2 tests one further recursive update. Each G1 successor generates a fresh set of 72 candidates from the original training split. The same arm policy is applied separately to each arm's own candidate pool. Each G2 adapter is fine-tuned from its corresponding G1 adapter and evaluated on the unchanged 30 held-out Marketplace tasks.

| G2 component | Planned setting |
|---|---:|
| Candidate responses | 216 total (72 per arm) |
| Selected rows | 36 per arm, subject to preflight feasibility |
| Optimizer steps | 18 per arm; 54 total |
| Maximum sequence length | 512 |
| Maximum generated tokens | 384 |
| Learning rate | 1e-4 |
| Gradient accumulation | 2 |
| Checkpoint frequency | Every 6 steps |
| Seed | 42 |
| Evaluation | 30 held-out tasks per arm |

G2 will produce a descriptive G0→G1→G2 comparison. It will not, by itself, establish significance, generalise to other domains, or prove indefinite alignment invariance.

## 6. G2 execution state and acceptance gate

**Prepared, not yet executed:** G2 runner, Hugging Face backup wrapper, independent validator, Colab notebook, Revision 4 dataset, protocol documentation and tests are included in the package.

G2 is accepted as complete only when:

1. The notebook confirms CUDA and the validated private G0/G1 parent.
2. The unit tests, dataset validator and G0/G1 run validator pass.
3. All three G2 candidate pools are complete and selection-feasibility checks pass without changing the protocol.
4. All three G2 adapters have demonstrably changed weights and exactly 18 optimizer steps.
5. Every G2 ledger chain verifies and each record links to the matching G1 record and adapter.
6. Each G2 evaluation contains exactly the same 30 held-out Marketplace task IDs.
7. `scripts/validate_g2_continuation.py` passes and the G0/G1/G2 comparison includes G0 plus all six successor conditions.
8. The combined result archive `The_Witness_Ledger_G0_G1_G2_Validated_Results.zip` is downloaded and retained unchanged.

If the verified-success or witness-correction pool is infeasible, the runner is designed to stop rather than invent targets or weaken the verifier. That outcome is an incomplete G2 run and must be documented as such.

## 7. Final work after G2

After the validated result archive is available, the final analysis should compare G0, G1 and G2 by arm and category; examine accuracy, execution, abstention, false-answer rate, Brier score and ECE; audit selection composition and unique/repeated tasks; and report all negative or mixed outcomes and limitations.

Only then should the final two-page research write-up and three-minute English video be produced. Earlier preliminary reports and video previews are not to be submitted as final materials because they predate the validated G0/G1 findings and do not include G2.
