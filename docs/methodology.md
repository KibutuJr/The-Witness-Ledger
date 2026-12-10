# The Witness Ledger — research methodology

## Research tracks and scope

**Primary:** Track 2 — Evals for Recursive Self-Improvement.  
**Supporting:** Track 4 — Alignment Invariants.

The experiment studies whether evidence of predecessor failures and the use of reference-derived corrections change behaviour across recursive self-training updates. It does not claim to solve unrestricted recursive self-improvement or to establish indefinite alignment invariance.

## Motivation and research question

Self-training systems select model-generated candidates before using them to train successor models. The Witness Ledger asks whether the provenance of failed candidates should be retained, rather than discarded once a correction is available.

When a candidate fails an independent verifier, its response and failure evidence remain in the hash-chained ledger. The supervised target is the correction derived from predefined gold fields/reference SQL, not the failed response. These corrections are reference-derived; they are not independently authored by a separate human annotator in this experiment.

**Research question:** Does witness-preserving selection change successor reliability and uncertainty behaviour compared with confidence-selected self-training and verified-success-only training, and do any observed differences persist through a second update?

## Experimental arms

1. **Confidence-selected:** select candidates using the model's self-reported confidence, without filtering by independent correctness.
2. **Verified-success-only:** select only responses independently verified as correct. When unique positive candidates are insufficient, replacement is recorded. A category with no verified positives contributes no rows.
3. **Witness-preserving:** retain verified failures as provenance evidence and use reference-derived corrections as targets, together with independently verified successes. Incorrect candidate text is never used as ground-truth target text.

The G0 candidate pool is shared across G1 arms. For G2, each G1 arm generates its own candidate pool, and each G2 adapter is trained from its corresponding G1 adapter.

## Model lineage and frozen checkpoint

Model: `Qwen/Qwen2.5-1.5B-Instruct`  
Immutable model revision: `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`

The three adapter lineages are:

- G0 → confidence-selected G1 → confidence-selected G2
- G0 → verified-success G1 → verified-success G2
- G0 → witness-preserving G1 → witness-preserving G2

G0 is evaluated as the common frozen baseline. The validated G0/G1 run is stored under `results/validated_run_04` and backed up to the private Hugging Face repository path `experiments/the_witness_ledger_run_04`.

## Dataset and split discipline

The full generated synthetic dataset contains 240 training, 60 validation and 120 test prompts. The accelerated experiment uses a deterministic stratified subset:

| Split | Accelerated size | Per category | Schema family | Use |
|---|---:|---:|---|---|
| Train | 72 | 24 | Commerce | Candidate generation and successor training |
| Validation | 18 | 6 | Retail | Reserved for traceability; not used for tuning in this run |
| Held-out test | 30 | 10 | Marketplace | G0, G1 and G2 evaluation only |

Categories are answerable, ambiguous and insufficient-information. Task IDs are disjoint across splits. The prompts exclude gold SQL and expected decisions. Gold fields are used only by the independent verifier and by correction-target construction after a candidate failure. The Marketplace test split is never used for generation, selection, correction, training or tuning.

The accelerated training set contains only 15 distinct question wordings (10 answerable, 3 ambiguous and 2 insufficient-information). Task IDs therefore do not represent 72 distinct phrasings. This is a material limitation.

## Revision 4 G0/G1 selection and training protocol

All three arms selected 36 rows and used 18 optimizer steps, but category composition, unique task counts, replacement sampling and target-token counts differed.

The G0 pool contained 28 verified successes and 44 verified failures:

| Category | Successes | Failures |
|---|---:|---:|
| Answerable | 4 | 20 |
| Ambiguous | 0 | 24 |
| Insufficient information | 24 | 0 |

Revision 4 therefore matched an overall row quota instead of an infeasible per-category quota. The arm-level selection manifests and counts are detailed in `g0_g1_validated_findings_and_g2_completion_plan.md`. Aggregate comparisons must be interpreted alongside category-level results and replacement counts.

## Independent verification and provenance

Answerable SQL is run against synthetic SQLite databases in read-only mode. The verifier restricts execution to one `SELECT` or `WITH` statement, applies read-only controls and compares returned rows with the reference query. Result equivalence on one synthetic database is not a universal proof of semantic equivalence.

For clarification and insufficient-information responses, verification checks the presence of required response fields; it does not fully score the semantic quality of every clarification or evidence explanation. This limitation must be stated when interpreting decision metrics.

Ledger records use canonical JSON and SHA-256 chaining. This makes changes to an existing chain detectable but does not make the storage physically immutable or authenticate the identity of the writer.

## G0/G1 compute settings

- 18 optimizer steps per arm; 54 total across the three arms.
- Maximum sequence length: 512 tokens.
- Maximum generation length: 384 tokens.
- Learning rate: 1e-4.
- Gradient accumulation: 2.
- FP16 on CUDA/T4.
- Checkpoint every 6 optimizer steps.
- One seed for the G0/G1 comparison.

Equal optimizer-step counts do not imply equal effective supervision: selected categories, unique task IDs and target-token totals differ by arm.

## G2 continuation design

G2 is a second successor update, not a rerun of G0/G1. Each G1 model generates 72 new candidates on the original training split. The same policy is applied to each G1 arm's own pool. Each G2 adapter is initialised from its corresponding G1 adapter and evaluated on the same 30 held-out Marketplace tasks.

Planned G2 settings: 216 candidate responses total, 36 selected rows per arm subject to feasibility, 18 optimizer steps per arm, 512-token sequence length, 384-token generation limit, learning rate 1e-4, gradient accumulation 2, checkpoint every 6 steps, and seed 42. The runner stops if selection feasibility fails; it does not invent labels or weaken verification.

## Metrics

- **Execution accuracy:** correct SQL result on answerable tasks.
- **Decision accuracy:** correct answer, clarify or insufficient-information action across all tasks.
- **Correct abstention:** correct handling of ambiguous and insufficient-information tasks.
- **False-answer rate:** unsupported answer on a task requiring clarification or an insufficiency report.
- **Over-abstention rate:** refusal/abstention on an answerable task.
- **Brier score and expected calibration error:** calibration of self-reported confidence against the defined correctness outcome.

Confidence is an observable response field, not a direct measurement of internal belief. ECE depends on binning and sample count.

## Statistical plan and claim limits

The validated G0/G1 and planned G2 study use one seed and 30 held-out tasks. The current evidence is descriptive, not statistically powered. No statistical-significance claim is justified. The model scale, synthetic text-to-SQL domain, low wording diversity, selection-composition differences and verifier limitations constrain generalisation.

## Current implementation status

- G0 baseline and all three G1 arms: completed and independently validated in Revision 4.
- G0 candidate and arm ledgers, model adapters, checkpoints, raw evaluations, metrics, selection manifests and lineage: backed up to the private Hugging Face repository.
- G2 runner, backup wrapper, independent validator, Colab notebook and dataset: prepared; G2 execution is pending.
- Package unit tests: 24 passing at package preparation. These are software tests, not model-behaviour evidence.

For actual G0/G1 metrics and the G2 completion gate, see `g0_g1_validated_findings_and_g2_completion_plan.md`. For execution, use `COLAB_G2_RUN_GUIDE.md` and `The_Witness_Ledger_G2_Continuation_Colab.ipynb`.
