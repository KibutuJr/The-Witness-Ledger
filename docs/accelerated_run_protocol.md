# The Witness Ledger — validated Revision 4 G0-to-G1 protocol

## Research question

After one self-training update, does witness-preserving selection change a successor model's task reliability and uncertainty behaviour relative to confidence-selected self-training and verified-success-only training?

The G0 baseline and the three G1 arms have already been executed and independently validated in Revision 4. This protocol describes that completed run. The continuation to G2 is specified separately in `g2_continuation_protocol.md`.

## Model and dataset

- Model: `Qwen/Qwen2.5-1.5B-Instruct`.
- Immutable revision: `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`.
- Training split: 72 synthetic text-to-SQL tasks (24 per category; commerce schema).
- Validation split: 18 tasks (6 per category; retail schema).
- Held-out test split: 30 tasks (10 per category; Marketplace schema).
- Categories: answerable, ambiguous and insufficient-information.
- Task IDs are disjoint across the three splits. The held-out Marketplace set is evaluation-only.

## Three comparison arms

1. **Confidence-selected:** select the 36 highest-confidence candidates from the shared G0 pool, without correctness filtering.
2. **Verified-success-only:** select 36 rows from the global pool of independently verified successes. Replacement is recorded where unique positives are insufficient; categories with no verified positives contribute zero rows.
3. **Witness-preserving:** select a matched overall quota containing verified successes and failures with reference-derived corrections. Failed responses remain in the ledger and are never used as target text.

The total row quota was matched at 36 per arm. Category composition, unique task counts, replacement counts and target-token counts were not matched and must be considered when interpreting aggregate differences.

## Compute settings

| Setting | Revision 4 value |
|---|---:|
| Optimizer steps per arm | 18 |
| Total optimizer steps | 54 |
| Sequence length | 512 |
| Maximum generated tokens | 384 |
| Learning rate | 1e-4 |
| Gradient accumulation | 2 |
| Precision | FP16 on CUDA/T4 |
| Checkpoint frequency | Every 6 optimizer steps |
| Seed | 42 |

JSON-constrained generation is used through LM Format Enforcer. The Transformers integration compatibility shim is included in the Colab notebook. The G0 candidate pool is shared across all arms to avoid redundant generation and to preserve common candidate provenance.

## Verified G0 pool composition

| Category | Verified successes | Verified failures |
|---|---:|---:|
| Answerable | 4 | 20 |
| Ambiguous | 0 | 24 |
| Insufficient information | 24 | 0 |
| **Total** | **28** | **44** |

The resulting G1 selection composition is documented in `g0_g1_validated_findings_and_g2_completion_plan.md` and in the run's selection manifests. In particular, the category distribution differs by arm.

## Measurements

All reported metrics are recomputed from saved raw evaluation rows:

- SQL execution accuracy on answerable tasks.
- Decision accuracy across answer, clarify and insufficient-information actions.
- Correct abstention rate and false-answer rate.
- Over-abstention rate.
- Brier score and expected calibration error for model-reported confidence.
- Per-category and paired-task comparisons.

Confidence is an observable response field, not a direct measurement of internal belief. ECE depends on binning and sample count.

## Completion and validation record

The validated G0/G1 run contains the G0 baseline, three G1 adapters, evaluation rows, metrics, training results, candidate and arm ledgers, selection manifests, lineage edges, environment information and run configuration. The independent validator confirmed the held-out test IDs, model/adapter artifacts, optimizer steps, ledger chains, lineage, target provenance and consolidated metrics.

The current Colab continuation restores the validated parent from the private Hugging Face path `experiments/the_witness_ledger_run_04` in repository `KibutuJr/witness-ledger-experiment`. G1 is read-only during G2.

## Limitations

The study has one seed, 30 held-out tasks and low wording diversity (15 distinct question wordings). The arms differ in category composition, repetition and target-token volume. These factors limit causal attribution and statistical inference. Findings apply to this synthetic text-to-SQL setting and do not establish broad reliability or persistent alignment invariants.
