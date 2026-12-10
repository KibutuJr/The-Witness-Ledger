# The Witness Ledger — G2 Continuation Protocol

## Purpose

This continuation extends the already validated G0-to-G1 experiment by one additional recursive update. It does **not** rerun G0 or G1 and does not overwrite their artifacts.

For each arm, the corresponding saved G1 adapter becomes the parent model for G2:

- `naive_confidence/G1/adapter` → `naive_confidence/G2/adapter`
- `verified_success/G1/adapter` → `verified_success/G2/adapter`
- `witness_ledger/G1/adapter` → `witness_ledger/G2/adapter`

The G2 model generates new candidate responses on the original 72-task training split. Those candidates are independently checked by the existing verifier and recorded in a new G2 hash-chained ledger. Each G2 record links to the G1 record for the same training task.

## Selection conditions

The G1 selection protocols are reapplied to each arm's own G2 candidate pool:

1. **Confidence-selected:** select the 36 highest-confidence G2 candidates, without filtering by independent correctness.
2. **Verified-success:** select 36 examples from the global pool of G2 candidates that pass independent verification. Sampling with replacement is recorded if the unique positive pool is smaller than the quota.
3. **Witness-preserving:** select 18 independently verified failures and use reference-derived corrected targets, plus 18 independently verified successes. The incorrect G2 candidate remains in the ledger and is never used as the correction target.

All three G2 pools are generated before any G2 training begins. The runner checks that the verified-success arm has at least one independently verified success and that the Witness Ledger pool contains at least one verified success and one verified failure. If these conditions are not met, the run stops before G2 training rather than silently changing the policy.

The total row quota is matched; category composition, duplicate sampling and supervised target-token counts can differ. These must be reported and considered when interpreting the results.

## Training and evaluation

- Base checkpoint and immutable revision are unchanged from G0/G1.
- Each G2 LoRA update is initialized from its own arm's G1 adapter, not from the unadapted base checkpoint.
- Training data is restricted to the original 72 training tasks.
- The 30 Marketplace test tasks remain evaluation-only and are reused unchanged for paired G0/G1/G2 comparisons.
- The default G2 budget matches G1: 18 optimizer steps, sequence length 512, gradient accumulation 2, checkpoint every 6 steps, one epoch budget, and the same learning rate.
- The random training seed is shared across G2 arms for a controlled comparison.

## Output and provenance

G2 artifacts are written to `results/g2_continuation_01/`. The G1 parent directory remains read-only. The runner records:

- G1 parent adapter file hash;
- G1 ledger record hash for each task;
- G2 candidate response and independent verification;
- G2 selection source and target hash;
- G2 adapter before/after trainable-weight hashes;
- G2 optimizer-step count and Trainer checkpoints;
- G2 evaluation rows and recomputed metrics;
- G1-to-G2 lineage edges;
- G0/G1/G2 aggregate, per-category and paired-task comparisons.

The private Hugging Face backup path is `experiments/the_witness_ledger_g2_continuation_01`. Periodic uploads omit transient Trainer checkpoint directories to avoid racing checkpoint cleanup; the final upload, after the process exits, includes the completed checkpoints.

## Interpretation limits

A completed G2 run would extend the empirical comparison to two successive updates. It would still be a one-seed study on 30 held-out tasks. It would not establish statistical significance, indefinite alignment invariance, or generalisation beyond the synthetic text-to-SQL setting. G2 results must be compared with G0 and G1 and interpreted with selection-composition and target-token differences in view.
