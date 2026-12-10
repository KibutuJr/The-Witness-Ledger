# The Witness Ledger — research questions, evidence and permissible claims

## Primary empirical question

Does preserving independently verified failures as provenance evidence, while using reference-derived corrections as supervised targets, change successor reliability and uncertainty behaviour compared with confidence-selected and verified-success-only self-training? Does any observed pattern persist through a second successor update?

## What the validated G0-to-G1 run shows

- All three G1 successors scored 6/30 on the held-out Marketplace tasks, compared with 15/30 for G0.
- Confidence-selected and Witness Ledger G1 produced identical scored outcomes on the 30 held-out tasks; the Witness Ledger arm showed no measurable aggregate benefit in this run.
- Verified-success-only G1 had a lower false-answer rate and more correct abstention than the other successors, but SQL execution accuracy fell to 10%.
- Confidence-selected and Witness Ledger G1 reported confidence of 1.0 across the test set, including incorrect responses, and their calibration metrics worsened.

These are mixed and predominantly negative findings for successor reliability. They do not support a claim that the Witness Ledger improved G1.

## What G2 is intended to answer

The G2 continuation tests whether behavioural patterns from G1 persist, worsen or change after a second update. Each G1 arm generates its own candidates; each G2 model is trained from the corresponding G1 adapter and evaluated on the same held-out Marketplace tasks.

G2 has not yet been executed. No G2 finding may be stated until the independent G2 validator passes.

## What the experiment cannot establish

- Statistical significance from one seed and 30 held-out tasks.
- Generalisation to other base models, domains, real databases or distributions.
- Indefinite persistence of alignment invariants or unrestricted recursive self-improvement.
- Internal beliefs from verbalized confidence.
- Physical immutability or writer authentication from hash chaining alone.

## Material confounds and limitations

The G1 arms have the same nominal selected row count and optimizer-step count, but category composition, number of unique task IDs, replacement frequency and target-token counts differ. The train split contains only 15 distinct question wordings. The verifier's clarification and insufficient-information checks do not fully score the semantic quality of every explanatory field. Corrections derive from predefined gold fields/reference SQL and are not independently human-authored.

## Evidence required before a finding is stated

Use the saved raw evaluation rows, metrics, selection manifests, training results, adapter hashes, ledger records, run configuration and validator output. The fixture demo, unit tests, dataset validation, training loss or a completed process message are not evidence that the Witness Ledger improved model behaviour. G2 results must come from the completed G2 output and pass `scripts/validate_g2_continuation.py`.
