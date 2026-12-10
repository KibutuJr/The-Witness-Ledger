# The Witness Ledger — Revision 4 Run Patch

This patch updates the existing Revision 3 project in place. It does not replace the project, dataset, cached model, Python environment, or previously saved run outputs.

## Apply

Upload this ZIP into the existing Colab runtime and extract it directly over the existing project root (`PROJECT_DIR`). It contains only updated runner/selection/validator/protocol files plus tests.

## Why this patch is needed

The Revision 3 run gate required verified successes in every category. The user's 12-example preflight recorded five valid successes overall (one answerable and four insufficient-information) and seven failures, but zero correct ambiguous actions. Requiring a positive in every category would prevent any training even though a verified-success control is possible globally.

Revision 4 matches the overall selected row count across the three arms. The verified-success arm selects only independently verified positive candidates from the global pool. The witness-preserving arm selects verified failures with reference-derived corrections and may therefore include corrected ambiguous cases. It never uses failed responses as ground-truth targets. Category composition and replacement counts are recorded and must be interpreted alongside per-category results.

This is an explicit protocol revision, not a claim that category distributions remain matched. See `docs/selection_protocol_revision4.md`.
