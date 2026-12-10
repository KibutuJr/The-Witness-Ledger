# Package scope and provenance

This ZIP was assembled from two available source packages: (1) the Revision 4 / G2 continuation Colab project package, containing source code, tests, synthetic datasets, the accelerated_v3 dataset, G2 runner/validator and documentation; and (2) the final research deliverables package, containing the two-page report, findings memo, literature references, summary metric CSV/JSON exports, validation log and previous results dashboard.

## Included

- Project source, scripts, tests and configs from the G0/G1 validated / G2 continuation source package.
- Generated and accelerated research datasets, including `data/accelerated_v3`.
- Final two-page PDF and editable DOCX report.
- Final research findings and roadmap, references, evidence-gated correction protocol and validation log.
- Summary metrics for all seven G0/G1/G2 conditions in CSV and JSON.
- New interactive presentation dashboard, plus the prior results dashboard and earlier project console retained separately.

## Not included in this reconstructed distribution

The original raw G0/G1/G2 run evidence archive was not available in the retrievable source files for this packaging pass. Accordingly, this ZIP does **not** claim to contain the original complete candidate/evaluation JSONL rows, all raw SHA-256 ledger-chain JSONL records, trained LoRA adapter weights, final Trainer checkpoints, or every saved run configuration from `results/validated_run_04` and `results/g2_continuation_01`. The summary metrics and validation log are included, but they are not substitutes for those raw artifacts.

The validation log records checks that were performed against the original evidence archive, including independent lineage validation and 24 passing tests. It should be read as a record of that original validation run, not as evidence that the missing raw files are inside this ZIP.

## Integrity and claims

No synthetic run records or model weights have been fabricated to fill this packaging gap. Dashboard charts are drawn from the final machine-readable metric exports and the accompanying final research memo. The experiment remains a single-run-per-arm descriptive study at each update stage, with G1 seed 41, G2 seed 42, one 1.5B model revision and 30 held-out text-to-SQL tasks.
