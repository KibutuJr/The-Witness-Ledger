# Package status — final research presentation

- Project: The Witness Ledger
- Experiment: G0→G1→G2 completed for all three training policies.
- Base model: Qwen/Qwen2.5-1.5B-Instruct at immutable revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`.
- G1 seed: 41; G2 seed: 42; one run per arm at each stage.
- Evaluation: 30 held-out Marketplace tasks per condition.
- All three G2 arms completed 18/18 optimizer steps; 24 automated software tests passed.
- Independent G0/G1/G2 validation, dataset checks, report rendering and dashboard checks are recorded in `deliverables/final/validation/VALIDATION_LOG.txt`.
- Final two-page PDF and editable DOCX are in `deliverables/final/report/`.
- Interactive presentation dashboard: root `index.html` and `dashboard/index.html`.
- Previous results dashboard preserved at `dashboard/legacy/index.html`; original engineering console preserved at `ui/index.html`.

## Research interpretation

The Witness Ledger preserved traceable failures and corrections, but did not improve aggregate successor reliability in this experiment. Witness G2 achieved 10.0% decision accuracy, 30.0% SQL execution accuracy, 0.0% correct abstention and a 100.0% false-answer rate on 20 non-answerable tasks. All successors scored below G0 decision accuracy. The report and research memo contain the full interpretation and limitations.

## Distribution boundary

This package includes the Revision 4/G2-ready source and dataset, final report, final findings memo, metric exports, validation log and dashboard. The original raw G0/G1/G2 run archive containing full candidate/evaluation rows, ledger JSONL chains, adapter weights and Trainer checkpoints is not included in this reconstructed distribution. See `PACKAGE_SCOPE.md`; do not treat the summary metric exports or validation log as substitutes for those raw artifacts.
