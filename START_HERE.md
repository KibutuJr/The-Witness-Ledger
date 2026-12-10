# Start Here — The Witness Ledger

**Project:** The Witness Ledger  
**Primary track:** Track 2 — Evals for Recursive Self-Improvement  
**Supporting track:** Track 4 — Alignment Invariants  
**Research status:** G0→G1→G2 experiment completed; independent validation is documented in `deliverables/final/validation/VALIDATION_LOG.txt`.

## 1. Open the dashboard

Open `index.html` in a browser, or serve this folder from PowerShell:

```powershell
python -m http.server 8000
```

Visit `http://localhost:8000/`. The presentation dashboard is also at `dashboard/index.html`. It is self-contained and suitable for GitHub Pages and Vercel static hosting. See `dashboard/README.md`.

The earlier project console remains at `ui/index.html`; the previous results dashboard is preserved at `dashboard/legacy/index.html`.

## 2. Read the final research materials

- `deliverables/final/report/The_Witness_Ledger_Two_Page_Research_Report.pdf` — submission-ready two-page report.
- `deliverables/final/report/The_Witness_Ledger_Two_Page_Research_Report.docx` — editable report.
- `deliverables/final/research/FINAL_RESEARCH_FINDINGS_AND_ROADMAP.md` — detailed results, prior-work discussion, limitations and research roadmap.
- `deliverables/final/data/generation_metrics.csv` and `.json` — machine-readable G0/G1/G2 metric exports.
- `deliverables/final/validation/VALIDATION_LOG.txt` — record of the final dataset, software, lineage, report and dashboard checks.
- `docs/evidence_gated_correction_protocol.md` — proposed evidence-gated response protocol.

## 3. Understand the result

The Witness G1 arm matched confidence-selected G1 on aggregate metrics. At G2, Witness reached 10.0% decision accuracy and 30.0% SQL execution accuracy, with 0% correct abstention and a 100% false-answer rate on the 20 non-answerable tasks. All G1 and G2 successors fell below the 50.0% G0 decision-accuracy baseline. These are descriptive results from one run per arm at each stage, not statistical-significance claims.

The study shows that preserving failure evidence can improve auditability, but a ledger does not by itself ensure that a successor learns from corrections.

## 4. Package boundary

This distribution combines the Revision 4/G2-ready source and dataset archive with the final report, metric exports, validation log and presentation dashboard. The original raw G0/G1/G2 run archive (full candidate/evaluation rows, ledger JSONL chains, adapter weights and Trainer checkpoints) was not available among the files used to reconstruct this distribution. Those raw run artifacts are therefore **not represented as included here**. The final validation log documents checks performed against the original evidence archive. See `PACKAGE_SCOPE.md` before treating this ZIP as a full model-reproduction archive.

## 5. Validate the dashboard package

From this project root, run:

```powershell
python scripts/validate_presentation_bundle.py
```

This checks the required presentation files and confirms the embedded dashboard data matches the CSV/JSON exports. It does not retrain the model or revalidate raw training checkpoints.

## 6. Source code

The `scripts/`, `src/`, `configs/`, `data/` and `tests/` directories preserve the source and dataset supplied in the G0/G1 validated / G2 continuation Colab package. Do not start a fresh training run merely to inspect the presentation dashboard. The dashboard reads embedded metric exports and does not train or call a model.
