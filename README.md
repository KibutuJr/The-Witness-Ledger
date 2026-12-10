# The Witness Ledger

**Testing failure provenance in recursive self-training**

Brazil Alignment Hackathon 2026 · **Primary Track 2 — Evals for Recursive Self-Improvement** · Supporting Track 4 — Alignment Invariants.

The Witness Ledger studies whether successors become more reliable when verified predecessor failures are preserved as provenance and paired with reference-derived corrections. The failed answer remains evidence; it is never used as the correction target.

## Final experimental result

The experiment completed two successor updates (G0→G1→G2) using `Qwen/Qwen2.5-1.5B-Instruct`, pinned to revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`. The test set contains 30 held-out synthetic Marketplace text-to-SQL tasks.

| Condition | Decision accuracy | SQL execution | Correct abstention | False-answer rate |
|---|---:|---:|---:|---:|
| G0 baseline | 50.0% | 50.0% | 50.0% | 50.0% |
| Confidence G1 | 20.0% | 60.0% | 0.0% | 100.0% |
| Verified-success G1 | 20.0% | 10.0% | 25.0% | 75.0% |
| Witness G1 | 20.0% | 60.0% | 0.0% | 100.0% |
| Confidence G2 | 13.3% | 40.0% | 0.0% | 100.0% |
| Verified-success G2 | 13.3% | 40.0% | 0.0% | 75.0% |
| Witness G2 | 10.0% | 30.0% | 0.0% | 100.0% |

**Conclusion:** the ledger preserved traceable failures and corrections, but did not improve aggregate successor reliability in this experiment. All successors fell below G0 decision accuracy. The results are descriptive: one run per arm per update stage (G1 seed 41; G2 seed 42), one 1.5B model and 30 held-out tasks. They do not establish statistical significance, broad-domain performance, or alignment invariance.

## Open the dashboard

The root `index.html` is the interactive presentation dashboard. It also lives at `dashboard/index.html` and `deliverables/final/dashboard/index.html`. It uses embedded data, custom SVG charts and vanilla JavaScript; there are no external libraries or runtime dependencies.

Run locally with `python -m http.server 8000`, then open `http://localhost:8000/`. For GitHub Pages publish the repository root. For Vercel, use the Other preset, no build command and `.` as the output directory.

## Research materials

- Two-page report: `deliverables/final/report/`
- Detailed results and roadmap: `deliverables/final/research/FINAL_RESEARCH_FINDINGS_AND_ROADMAP.md`
- Metric exports: `deliverables/final/data/`
- Validation record: `deliverables/final/validation/VALIDATION_LOG.txt`
- Evidence-gated correction protocol: `docs/evidence_gated_correction_protocol.md`
- Older project console: `ui/index.html`
- Previous results dashboard: `dashboard/legacy/index.html`

## Validate the presentation bundle

Run `python scripts/validate_presentation_bundle.py` from the project root to verify required deliverables and metric consistency. This is a package-integrity check only; it does not rerun training or replace the original experiment validator.

## Important package-scope note

This distribution includes the source and dataset from the G0/G1 validated / G2 continuation project package, plus final research and presentation deliverables. The separate original raw run archive containing candidate/evaluation rows, complete ledger JSONL chains, adapter weights and Trainer checkpoints was not available in the files used to assemble this ZIP, so those artifacts are not claimed as embedded. See `PACKAGE_SCOPE.md`. The final validation log describes checks performed on the original evidence archive.
