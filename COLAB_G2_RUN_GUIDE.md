> **Historical execution note (10 December 2026):** The G2 continuation for all three arms has already completed and passed independent validation. This guide is retained to document the original execution procedure. It is not needed to view the dashboard, and the experiment should not be rerun merely to inspect the final results. The original run archive is not embedded in this reconstructed presentation package; see `PACKAGE_SCOPE.md`.

# The Witness Ledger — Google Colab G2 execution guide

This workflow uses **Google Colab only**. It continues the validated G0→G1 experiment with one additional update. It does not retrain G0 or G1.

## Files supplied

- `The_Witness_Ledger_G0_G1_Validated_G2_Colab_Package.zip` — upload this project ZIP when the notebook prompts you. It contains the source tree, Revision 4 dataset, G2 scripts, validator, tests and updated documentation.
- `The_Witness_Ledger_G2_Continuation_Colab.ipynb` — upload this notebook to Google Colab using **File → Upload notebook**.

The execution ZIP does not duplicate the private G0/G1 run outputs. The notebook restores the validated parent run and all three G1 adapters from the existing Hugging Face repository. This avoids repeating the previous GPU work.

## 1. Configure a fresh Colab profile

1. Open Google Colab and upload `The_Witness_Ledger_G2_Continuation_Colab.ipynb`.
2. Select **Runtime → Change runtime type → T4 GPU** (or another available CUDA GPU), then save.
3. Open the **Secrets** panel (key icon). Add a secret named `HF_TOKEN`.
4. Use a new Hugging Face user access token from the same account that owns or has access to `KibutuJr/witness-ledger-experiment`. The token needs **read and write** permission for this private model repository.
5. Enable notebook access for the `HF_TOKEN` secret.

Before downloading the model or starting GPU work, the notebook uploads and deletes a tiny temporary permission-check file in the G2 backup directory. This creates two small audit commits in repository history; the temporary file is deleted and no model artifact is modified.

Do not put the token in a code cell, in the ZIP, or in this conversation. If the new token belongs to a different Hugging Face account with no access to the existing private repository, the G0/G1 restore will fail. In that case, grant the account access to the repository or create the token under the account that owns it. Do not create a replacement repository for this run.

## 2. Run the notebook from top to bottom

Run each cell in order. The first setup cell opens the upload dialog. Select exactly:

`The_Witness_Ledger_G0_G1_Validated_G2_Colab_Package.zip`

The notebook extracts the project to:

`/content/witness-ledger-g0-g2/The_Witness_Ledger`

It then:

1. Confirms a CUDA GPU and working storage are available.
2. Installs model dependencies without reinstalling Colab's CUDA-enabled PyTorch.
3. Applies the Transformers/LM Format Enforcer compatibility shim used by the earlier validated run.
4. Reads `HF_TOKEN` from Colab Secrets and checks access to the private Hugging Face repository.
5. Restores `experiments/the_witness_ledger_run_04` when the validated G0/G1 parent is not already present locally.
6. Runs the unit tests, validates the Revision 4 dataset, and independently revalidates the G0/G1 run.
7. Checks access to the pinned Qwen model revision. The fresh runtime downloads the public base-model checkpoint once (approximately 3.09 GB).
8. Restores any previously backed-up G2 progress, if present.
9. Runs G2 only, with periodic progress backups to the same private repository.
10. Independently validates G0→G1→G2 and exports a combined results ZIP.

Do not skip the G0/G1 validation cell. G2 must not start if the parent run, dataset, adapters or tests fail validation.

## 3. G2 workload and run settings

| Item | Setting |
|---|---:|
| G2 candidate generations | 216 total (72 per arm) |
| G2 optimizer steps | 18 per arm; 54 total |
| Maximum sequence length | 512 tokens |
| Maximum generation length | 384 tokens |
| Learning rate | 0.0001 |
| Gradient accumulation | 2 |
| Checkpoint frequency | Every 6 optimizer steps |
| Seed | 42 for G2 |
| Held-out evaluation | 30 tasks per arm; same Marketplace test IDs |
| Progress backup interval | 30 seconds |

Each G1 arm generates its own G2 candidate pool. Each G2 adapter is trained from the matching G1 adapter, not from the original base model. The same held-out Marketplace tasks are used for each generation and are never included in the training candidate pool.

The runner completes all three candidate pools and checks selection feasibility before training. If a G2 pool is infeasible or an execution error occurs, the notebook exports a clearly labelled diagnostic archive; it does not call that a completed result. If a required verified-success or witness-correction pool is infeasible, it stops rather than manufacturing labels, relaxing the verifier or silently changing the research protocol. Preserve the resulting diagnostic files and report the run as incomplete if that occurs.

## 4. Hugging Face paths

- Private repository: `KibutuJr/witness-ledger-experiment`
- Validated G0/G1 parent: `experiments/the_witness_ledger_run_04`
- G2 progress/final backup: `experiments/the_witness_ledger_g2_continuation_01`

The G1 parent is read-only during this continuation. G2 files are written to a separate local folder and remote path. The notebook never overwrites the validated G1 run.

## 5. Completion and acceptance gate

Treat G2 as complete only when all of the following hold:

- The G2 runner exits with code zero.
- `scripts/validate_g2_continuation.py --parent-run-dir results/validated_run_04 --run-dir results/g2_continuation_01` passes.
- The validator confirms the G0/G1 parent still passes its own validator.
- All three G2 arms contain complete hash-chained ledgers linked to the corresponding G1 records.
- All three G2 adapters show verified weight changes and exactly 18 optimizer steps.
- All three G2 evaluations contain the exact held-out Marketplace test IDs.
- The G0/G1/G2 comparison contains the baseline and all six successor conditions.
- The combined ZIP `The_Witness_Ledger_G0_G1_G2_Validated_Results.zip` is created and passes the notebook's required-file check.

Download that results ZIP and keep the original file unchanged. It contains the validated G0/G1 parent and G2 continuation outputs needed for the final comparative analysis.

## 6. Recovery after a Colab disconnect

Colab runtimes are temporary. If the runtime disconnects:

1. Reconnect a Colab GPU runtime.
2. Reopen the same notebook.
3. Confirm the `HF_TOKEN` secret remains available and notebook access is enabled.
4. Run the notebook from the top. Upload the same project ZIP when prompted.
5. The notebook restores G0/G1 and any G2 progress already backed up to Hugging Face, then uses the saved G2 configuration with `--resume`.

Periodic uploads exclude transient Trainer checkpoint directories to avoid racing checkpoint cleanup. The final upload includes completed checkpoint files. If Colab is terminated while an optimizer step is in progress and before its checkpoint is safely uploaded, that incomplete training segment may need to be repeated. Previously backed-up candidate ledgers and completed arms are preserved where possible.

Do not change the dataset, seed, model revision, selection rules, optimizer settings or output path when resuming an existing run. The runner compares the new configuration with the saved configuration and will reject mismatches.

## 7. After G2

Once the results ZIP is available, use it for the final analysis. Recompute and compare G0, G1 and G2 metrics; examine per-category decision behaviour, false-answer and abstention rates, execution accuracy, calibration, arm-specific selection composition, and run lineage. State all negative or mixed findings and the limits of the sample.

Only after that analysis should the two-page report and three-minute video be revised. The project is not ready for final submission until both assets accurately reflect the validated G0→G1→G2 results.


## 7. Post-run status

G2 has completed for all arms and the final two-page report and dashboard are included under `deliverables/final/`. The three-minute official narration should be recorded in the participant's own English voice. Do not rerun the model merely to inspect the dashboard.
