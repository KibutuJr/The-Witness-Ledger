# G2 execution checklist

- [ ] Open the G2 continuation notebook in Google Colab.
- [ ] Select an available CUDA GPU (T4 or equivalent).
- [ ] Add `HF_TOKEN` in Colab Secrets and enable notebook access.
- [ ] Confirm the token can read and write `KibutuJr/witness-ledger-experiment`.
- [ ] Upload the G2-ready project ZIP when prompted.
- [ ] Confirm project extraction and CUDA/disk checks pass.
- [ ] Confirm all three G1 adapters restore from the validated Revision 4 run.
- [ ] Confirm 24 package tests pass.
- [ ] Confirm the Revision 4 dataset validator passes.
- [ ] Confirm the G0/G1 independent validator passes.
- [ ] Confirm the pinned Qwen model revision is accessible.
- [ ] Allow the G2 runner to finish and back up progress.
- [ ] Confirm `scripts/validate_g2_continuation.py` passes.
- [ ] Download `The_Witness_Ledger_G0_G1_G2_Validated_Results.zip`.
- [ ] Keep the results ZIP unchanged and use it for final G0/G1/G2 analysis.
- [ ] Only after analysis, prepare the final two-page report and three-minute video.
