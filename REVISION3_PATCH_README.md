> **Historical protocol note — superseded by Revision 4.** Do not use the success-per-category gate or run paths in this file for the validated experiment or G2 continuation. The authoritative protocol is `docs/accelerated_run_protocol.md`.

# Revision 3 patch — apply without re-downloading Qwen

This patch is intended for the existing Revision 2 Colab runtime. It does not replace the project, reinstall PyTorch/Transformers/PEFT, or download the base checkpoint. It preserves Revision 2 results and uses new paths for the corrected dataset/run.

## Apply patch

Upload `The_Witness_Ledger_Revision3_Patch.zip` in Colab and extract its contents over `PROJECT_DIR` (the existing project root). Then run:

```python
!python scripts/create_accelerated_dataset.py --source data/generated --output data/accelerated_v3 --seed 41 --train-per-category 24 --validation-per-category 6 --test-per-category 10
!python scripts/validate_accelerated_dataset.py --data-dir data/accelerated_v3
!pytest -q
```

If `validate_accelerated_dataset.py` does not accept `--data-dir`, run `!python scripts/validate_accelerated_dataset.py --help` and use the path option shown there, or use the following direct checks:

```python
from pathlib import Path
import json
p = Path('data/accelerated_v3')
for split, expected in [('train',72),('validation',18),('test',30)]:
    rows=[json.loads(x) for x in (p/f'{split}.jsonl').read_text().splitlines() if x.strip()]
    assert len(rows)==expected, (split,len(rows))
    assert all('original_question' in r for r in rows)
print('Revision 3 dataset ready.')
```

## Run the short preflight

```python
!python scripts/smoke_test_model_outputs.py \
  --model-id Qwen/Qwen2.5-1.5B-Instruct \
  --model-revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 \
  --data-dir data/accelerated_v3 \
  --samples-per-category 4 \
  --max-new-tokens 384 \
  --output results/g0_output_smoke_test_run03.json
```

The report now includes both strict full-response verification and `decision_prefix_diagnostic`. The latter helps distinguish action selection from JSON truncation but does **not** make an invalid response eligible for training.

Proceed to the three-arm run only if there is at least one full, independently verified success per category and at least one verified failure overall. Run outputs use `results/accelerated_run_03` and remote backups use `experiments/the_witness_ledger_run_03`.
