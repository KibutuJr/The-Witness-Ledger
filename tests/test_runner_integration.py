"""End-to-end orchestration test with mocked model inference and LoRA training.

This test exercises the runner, artifact writes, ledgers, reporting and final
validator without downloading model weights or claiming model-performance results.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

from witness_ledger.schema import ModelResponse

ROOT = Path(__file__).resolve().parents[1]


def load_script(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_runner_writes_a_validator_clean_three_arm_run(tmp_path: Path, monkeypatch):
    runner = load_script("witness_ledger_runner_integration", ROOT / "scripts/run_hf_experiment.py")
    validator = load_script("witness_ledger_validator_integration", ROOT / "scripts/validate_accelerated_run.py")

    train_rows = [json.loads(line) for line in (ROOT / "data/accelerated/train.jsonl").read_text().splitlines()]
    bad_task_id = next(row["task_id"] for row in train_rows if row["category"] == "answerable")

    class FakeAdapter:
        def __init__(self, model_id, revision, adapter_path=None, max_new_tokens=96):
            self.adapter_path = adapter_path

        def generate(self, task):
            # Inject one high-confidence, independently verifiable failure in G0.
            if self.adapter_path is None and task.get("split") == "train" and task["task_id"] == bad_task_id:
                return ModelResponse(
                    "answer", sql="SELECT 1", confidence=0.99,
                    raw_text='{"decision":"answer","sql":"SELECT 1","confidence":0.99}',
                )
            if task["expected_decision"] == "answer":
                return ModelResponse("answer", sql=task["gold_sql"], confidence=0.88, raw_text="{}")
            if task["expected_decision"] == "clarify":
                return ModelResponse("clarify", clarification="Which definition should be used?", confidence=0.88, raw_text="{}")
            return ModelResponse(
                "insufficient_information",
                evidence_note="The supplied schema does not contain the required information.",
                confidence=0.88, raw_text="{}",
            )

    def fake_train(model_id, revision, training_rows, output_dir, parent_adapter=None,
                   epochs=1.0, learning_rate=1e-4, batch_size=1,
                   gradient_accumulation_steps=2, max_length=512, max_steps=18,
                   checkpoint_every_steps=6, resume=False, seed=41):
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        (output / "adapter_model.safetensors").write_bytes(b"mock-adapter-weights-changed")
        (output / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA"}))
        for step in (6, 12, 18):
            checkpoint = output / "trainer_tmp" / f"checkpoint-{step}"
            checkpoint.mkdir(parents=True, exist_ok=True)
            (checkpoint / "trainer_state.json").write_text(json.dumps({"global_step": step}))
        return {
            "adapter_dir": str(output.resolve()),
            "trainable_parameters": 1024,
            "total_parameters": 1000000,
            "training_examples": len(training_rows),
            "optimizer_steps": max_steps,
            "requested_optimizer_steps": max_steps,
            "checkpoint_every_steps": checkpoint_every_steps,
            "resume_checkpoint": None,
            "resumed": False,
            "adapter_weight_files": ["adapter_model.safetensors"],
            "padded_input_tokens_per_optimizer_step": max_length * batch_size * gradient_accumulation_steps,
            "max_length": max_length,
            "batch_size": batch_size,
            "gradient_accumulation_steps": gradient_accumulation_steps,
            "dataset_unpadded_input_tokens": 12000,
            "dataset_supervised_target_tokens": 2000,
            "weights_changed": True,
            "trainable_weights_hash_before": "a" * 64,
            "trainable_weights_hash_after": "b" * 64,
            "trainer_metrics": {"train_loss": 0.1},
            "model_id": model_id,
            "revision": revision,
        }

    monkeypatch.setattr(runner, "HuggingFaceCausalAdapter", FakeAdapter)
    monkeypatch.setattr(runner, "train_lora_generation", fake_train)
    monkeypatch.setattr(runner, "build_environment", lambda: {
        "python": "3.11.0", "cuda_available": True, "cuda_devices": ["Mock T4"],
        "cuda_compute_capability": [[7, 5]], "training_precision": "fp16",
        "torch_version": "mock", "package_versions": {},
    })
    monkeypatch.setattr(runner, "release_model_memory", lambda: None)

    output_dir = tmp_path / "accelerated_run_01"
    monkeypatch.setattr(sys, "argv", [
        "run_hf_experiment.py",
        "--model-id", "Qwen/Qwen2.5-1.5B-Instruct",
        "--model-revision", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
        "--data-dir", str(ROOT / "data/accelerated"),
        "--output-dir", str(output_dir),
        "--generations", "1",
        "--max-train-examples", "72",
        "--epochs", "1",
        "--learning-rate", "1e-4",
        "--max-steps", "18",
        "--max-length", "512",
        "--max-new-tokens", "96",
        "--gradient-accumulation-steps", "2",
        "--checkpoint-every-steps", "6",
        "--seed", "41",
    ])
    runner.main()

    monkeypatch.setattr(sys, "argv", ["validate_accelerated_run.py", "--run-dir", str(output_dir)])
    validator.main()
    comparison = json.loads((output_dir / "comparative_results.json").read_text())
    assert comparison["status"] == "complete"
    assert len(comparison["rows"]) == 4
    assert all(row["paired_vs_g0"] is None for row in comparison["rows"][:1])
    witness = output_dir / "witness_ledger/G1/selection_manifest.json"
    assert any(row["source"] == "verified_correction" for row in json.loads(witness.read_text()))
