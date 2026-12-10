#!/usr/bin/env python3
"""Independently validate a G2 continuation against its validated G1 parent."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from witness_ledger.dataset import load_jsonl, resolve_db_paths
from witness_ledger.ledger import WitnessLedger
from witness_ledger.metrics import calculate_metrics
from witness_ledger.reporting import ARMS, METRICS


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fail(errors: list[str]) -> None:
    print("THE WITNESS LEDGER — G2 VALIDATION FAILED")
    for error in errors:
        print(" -", error)
    raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent-run-dir", default="results/accelerated_run_04")
    parser.add_argument("--run-dir", default="results/g2_continuation_01")
    args = parser.parse_args()
    parent = Path(args.parent_run_dir)
    run = Path(args.run_dir)
    if not parent.is_absolute():
        parent = ROOT / parent
    if not run.is_absolute():
        run = ROOT / run
    errors: list[str] = []

    # Re-run the existing strict G0/G1 validator first.
    parent_validator = ROOT / "scripts/validate_accelerated_run.py"
    parent_check = subprocess.run(
        [sys.executable, str(parent_validator), "--run-dir", str(parent)],
        cwd=ROOT, capture_output=True, text=True,
    )
    if parent_check.returncode != 0:
        errors.append("Parent G0/G1 run did not pass its independent validator: " + (parent_check.stdout + parent_check.stderr)[-2500:])
    if errors:
        fail(errors)

    required = [
        "run_config.json", "environment.json", "data_manifest.json", "run_state.json",
        "run_summary.json", "g2_selection_feasibility.json", "lineage_edges.json",
        "source_snapshot/source_manifest.json",
        "g0_g1_g2_comparison.json", "g0_g1_g2_comparison.csv", "g0_g1_g2_comparison.md",
    ]
    for item in required:
        if not (run / item).is_file():
            errors.append(f"Missing G2 artifact: {item}")
    if errors:
        fail(errors)

    config = load(run / "run_config.json")
    environment = load(run / "environment.json")
    manifest = load(run / "data_manifest.json")
    state = load(run / "run_state.json")
    summary = load(run / "run_summary.json")
    comparison = load(run / "g0_g1_g2_comparison.json")
    parent_config = load(parent / "run_config.json")
    parent_manifest = load(parent / "data_manifest.json")
    parent_summary = load(parent / "run_summary.json")

    source_manifest = load(run / "source_snapshot/source_manifest.json")
    for name, expected_hash in source_manifest.items():
        source_path = run / "source_snapshot" / name
        if not source_path.is_file() or sha256_file(source_path) != expected_hash:
            errors.append(f"G2 source snapshot is missing or has a hash mismatch: {name}.")

    if config.get("generation") != "G2" or config.get("parent_generation") != "G1":
        errors.append("G2 run configuration does not identify a G1-to-G2 continuation.")
    if config.get("parent_run_dir") != str(parent):
        errors.append("G2 run config points to a different parent run directory.")
    if config.get("model_id") != parent_config.get("model_id") or config.get("model_revision") != parent_config.get("model_revision"):
        errors.append("G2 model identity/revision differs from the validated G1 parent.")
    if environment.get("cuda_available") is not True:
        errors.append("G2 environment does not confirm CUDA-backed training.")
    if state.get("status") != "completed":
        errors.append(f"G2 run state is not completed: {state.get('status')} / {state.get('phase')}.")

    train_ids = set(parent_manifest.get("train_task_ids", []))
    validation_ids = set(parent_manifest.get("validation_task_ids", []))
    test_ids = set(parent_manifest.get("test_task_ids", []))
    if manifest.get("train_task_ids") != parent_manifest.get("train_task_ids"):
        errors.append("G2 training IDs differ from G1 parent training IDs.")
    if manifest.get("test_task_ids") != parent_manifest.get("test_task_ids"):
        errors.append("G2 test IDs differ from G1 parent held-out test IDs.")
    if not manifest.get("split_separation_verified") or train_ids & validation_ids or train_ids & test_ids or validation_ids & test_ids:
        errors.append("G2 data split separation is not valid.")

    data_dir = Path(config.get("data_dir", ""))
    if not data_dir.exists():
        # The saved path can be from the previous Colab runtime; use the current
        # project-relative data folder when the manifest's IDs still match.
        data_dir = ROOT / "data/accelerated_v3"
    if not (data_dir / "train.jsonl").is_file():
        errors.append("G2 source training dataset cannot be located for task-ID verification.")
    else:
        tasks = resolve_db_paths(load_jsonl(data_dir / "train.jsonl"), data_dir)
        if {t["task_id"] for t in tasks} != train_ids:
            errors.append("G2 source training dataset does not match the G1 parent train IDs.")
        task_by_id = {t["task_id"]: t for t in tasks}

    expected_steps = config.get("max_steps")
    all_edges = load(run / "lineage_edges.json")
    edge_keys = {(e.get("arm"), e.get("task_id")) for e in all_edges}
    if len(all_edges) != len(ARMS) * len(train_ids) or len(edge_keys) != len(all_edges):
        errors.append("G1-to-G2 lineage index does not contain one unique edge per arm/training task.")

    expected_test_count = len(test_ids)
    expected_parent_g0 = load(parent / "G0/evaluation.json")
    if summary.get("G0") != calculate_metrics(expected_parent_g0):
        errors.append("G2 summary G0 baseline does not match the validated parent run.")

    for arm in ARMS:
        parent_g1_dir = parent / arm / "G1"
        parent_g1_ledger = WitnessLedger(parent_g1_dir / "ledger.jsonl")
        g1_by_task = {r["task_id"]: r for r in parent_g1_ledger.read_all()}
        parent_adapter = parent_g1_dir / "adapter"
        parent_adapter_hash = sha256_file(parent_adapter / "adapter_model.safetensors")
        generation = run / arm / "G2"
        arm_missing = []
        for relative in ("ledger.jsonl", "candidate_generation_status.json", "selection_manifest.json", "selected_training_rows.json", "selection_summary.json", "training_result.json", "arm_summary.json", "evaluation.json", "metrics.json", "adapter/adapter_model.safetensors", f"adapter/trainer_tmp/checkpoint-{expected_steps}"):
            if not (generation / relative).exists():
                arm_missing.append(relative)
        if arm_missing:
            errors.extend(f"{arm}/G2 missing required artifact: {relative}" for relative in arm_missing)
            continue

        ledger = WitnessLedger(generation / "ledger.jsonl")
        valid, message = ledger.verify_chain()
        records = ledger.read_all()
        record_by_hash = {r.get("record_hash"): r for r in records}
        record_by_task = {r.get("task_id"): r for r in records}
        if not valid:
            errors.append(f"{arm}/G2 ledger invalid: {message}")
        if len(records) != len(train_ids) or set(record_by_task) != train_ids:
            errors.append(f"{arm}/G2 ledger does not contain exactly the training task IDs.")
        for task_id, record in record_by_task.items():
            expected_parent = g1_by_task.get(task_id, {}).get("record_hash")
            if record.get("generation") != "G2" or record.get("parent_generation") != "G1":
                errors.append(f"{arm}/G2 record {task_id} has incorrect generation labels.")
            if record.get("parent_record_id") != expected_parent:
                errors.append(f"{arm}/G2 record {task_id} does not link to its corresponding G1 record.")
            if record.get("parent_adapter_sha256") != parent_adapter_hash:
                errors.append(f"{arm}/G2 record {task_id} has incorrect G1 adapter provenance.")
            if record.get("training_split") != "train":
                errors.append(f"{arm}/G2 record {task_id} is not labelled train-only.")

        selection = load(generation / "selection_manifest.json")
        selected_rows = load(generation / "selected_training_rows.json")
        if len(selection) != len(selected_rows) or len(selection) != max(1, (len(train_ids) + 1) // 2):
            errors.append(f"{arm}/G2 selection does not have the expected matched overall quota.")
        for index, row in enumerate(selection):
            if row.get("target_sha256") != sha256_text(row.get("target", "")):
                errors.append(f"{arm}/G2 selection target hash mismatch at row {index}.")
            if row.get("task_id") not in train_ids:
                errors.append(f"{arm}/G2 selected non-training task at row {index}.")
            source_record = record_by_hash.get(row.get("parent_record_id"))
            if not source_record:
                errors.append(f"{arm}/G2 selected row {index} does not point to a G2 candidate record.")
                continue
            source = row.get("source")
            if arm == "naive_confidence":
                if source != "naive_candidate" or row.get("target") != source_record.get("candidate_target"):
                    errors.append(f"{arm}/G2 selected target is not the parent's candidate output.")
            elif arm == "verified_success":
                if not source_record.get("verification", {}).get("is_correct"):
                    errors.append(f"{arm}/G2 selected a candidate that was not independently verified as correct.")
                if row.get("target") != source_record.get("candidate_target"):
                    errors.append(f"{arm}/G2 verified-success target differs from the verified candidate output.")
            elif arm == "witness_ledger":
                if source == "verified_correction":
                    if source_record.get("verification", {}).get("is_correct"):
                        errors.append(f"{arm}/G2 correction points to a verified success.")
                    if row.get("target") != source_record.get("corrected_target"):
                        errors.append(f"{arm}/G2 correction target differs from the reference-derived correction.")
                elif source == "verified_success":
                    if not source_record.get("verification", {}).get("is_correct"):
                        errors.append(f"{arm}/G2 success row is not independently verified.")
                    if row.get("target") != source_record.get("candidate_target"):
                        errors.append(f"{arm}/G2 success target differs from the verified candidate output.")
                else:
                    errors.append(f"{arm}/G2 witness row has unknown source: {source}")

        training = load(generation / "training_result.json")
        arm_summary = load(generation / "arm_summary.json")
        if training.get("weights_changed") is not True:
            errors.append(f"{arm}/G2 trainable adapter weights did not demonstrably change.")
        if training.get("optimizer_steps") != expected_steps or training.get("requested_optimizer_steps") != expected_steps:
            errors.append(f"{arm}/G2 optimizer steps do not match the configured budget.")
        if training.get("parent_adapter_sha256") != parent_adapter_hash:
            errors.append(f"{arm}/G2 training record does not identify the correct parent adapter hash.")
        adapter_hash = sha256_file(generation / "adapter/adapter_model.safetensors")
        recorded = arm_summary.get("adapter_file_hashes", {}).get("adapter_model.safetensors")
        if adapter_hash != recorded:
            errors.append(f"{arm}/G2 saved adapter hash does not match arm summary.")

        evaluation = load(generation / "evaluation.json")
        if len(evaluation) != expected_test_count or {r.get("task_id") for r in evaluation} != test_ids:
            errors.append(f"{arm}/G2 evaluation does not contain exactly the held-out Marketplace IDs.")
        recomputed = calculate_metrics(evaluation)
        if load(generation / "metrics.json") != recomputed:
            errors.append(f"{arm}/G2 metrics differ from recomputed raw evaluation rows.")
        if summary.get("G2", {}).get(arm) != recomputed:
            errors.append(f"G2 run summary metrics differ from {arm}/G2 raw evaluation rows.")
        if load(generation / "candidate_generation_status.json").get("status") != "complete":
            errors.append(f"{arm}/G2 candidate generation is not marked complete.")
        for task_id in train_ids:
            edge = (arm, task_id)
            if edge not in edge_keys:
                errors.append(f"Missing G1-to-G2 lineage edge for {arm}/{task_id}.")

    if comparison.get("status") != "complete":
        errors.append("G0/G1/G2 comparison is not marked complete.")
    expected_conditions = 1 + 2 * len(ARMS)
    if len(comparison.get("rows", [])) != expected_conditions:
        errors.append("G0/G1/G2 comparison does not contain G0 plus all G1/G2 arm conditions.")

    if errors:
        fail(errors)
    print("THE WITNESS LEDGER — G2 CONTINUATION VALIDATION PASSED")
    print("Parent G0/G1 run: independently revalidated.")
    print("G2 successors: all three arms trained from their own G1 adapters.")
    print("Adapters: all saved, parent-linked and weight changes verified.")
    print("Ledgers: all three G2 hash chains valid and linked to G1 records.")
    print("Selection: matched overall quotas and correction-target provenance verified.")
    print("Evaluation: all three G2 files contain the exact held-out Marketplace task IDs.")
    print("Comparison: G0, all G1 and all G2 conditions are present.")
    print("Scope: one additional update; descriptive findings only, no significance claim.")


if __name__ == "__main__":
    main()
