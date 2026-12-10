#!/usr/bin/env python3
"""Strictly validate The Witness Ledger's G0 plus three-arm G1 model run."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from witness_ledger.ledger import WitnessLedger
from witness_ledger.metrics import calculate_metrics
from witness_ledger.reporting import ARMS, METRICS, paired_task_changes, per_category_metrics


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def approximately_equal(left, right, tolerance=1e-10):
    if left is None or right is None:
        return left is right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return abs(float(left) - float(right)) <= tolerance
    return left == right


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", default="results/accelerated_run_02")
    args = parser.parse_args()
    run_dir = Path(args.run_dir)
    if not run_dir.is_absolute():
        run_dir = ROOT / run_dir
    errors: list[str] = []

    required = [
        "run_config.json", "environment.json", "data_manifest.json", "run_state.json",
        "G0/evaluation.json", "G0/metrics.json", "candidate_pool/G0/ledger.jsonl",
        "candidate_pool/G0/generation_status.json", "candidate_pool/G0/verified_success_feasibility.json",
        "run_summary.json", "lineage_edges.jsonl", "comparative_results.json", "comparative_results.csv",
        "comparative_results.md",
    ]
    for relative in required:
        if not (run_dir / relative).is_file():
            errors.append(f"Missing required artifact: {relative}")
    if errors:
        fail(errors)

    config = load_json(run_dir / "run_config.json")
    environment = load_json(run_dir / "environment.json")
    manifest = load_json(run_dir / "data_manifest.json")
    state = load_json(run_dir / "run_state.json")
    summary = load_json(run_dir / "run_summary.json")
    comparison = load_json(run_dir / "comparative_results.json")

    if config.get("project") != "The Witness Ledger":
        errors.append("Run config does not preserve the project name 'The Witness Ledger'.")
    if config.get("generations") != 1:
        errors.append("This submission run must contain exactly one successor generation (G1) per arm.")
    if environment.get("cuda_available") is not True:
        errors.append("Environment does not confirm CUDA-backed training.")
    if not manifest.get("split_separation_verified"):
        errors.append("Data manifest does not confirm split separation.")

    train_ids = set(manifest.get("train_task_ids", []))
    validation_ids = set(manifest.get("validation_task_ids", []))
    test_ids = set(manifest.get("test_task_ids", []))
    if not train_ids or not validation_ids or not test_ids:
        errors.append("One or more dataset split ID lists are empty.")
    if train_ids & validation_ids or train_ids & test_ids or validation_ids & test_ids:
        errors.append("Train, validation and test task IDs overlap.")

    expected_test_count = len(test_ids)
    expected_train_count = len(train_ids)
    g0_path = run_dir / "G0/evaluation.json"
    g0_rows = load_json(g0_path)
    if len(g0_rows) != expected_test_count or {row.get("task_id") for row in g0_rows} != test_ids:
        errors.append("G0 evaluation does not contain exactly the held-out test task IDs.")
    g0_metrics = calculate_metrics(g0_rows)
    if load_json(run_dir / "G0/metrics.json") != g0_metrics:
        errors.append("G0/metrics.json does not match metrics recomputed from G0 evaluation rows.")
    if summary.get("G0") != g0_metrics:
        errors.append("run_summary G0 metrics do not match the saved baseline evaluation rows.")

    pool_path = run_dir / "candidate_pool/G0/ledger.jsonl"
    pool_ledger = WitnessLedger(pool_path)
    pool_valid, pool_message = pool_ledger.verify_chain()
    pool_records = pool_ledger.read_all()
    pool_by_hash = {record.get("record_hash"): record for record in pool_records}
    pool_by_task = {record.get("task_id"): record for record in pool_records}
    if not pool_valid:
        errors.append(f"Shared G0 candidate-pool ledger is invalid: {pool_message}")
    if len(pool_records) != expected_train_count or set(pool_by_task) != train_ids:
        errors.append("Shared G0 candidate pool does not contain exactly the training task IDs.")
    pool_status = load_json(run_dir / "candidate_pool/G0/generation_status.json")
    if pool_status.get("status") != "complete" or pool_status.get("records_saved") != expected_train_count:
        errors.append("Shared G0 candidate-pool generation is incomplete.")
    feasibility = load_json(run_dir / "candidate_pool/G0/verified_success_feasibility.json")
    verified_pool_total = sum(1 for row in pool_records if row.get("verification", {}).get("is_correct"))
    failure_pool_total = len(pool_records) - verified_pool_total
    if feasibility.get("verified_success_pool_total") != verified_pool_total or verified_pool_total < 1:
        errors.append("Verified-success global pool total is missing, inconsistent, or empty.")
    if feasibility.get("witness_failure_pool_total") != failure_pool_total or failure_pool_total < 1:
        errors.append("Witness failure pool total is missing, inconsistent, or empty.")
    if feasibility.get("verified_success_arm_feasible") is not True:
        errors.append("Verified-success arm has no independently verified positives in the global G0 pool.")
    if feasibility.get("witness_correction_arm_feasible") is not True:
        errors.append("Witness-preserving arm has no independently verified failures to correct.")
    target_selected_total = feasibility.get("target_selected_examples_per_arm")
    if not isinstance(target_selected_total, int) or target_selected_total < 1:
        errors.append("Feasibility report does not define a positive matched overall selection quota.")

    parsed_edges = []
    for line_number, line in enumerate((run_dir / "lineage_edges.jsonl").read_text(encoding="utf-8").splitlines(), start=1):
        if line.strip():
            try:
                parsed_edges.append(json.loads(line))
            except json.JSONDecodeError:
                errors.append(f"lineage_edges.jsonl has invalid JSON at line {line_number}.")

    for arm in ARMS:
        generation = "G1"
        generation_dir = run_dir / arm / generation
        required_arm_files = [
            "ledger.jsonl", "candidate_generation_status.json", "selection_manifest.json",
            "selected_training_rows.json", "training_result.json", "arm_summary.json",
            "evaluation.json", "metrics.json",
        ]
        for relative in required_arm_files:
            if not (generation_dir / relative).is_file():
                errors.append(f"{arm}/{generation}: missing {relative}")
        if any(not (generation_dir / relative).is_file() for relative in required_arm_files):
            continue

        ledger = WitnessLedger(generation_dir / "ledger.jsonl")
        valid_chain, chain_message = ledger.verify_chain()
        if not valid_chain:
            errors.append(f"{arm}/{generation}: invalid ledger chain: {chain_message}")
        records = ledger.read_all()
        record_ids = {record.get("task_id") for record in records}
        if len(records) != expected_train_count or record_ids != train_ids:
            errors.append(f"{arm}/{generation}: ledger must contain exactly the {expected_train_count} train task IDs.")
        if record_ids & test_ids:
            errors.append(f"{arm}/{generation}: held-out test IDs leaked into the candidate ledger.")
        record_by_hash = {record.get("record_hash"): record for record in records}
        for record in records:
            pool_id = record.get("candidate_pool_record_id")
            pool_record = pool_by_hash.get(pool_id)
            if not pool_record or pool_record.get("task_id") != record.get("task_id"):
                errors.append(f"{arm}/{generation}: candidate does not link to the matching shared G0 pool record.")
            if record.get("parent_record_id") != pool_id:
                errors.append(f"{arm}/{generation}: parent_record_id does not match shared G0 pool record.")

        status = load_json(generation_dir / "candidate_generation_status.json")
        if status.get("status") != "complete" or status.get("records_saved") != expected_train_count:
            errors.append(f"{arm}/{generation}: candidate generation did not complete.")

        selection = load_json(generation_dir / "selection_manifest.json")
        training_rows = load_json(generation_dir / "selected_training_rows.json")
        if len(selection) != len(training_rows) or not selection:
            errors.append(f"{arm}/{generation}: selection manifest and supervised rows differ in size or are empty.")
        if target_selected_total and len(selection) != target_selected_total:
            errors.append(f"{arm}/{generation}: selected {len(selection)} examples; expected matched overall quota {target_selected_total}.")
        elif any(selection[index].get("target") != training_rows[index].get("target") for index in range(len(selection))):
            errors.append(f"{arm}/{generation}: supervised targets do not match the selection manifest.")
        selected_counts: dict[str, int] = {}
        selected_ids_by_category: dict[str, set[str]] = {}
        source_counts_by_category: dict[str, dict[str, int]] = {}
        witness_correction_count = sum(1 for row in selection if row.get("source") == "verified_correction")
        for index, row in enumerate(selection):
            category = row.get("category")
            selected_counts[category] = selected_counts.get(category, 0) + 1
            selected_ids_by_category.setdefault(category, set()).add(row.get("task_id"))
            source_name = row.get("source", "unknown")
            source_counts_by_category.setdefault(category, {})[source_name] = source_counts_by_category.setdefault(category, {}).get(source_name, 0) + 1
            if row.get("target_sha256") != sha256_text(row.get("target", "")):
                errors.append(f"{arm}/{generation}: target hash mismatch in selection manifest row {index}.")
            if row.get("task_id") not in train_ids:
                errors.append(f"{arm}/{generation}: selection includes a non-training task.")
            source_record = record_by_hash.get(row.get("parent_record_id"))
            if not source_record:
                errors.append(f"{arm}/{generation}: selected row {index} has no matching source ledger record.")
                continue
            if arm == "naive_confidence" and row.get("target") != source_record.get("candidate_target"):
                errors.append(f"{arm}/{generation}: confidence arm target differs from the parent's candidate output.")
            if arm == "verified_success" and not source_record.get("verification", {}).get("is_correct"):
                errors.append(f"{arm}/{generation}: selected example is not independently verified as correct.")
            if arm == "verified_success" and row.get("target") != source_record.get("candidate_target"):
                errors.append(f"{arm}/{generation}: verified-success target differs from the verified candidate output.")
            if arm == "witness_ledger":
                source = row.get("source")
                if source == "verified_correction":
                    if source_record.get("verification", {}).get("is_correct"):
                        errors.append(f"{arm}/{generation}: correction row points to a verified-success record.")
                    if row.get("target") != source_record.get("corrected_target"):
                        errors.append(f"{arm}/{generation}: corrected target does not match the reference-derived correction target.")
                elif source == "verified_success":
                    if not source_record.get("verification", {}).get("is_correct"):
                        errors.append(f"{arm}/{generation}: success row is not independently verified.")
                    if row.get("target") != source_record.get("candidate_target"):
                        errors.append(f"{arm}/{generation}: success target differs from the verified candidate target.")
                else:
                    errors.append(f"{arm}/{generation}: unknown witness selection source '{source}'.")
        if arm == "witness_ledger" and witness_correction_count < 1:
            errors.append("witness_ledger/G1: no verified correction targets were selected; the treatment was not activated.")
        unique_counts = {category: len(selected_ids_by_category.get(category, set())) for category in ("answerable", "ambiguous", "insufficient_information")}
        replacement_counts = {category: selected_counts.get(category, 0) - unique_counts[category] for category in unique_counts}
        source_counts_by_category = {category: source_counts_by_category.get(category, {}) for category in unique_counts}
        recorded_category_counts = load_json(generation_dir / "arm_summary.json").get("selected_counts_by_category") or {}
        expected_category_counts = {category: selected_counts.get(category, 0) for category in ("answerable", "ambiguous", "insufficient_information")}
        if recorded_category_counts != expected_category_counts:
            errors.append(f"{arm}/{generation}: selected category composition does not match the selection manifest.")

        training = load_json(generation_dir / "training_result.json")
        if training.get("weights_changed") is not True:
            errors.append(f"{arm}/{generation}: adapter weight changes were not verified.")
        if training.get("trainable_weights_hash_before") == training.get("trainable_weights_hash_after"):
            errors.append(f"{arm}/{generation}: before/after trainable-weight hashes are identical.")
        if training.get("optimizer_steps") != config.get("max_steps"):
            errors.append(f"{arm}/{generation}: actual optimizer-step count differs from configured max_steps.")
        if training.get("requested_optimizer_steps") != config.get("max_steps"):
            errors.append(f"{arm}/{generation}: requested optimizer-step count differs from run config.")
        adapter_dir = generation_dir / "adapter"
        adapter_files = list(adapter_dir.glob("adapter_model.*"))
        if not adapter_files:
            errors.append(f"{arm}/{generation}: saved LoRA adapter weight file is missing.")
        adapter_hashes = load_json(generation_dir / "arm_summary.json").get("adapter_file_hashes") or {}
        for file in adapter_files:
            expected_hash = adapter_hashes.get(file.name)
            if not expected_hash:
                errors.append(f"{arm}/{generation}: adapter file hash is missing for {file.name}.")
            elif sha256_file(file) != expected_hash:
                errors.append(f"{arm}/{generation}: adapter file hash mismatch for {file.name}.")
        expected_checkpoint = adapter_dir / "trainer_tmp" / f"checkpoint-{config.get('max_steps')}"
        if not expected_checkpoint.is_dir():
            errors.append(f"{arm}/{generation}: final configured Trainer checkpoint is missing: {expected_checkpoint.name}.")

        evaluation_path = generation_dir / "evaluation.json"
        evaluation_rows = load_json(evaluation_path)
        if len(evaluation_rows) != expected_test_count or {row.get("task_id") for row in evaluation_rows} != test_ids:
            errors.append(f"{arm}/{generation}: evaluation does not contain exactly the held-out test task IDs.")
        recomputed = calculate_metrics(evaluation_rows)
        if load_json(generation_dir / "metrics.json") != recomputed:
            errors.append(f"{arm}/{generation}: metrics.json does not match its saved evaluation rows.")
        arm_summary = load_json(generation_dir / "arm_summary.json")
        if arm_summary.get("selected_count") != len(selection):
            errors.append(f"{arm}/{generation}: selected_count does not match selection manifest.")
        if arm_summary.get("unique_task_counts_by_category") != unique_counts:
            errors.append(f"{arm}/{generation}: recorded unique task counts do not match selection manifest.")
        if arm_summary.get("replacement_rows_by_category") != replacement_counts:
            errors.append(f"{arm}/{generation}: recorded replacement counts do not match selection manifest.")
        if arm_summary.get("selection_sources_by_category") != source_counts_by_category:
            errors.append(f"{arm}/{generation}: recorded source composition does not match selection manifest.")
        if arm_summary.get("metrics") != recomputed:
            errors.append(f"{arm}/{generation}: arm summary metrics do not match its saved evaluation rows.")
        if summary.get("arms", {}).get(arm, {}).get(generation) != arm_summary:
            errors.append(f"{arm}/{generation}: consolidated run_summary entry is missing or inconsistent.")
        if arm_summary.get("ledger_chain", {}).get("valid") is not True:
            errors.append(f"{arm}/{generation}: consolidated summary does not record a valid ledger chain.")

    expected_edge_count = expected_train_count * len(ARMS)
    if len(parsed_edges) != expected_edge_count:
        errors.append(f"lineage_edges.jsonl has {len(parsed_edges)} edges; expected {expected_edge_count} G0-to-G1 links.")
    expected_edge_keys = {(arm, task_id) for arm in ARMS for task_id in train_ids}
    actual_edge_keys = {(edge.get("arm"), edge.get("task_id")) for edge in parsed_edges}
    if actual_edge_keys != expected_edge_keys:
        errors.append("Lineage edges do not contain exactly one parent-child link per training task and experimental arm.")
    for edge in parsed_edges:
        if edge.get("generation") != "G0->G1" or edge.get("arm") not in ARMS:
            errors.append("Lineage edge has an unexpected arm or generation label.")
        parent = pool_by_hash.get(edge.get("parent_record_id"))
        child = None
        arm_ledger_path = run_dir / str(edge.get("arm")) / "G1" / "ledger.jsonl"
        if arm_ledger_path.exists():
            child = next((record for record in WitnessLedger(arm_ledger_path).read_all() if record.get("record_hash") == edge.get("child_record_id")), None)
        if not parent or not child or parent.get("task_id") != edge.get("task_id") or child.get("task_id") != edge.get("task_id"):
            errors.append("A G0-to-G1 lineage edge does not resolve to matching parent and child records.")

    if comparison.get("status") != "complete":
        errors.append("Comparative results file is not marked complete.")
    if comparison.get("missing_evaluations"):
        errors.append(f"Comparative results are missing: {comparison.get('missing_evaluations')}")
    expected_conditions = 1 + len(ARMS)
    comparison_rows = comparison.get("rows", [])
    if len(comparison_rows) != expected_conditions:
        errors.append(f"Comparative results should contain {expected_conditions} conditions (G0 plus three G1 arms).")
    comparison_lookup = {row.get("condition"): row.get("metrics") for row in comparison_rows}
    comparison_entry_lookup = {row.get("condition"): row for row in comparison_rows}
    if comparison_lookup.get("G0 baseline") != g0_metrics:
        errors.append("Comparative-results baseline does not match metrics recomputed from G0 evaluation rows.")
    baseline_entry = comparison_entry_lookup.get("G0 baseline", {})
    if baseline_entry.get("per_category_metrics") != per_category_metrics(g0_rows):
        errors.append("Comparative-results G0 per-category metrics do not match raw evaluation rows.")
    if baseline_entry.get("paired_vs_g0") is not None:
        errors.append("G0 baseline must not contain a paired comparison against itself.")
    for arm in ARMS:
        condition = f"{arm} G1"
        evaluation_path = run_dir / arm / "G1" / "evaluation.json"
        if evaluation_path.is_file():
            rows = load_json(evaluation_path)
            metrics = calculate_metrics(rows)
            entry = comparison_entry_lookup.get(condition, {})
            if comparison_lookup.get(condition) != metrics:
                errors.append(f"Comparative-results metrics for {condition} do not match the raw evaluation rows.")
            if entry.get("per_category_metrics") != per_category_metrics(rows):
                errors.append(f"Comparative-results per-category metrics for {condition} do not match raw evaluation rows.")
            if entry.get("paired_vs_g0") != paired_task_changes(g0_rows, rows):
                errors.append(f"Comparative-results paired task changes for {condition} do not match raw evaluation rows.")
    if state.get("status") != "completed":
        errors.append(f"Run state is not completed (current status: {state.get('status')}).")
    if summary.get("comparison_status") != "complete":
        errors.append("Run summary does not mark the comparative analysis complete.")

    if errors:
        fail(errors)

    print("THE WITNESS LEDGER — MODEL RUN VALIDATION PASSED")
    print(f"G0 baseline: {expected_test_count} held-out Marketplace tasks; metrics recomputed from raw rows.")
    print("G1 successors: all three arms have the complete training budget and saved LoRA adapter weights.")
    print("Ledgers: shared G0 pool plus all three G1 hash chains valid; candidate task IDs are train-only.")
    print("Selection: matched overall quotas, category composition reporting, and target provenance checks passed.")
    print("Evaluation: all three G1 files contain the exact held-out test IDs; metrics independently recomputed.")
    print("Comparison: G0 and all three G1 conditions are present in JSON, CSV and Markdown outputs.")
    print("Scope: one G1 update per arm; no G2 persistence or statistical-significance claim is established.")


def fail(errors: list[str]) -> None:
    print("THE WITNESS LEDGER — MODEL RUN VALIDATION FAILED")
    for error in errors:
        print(f"- {error}")
    raise SystemExit(1)


if __name__ == "__main__":
    main()
