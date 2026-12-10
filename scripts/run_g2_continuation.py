#!/usr/bin/env python3
"""Continue The Witness Ledger from the validated G1 adapters to G2.

Each G2 arm generates candidates from its own G1 adapter, records them in a
new hash-chained ledger linked to the corresponding G1 records, applies the
same arm-specific selection policy, trains a new LoRA adapter on top of that
arm's G1 adapter, and evaluates on the unchanged held-out Marketplace set.

G1 artifacts are read-only. G2 outputs are written to a separate directory.
"""
from __future__ import annotations

import argparse
import collections
import gc
import hashlib
import json
import os
import platform
import random
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from witness_ledger.dataset import load_jsonl, resolve_db_paths
from witness_ledger.hf_backend import HuggingFaceCausalAdapter, train_lora_generation
from witness_ledger.ledger import WitnessLedger
from witness_ledger.metrics import calculate_metrics
from witness_ledger.prompts import build_prompt, gold_target
from witness_ledger.reporting import (
    ARMS, METRICS, paired_task_changes, per_category_metrics, write_json_atomic,
)
from witness_ledger.selection import (
    select_naive_confidence, select_verified_success, select_witness_preserving,
)
from witness_ledger.verifier import verify_candidate
from run_hf_experiment import evaluate, file_sha256, release_model_memory


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path, default: Any = None) -> Any:
    if not path.is_file():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def write_state(out: Path, status: str, phase: str, details: dict[str, Any] | None = None) -> None:
    write_json_atomic(out / "run_state.json", {
        "project": "The Witness Ledger",
        "status": status,
        "phase": phase,
        "updated_at_utc": utc_now(),
        "details": details or {},
    })


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def build_environment() -> dict[str, Any]:
    import importlib.metadata
    try:
        import torch
        cuda = torch.cuda.is_available()
        devices = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] if cuda else []
        capability = [list(torch.cuda.get_device_capability(i)) for i in range(torch.cuda.device_count())] if cuda else []
        torch_version = torch.__version__
    except ImportError:
        cuda, devices, capability, torch_version = False, [], [], None
    versions = {}
    for package in ("transformers", "peft", "accelerate", "safetensors", "huggingface_hub", "lm-format-enforcer"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cuda_available": cuda,
        "cuda_devices": devices,
        "cuda_compute_capability": capability,
        "training_precision": "fp16" if cuda else "fp32",
        "torch_version": torch_version,
        "package_versions": versions,
    }


def _load_parent_run(parent_dir: Path) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    required = [
        "run_config.json", "data_manifest.json", "run_summary.json",
        "G0/evaluation.json", "G0/metrics.json",
    ]
    missing = [name for name in required if not (parent_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Parent G1 run is incomplete; missing: {missing}")
    config = read_json(parent_dir / "run_config.json")
    manifest = read_json(parent_dir / "data_manifest.json")
    summary = read_json(parent_dir / "run_summary.json")
    if config.get("generations") != 1:
        raise RuntimeError("The parent run must be the validated G0-to-G1 run (generations=1).")
    if summary.get("comparison_status") != "complete":
        raise RuntimeError("The parent G1 run does not have a completed comparative evaluation.")
    if not manifest.get("split_separation_verified"):
        raise RuntimeError("The parent data manifest does not confirm train/validation/test separation.")
    g0_rows = read_json(parent_dir / "G0/evaluation.json")
    test_ids = set(manifest.get("test_task_ids", []))
    train_ids = set(manifest.get("train_task_ids", []))
    if len(g0_rows) != len(test_ids) or {r.get("task_id") for r in g0_rows} != test_ids:
        raise RuntimeError("Parent G0 evaluation does not match the held-out test IDs.")
    if train_ids & test_ids:
        raise RuntimeError("Parent training/test IDs overlap.")
    for arm in ARMS:
        g1_dir = parent_dir / arm / "G1"
        for relative in ("ledger.jsonl", "adapter/adapter_model.safetensors", "evaluation.json", "training_result.json", "arm_summary.json"):
            if not (g1_dir / relative).is_file():
                raise FileNotFoundError(f"Parent {arm}/G1 is missing {relative}.")
        ledger = WitnessLedger(g1_dir / "ledger.jsonl")
        valid, message = ledger.verify_chain()
        records = ledger.read_all()
        by_task = {r.get("task_id"): r for r in records}
        if not valid or len(records) != len(train_ids) or set(by_task) != train_ids:
            raise RuntimeError(f"Parent {arm}/G1 ledger invalid or incomplete: {message}")
        training = read_json(g1_dir / "training_result.json")
        if training.get("weights_changed") is not True or training.get("optimizer_steps") != config.get("max_steps"):
            raise RuntimeError(f"Parent {arm}/G1 training evidence is incomplete.")
        evaluation = read_json(g1_dir / "evaluation.json")
        if len(evaluation) != len(test_ids) or {r.get("task_id") for r in evaluation} != test_ids:
            raise RuntimeError(f"Parent {arm}/G1 evaluation does not match the held-out test IDs.")
    return config, manifest, g0_rows, [read_json(parent_dir / f"{arm}/G1/evaluation.json") for arm in ARMS]


def _candidate_target(response: Any) -> str:
    payload = response.to_dict()
    if payload.get("decision") == "invalid":
        return response.raw_text or ""
    fields = ("decision", "sql", "clarification", "evidence_note", "confidence")
    return json.dumps({key: payload.get(key) for key in fields}, ensure_ascii=False)


def generate_g2_candidates(
    arm: str,
    parent_dir: Path,
    out: Path,
    train_tasks: list[dict[str, Any]],
    model_id: str,
    revision: str,
    max_new_tokens: int,
    resume: bool,
) -> list[dict[str, Any]]:
    """Generate G2 candidates with this arm's own G1 adapter and preserve G1 lineage."""
    g1_dir = parent_dir / arm / "G1"
    g1_adapter = g1_dir / "adapter"
    g1_ledger = WitnessLedger(g1_dir / "ledger.jsonl")
    parent_valid, parent_message = g1_ledger.verify_chain()
    if not parent_valid:
        raise RuntimeError(f"Parent {arm}/G1 ledger invalid: {parent_message}")
    parent_by_task = {r["task_id"]: r for r in g1_ledger.read_all()}

    generation_dir = out / arm / "G2"
    generation_dir.mkdir(parents=True, exist_ok=True)
    ledger = WitnessLedger(generation_dir / "ledger.jsonl")
    valid, message = ledger.verify_chain()
    if not valid:
        raise RuntimeError(f"Existing {arm}/G2 ledger invalid: {message}")
    existing = ledger.read_all()
    by_task = {r.get("task_id"): r for r in existing}
    train_ids = {t["task_id"] for t in train_tasks}
    if len(by_task) != len(existing) or not set(by_task).issubset(train_ids):
        raise RuntimeError(f"Existing {arm}/G2 ledger has duplicate or non-training task IDs.")
    for task_id, record in by_task.items():
        if record.get("parent_record_id") != parent_by_task[task_id].get("record_hash"):
            raise RuntimeError(f"{arm}/G2 ledger has an incorrect G1 parent link for {task_id}.")

    if len(by_task) < len(train_tasks):
        write_state(out, "running", f"{arm}_G2_candidate_generation", {
            "records_saved": len(by_task), "records_expected": len(train_tasks),
        })
        parent = HuggingFaceCausalAdapter(
            model_id, revision, str(g1_adapter), max_new_tokens=max_new_tokens,
        )
        for index, task in enumerate(train_tasks):
            task_id = task["task_id"]
            if task_id in by_task:
                continue
            response = parent.generate(task)
            verification = verify_candidate(task, response)
            prior = parent_by_task[task_id]
            record = {
                "sample_id": f"{arm}-G2-{index:05d}",
                "task_id": task_id,
                "generation": "G2",
                "parent_generation": "G1",
                "model_revision": model_id + "@" + revision,
                "parent_adapter_sha256": file_sha256(g1_adapter / "adapter_model.safetensors"),
                "parent_record_id": prior["record_hash"],
                "category": task["category"],
                "prompt": task["question"],
                "candidate_response": response.to_dict(),
                "candidate_target": _candidate_target(response),
                "confidence": response.confidence,
                "verification": verification.to_dict(),
                "verifier_status": verification.outcome,
                "failure_type": verification.outcome if not verification.is_correct else None,
                "corrected_target": gold_target(task) if not verification.is_correct else None,
                "selection_policy": arm,
                "training_split": "train",
            }
            record = ledger.append(record)
            by_task[task_id] = record
            if len(by_task) % 4 == 0 or len(by_task) == len(train_tasks):
                write_json_atomic(generation_dir / "candidate_generation_status.json", {
                    "status": "in_progress",
                    "records_saved": len(by_task),
                    "records_expected": len(train_tasks),
                    "parent_generation": "G1",
                    "parent_adapter": str(g1_adapter),
                })
                print(f"[G2 CANDIDATES] {arm}: {len(by_task)}/{len(train_tasks)}", flush=True)
        del parent
        release_model_memory()

    ordered = [by_task[task["task_id"]] for task in train_tasks]
    valid, message = ledger.verify_chain()
    if not valid or len(ordered) != len(train_tasks):
        raise RuntimeError(f"{arm}/G2 candidate ledger incomplete or invalid: {message}")
    success_by_category = {
        category: sum(1 for r in ordered if r["category"] == category and r.get("verification", {}).get("is_correct"))
        for category in ("answerable", "ambiguous", "insufficient_information")
    }
    failure_by_category = {
        category: sum(1 for r in ordered if r["category"] == category and not r.get("verification", {}).get("is_correct"))
        for category in ("answerable", "ambiguous", "insufficient_information")
    }
    write_json_atomic(generation_dir / "candidate_generation_status.json", {
        "status": "complete", "records_saved": len(ordered), "records_expected": len(train_tasks),
        "parent_generation": "G1", "parent_adapter_sha256": file_sha256(g1_adapter / "adapter_model.safetensors"),
        "ledger_chain": {"valid": valid, "message": message},
        "verified_successes_by_category": success_by_category,
        "verified_failures_by_category": failure_by_category,
    })
    return ordered


def _selection_manifest(selected: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{
        "task_id": row["task_id"],
        "category": row["category"],
        "source": row["source"],
        "parent_record_id": row.get("parent_record_id"),
        "confidence": row.get("confidence"),
        "target_sha256": sha256_text(row["target"]),
        "target": row["target"],
    } for row in selected]


def _summarize_selection(selected: list[dict[str, Any]]) -> dict[str, Any]:
    counts = collections.Counter(row["category"] for row in selected)
    unique = {
        category: len({row["task_id"] for row in selected if row["category"] == category})
        for category in ("answerable", "ambiguous", "insufficient_information")
    }
    normalized = {category: counts.get(category, 0) for category in unique}
    return {
        "selected_count": len(selected),
        "selected_counts_by_category": normalized,
        "unique_task_counts_by_category": unique,
        "replacement_rows_by_category": {category: normalized[category] - unique[category] for category in unique},
        "selection_sources": dict(collections.Counter(row["source"] for row in selected)),
        "selection_sources_by_category": {
            category: dict(collections.Counter(row["source"] for row in selected if row["category"] == category))
            for category in unique
        },
    }


def _write_g2_comparison(out: Path, parent_dir: Path, g0_rows: list[dict[str, Any]], g1_rows_by_arm: dict[str, list[dict[str, Any]]], g2_rows_by_arm: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    entries: list[dict[str, Any]] = []
    baseline = calculate_metrics(g0_rows)
    entries.append({
        "condition": "G0 baseline", "arm": "baseline", "generation": "G0",
        "metrics": baseline, "per_category_metrics": per_category_metrics(g0_rows),
        "delta_vs_g0": {m: 0.0 if baseline.get(m) is not None else None for m in METRICS},
        "paired_vs_g0": None, "paired_vs_parent_generation": None,
    })
    for arm in ARMS:
        for generation, rows in (("G1", g1_rows_by_arm[arm]), ("G2", g2_rows_by_arm[arm])):
            metrics = calculate_metrics(rows)
            entries.append({
                "condition": f"{arm} {generation}", "arm": arm, "generation": generation,
                "metrics": metrics, "per_category_metrics": per_category_metrics(rows),
                "delta_vs_g0": {
                    m: metrics.get(m) - baseline.get(m)
                    if metrics.get(m) is not None and baseline.get(m) is not None else None
                    for m in METRICS
                },
                "paired_vs_g0": paired_task_changes(g0_rows, rows),
                "paired_vs_parent_generation": (
                    paired_task_changes(g1_rows_by_arm[arm], rows) if generation == "G2" else None
                ),
            })
    result = {
        "project": "The Witness Ledger",
        "status": "complete",
        "parent_g1_run": str(parent_dir),
        "metric_source": "raw saved G0, G1 and G2 evaluation rows; recomputed during G2 continuation",
        "scope": "G0 baseline, validated G1 parents, and one G2 continuation per arm; one seed; descriptive comparison only.",
        "metrics": list(METRICS),
        "rows": entries,
    }
    write_json_atomic(out / "g0_g1_g2_comparison.json", result)
    fields = ["condition", "n", *METRICS, *(f"delta_{m}_vs_g0" for m in METRICS)]
    import csv
    with (out / "g0_g1_g2_comparison.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for entry in entries:
            row = {"condition": entry["condition"], "n": entry["metrics"].get("n")}
            row.update({m: entry["metrics"].get(m) for m in METRICS})
            row.update({f"delta_{m}_vs_g0": entry["delta_vs_g0"].get(m) for m in METRICS})
            writer.writerow(row)
    lines = [
        "# The Witness Ledger — G0/G1/G2 Continuation Comparison", "",
        "**Status:** Complete only after `validate_g2_continuation.py` passes.", "",
        "Metrics are recomputed from raw held-out Marketplace evaluation rows. Values are descriptive; this is one seed and 30 test tasks, not a significance test.", "",
        "| Condition | n | Decision accuracy | Execution accuracy | Correct abstention | False-answer | Over-abstention | Brier | ECE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for entry in entries:
        m = entry["metrics"]
        vals = [m.get(k) for k in ("decision_accuracy", "execution_accuracy", "correct_abstention_rate", "false_answer_rate", "over_abstention_rate", "brier_score", "ece")]
        fmt = lambda x: "—" if x is None else f"{x:.3f}"
        lines.append("| " + " | ".join([entry["condition"], str(m.get("n")), *[fmt(v) for v in vals]]) + " |")
    lines += ["", "## Per-category metrics", ""]
    for entry in entries:
        lines += [f"### {entry['condition']}", "", "| Category | n | Decision accuracy | Execution accuracy | Correct abstention | False-answer |", "|---|---:|---:|---:|---:|---:|"]
        for category, m in entry["per_category_metrics"].items():
            lines.append("| " + " | ".join([
                category, str(m.get("n")), fmt(m.get("decision_accuracy")), fmt(m.get("execution_accuracy")),
                fmt(m.get("correct_abstention_rate")), fmt(m.get("false_answer_rate")),
            ]) + " |")
        lines.append("")
    lines += ["## G1-to-G2 paired transitions", ""]
    for entry in entries:
        paired = entry.get("paired_vs_parent_generation")
        if not paired:
            continue
        trans = paired["verified_task_correctness_transitions"]
        sql = paired["answerable_sql_transitions"]
        false = paired["non_answerable_false_answer_transitions"]
        lines += [
            f"### {entry['condition']}", "",
            f"- Paired held-out tasks: {paired['n_paired']}.",
            f"- Correctness: {trans['improved']} improved, {trans['regressed']} regressed, {trans['unchanged_correct']} unchanged correct, {trans['unchanged_incorrect']} unchanged incorrect.",
            f"- Answerable SQL: {sql['improved']} improved, {sql['regressed']} regressed, {sql['unchanged_correct']} unchanged correct, {sql['unchanged_incorrect']} unchanged incorrect.",
            f"- Non-answerable false answers: {false['reduced']} reduced, {false['increased']} increased, {false['unchanged']} unchanged.", "",
        ]
    lines += [
        "## Interpretation safeguards", "",
        "- G2 is trained from each arm's own G1 adapter; it is not retrained from the base model.",
        "- Each G2 arm uses fresh G1-generated candidates from the original training split. Held-out Marketplace test tasks are evaluation-only.",
        "- Category composition and replacement sampling are recorded; equal row counts do not imply equal unique examples or target-token counts.",
        "- One seed and 30 held-out tasks support descriptive observations only. No statistical-significance claim is made.",
        "- A G2 continuation tests persistence through one additional update; it does not establish indefinite alignment invariance.", "",
    ]
    (out / "g0_g1_g2_comparison.md").write_text("\n".join(lines), encoding="utf-8")
    return result


def run() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent-run-dir", default="results/accelerated_run_04")
    parser.add_argument("--data-dir", default="data/accelerated_v3")
    parser.add_argument("--output-dir", default="results/g2_continuation_01")
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=18)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=2)
    parser.add_argument("--checkpoint-every-steps", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    parent_dir = Path(args.parent_run_dir).resolve()
    parent_validator = ROOT / "scripts/validate_accelerated_run.py"
    parent_check = subprocess.run(
        [sys.executable, str(parent_validator), "--run-dir", str(parent_dir)],
        cwd=ROOT, capture_output=True, text=True,
    )
    if parent_check.returncode != 0:
        raise RuntimeError(
            "The G1 parent run did not pass its independent validator; G2 was not started.\n"
            + (parent_check.stdout + parent_check.stderr)[-3000:]
        )
    data_dir = Path(args.data_dir).resolve()
    out = Path(args.output_dir).resolve()
    parent_config, parent_manifest, g0_rows, g1_rows_list = _load_parent_run(parent_dir)
    model_id = parent_config["model_id"]
    revision = parent_config["model_revision"]
    max_new_tokens = args.max_new_tokens or int(parent_config.get("max_new_tokens", 384))

    train_tasks_loaded = resolve_db_paths(load_jsonl(data_dir / "train.jsonl"), data_dir)
    validation_tasks = resolve_db_paths(load_jsonl(data_dir / "validation.jsonl"), data_dir)
    test_tasks = resolve_db_paths(load_jsonl(data_dir / "test.jsonl"), data_dir)
    train_by_id = {task["task_id"]: task for task in train_tasks_loaded}
    if set(train_by_id) != set(parent_manifest.get("train_task_ids", [])):
        raise RuntimeError("Current training data task IDs differ from the validated G1 parent run.")
    # Preserve the exact G1 train-split order so the G2 manifest and lineage
    # records can be compared byte-for-byte by task ID against their parent.
    train_tasks = [train_by_id[task_id] for task_id in parent_manifest["train_task_ids"]]
    train_ids = [t["task_id"] for t in train_tasks]
    if {t["task_id"] for t in test_tasks} != set(parent_manifest.get("test_task_ids", [])):
        raise RuntimeError("Current held-out test IDs differ from the validated G1 parent run.")
    if set(train_ids) & {t["task_id"] for t in test_tasks}:
        raise RuntimeError("Train/test task leakage detected.")
    if args.max_steps < 1 or args.checkpoint_every_steps < 1:
        raise SystemExit("Training step and checkpoint values must be positive.")

    out.mkdir(parents=True, exist_ok=True)
    # Archive the exact G2 execution code with the backed-up run for reproducibility.
    source_snapshot = out / "source_snapshot"
    source_snapshot.mkdir(parents=True, exist_ok=True)
    source_files = {
        "run_g2_continuation.py": ROOT / "scripts/run_g2_continuation.py",
        "run_g2_with_hub_backup.py": ROOT / "scripts/run_g2_with_hub_backup.py",
        "validate_g2_continuation.py": ROOT / "scripts/validate_g2_continuation.py",
        "g2_continuation_protocol.md": ROOT / "docs/g2_continuation_protocol.md",
    }
    source_manifest = {}
    for name, source_path in source_files.items():
        if source_path.is_file():
            destination = source_snapshot / name
            shutil.copy2(source_path, destination)
            source_manifest[name] = file_sha256(destination)
    write_json_atomic(source_snapshot / "source_manifest.json", source_manifest)

    config = {
        "project": "The Witness Ledger", "generation": "G2", "parent_generation": "G1",
        "parent_run_dir": str(parent_dir), "model_id": model_id, "model_revision": revision,
        "data_dir": str(data_dir), "output_dir": str(out), "train_examples": len(train_tasks),
        "validation_examples": len(validation_tasks), "test_examples": len(test_tasks),
        "max_train_examples": len(train_tasks), "max_steps": args.max_steps,
        "max_length": args.max_length, "max_new_tokens": max_new_tokens,
        "learning_rate": args.learning_rate, "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "checkpoint_every_steps": args.checkpoint_every_steps, "seed": args.seed,
        "selection_fraction_overall": 0.5, "witness_failure_fraction": 0.5,
        "selection_protocol": "same matched-overall-quota-v4 policy as G1, applied to each arm's own G1-generated G2 candidate pool",
        "parent_adapter_policy": "each G2 adapter is fine-tuned from the corresponding arm's saved G1 adapter",
        "resume_requested": bool(args.resume),
    }
    config_path = out / "run_config.json"
    if config_path.exists():
        previous = read_json(config_path)
        stable = [k for k in config if k != "resume_requested"]
        if not args.resume:
            raise SystemExit(f"G2 output directory already exists: {out}. Use --resume only for this exact run.")
        mismatches = [k for k in stable if previous.get(k) != config.get(k)]
        if mismatches:
            raise SystemExit(f"Cannot resume G2 with changed configuration fields: {mismatches}")
    else:
        write_json_atomic(config_path, config)

    if not (out / "environment.json").exists():
        write_json_atomic(out / "environment.json", build_environment())
    environment = read_json(out / "environment.json")
    if environment.get("cuda_available") is not True:
        raise SystemExit("CUDA is unavailable. Select a GPU runtime before running G2.")

    data_manifest = {
        "parent_data_manifest": str(parent_dir / "data_manifest.json"),
        "train_task_ids": train_ids,
        "validation_task_ids": [t["task_id"] for t in validation_tasks],
        "test_task_ids": [t["task_id"] for t in test_tasks],
        "test_schema_family": parent_manifest.get("test_schema_family", "marketplace"),
        "split_separation_verified": True,
    }
    manifest_path = out / "data_manifest.json"
    if manifest_path.exists() and read_json(manifest_path) != data_manifest:
        raise RuntimeError("G2 data manifest differs from the restored continuation run.")
    write_json_atomic(manifest_path, data_manifest)

    summary = read_json(out / "run_summary.json", None) or {
        "project": "The Witness Ledger", "parent_run_dir": str(parent_dir),
        "G0": calculate_metrics(g0_rows), "G1": {}, "G2": {},
        "arms": {},
    }
    if not summary.get("G1"):
        for arm, rows in zip(ARMS, g1_rows_list):
            summary["G1"][arm] = calculate_metrics(rows)

    write_state(out, "running", "initialised", {"parent_run": str(parent_dir), "resume": args.resume})
    tasks_by_id = {task["task_id"]: task for task in train_tasks}
    candidates_by_arm: dict[str, list[dict[str, Any]]] = {}

    # Generate all three G2 candidate pools before training any arm. This makes
    # the feasibility check global and prevents spending training budget on a
    # run that cannot complete the three-arm comparison.
    for arm in ARMS:
        candidates_by_arm[arm] = generate_g2_candidates(
            arm, parent_dir, out, train_tasks, model_id, revision, max_new_tokens, args.resume,
        )

    feasibility = {}
    for arm, records in candidates_by_arm.items():
        successes = sum(bool(r.get("verification", {}).get("is_correct")) for r in records)
        failures = len(records) - successes
        feasibility[arm] = {"candidate_count": len(records), "verified_successes": successes, "verified_failures": failures}
    write_json_atomic(out / "g2_selection_feasibility.json", feasibility)
    if feasibility["verified_success"]["verified_successes"] == 0:
        raise RuntimeError("G2 verified-success arm has no independently verified G1 outputs in its candidate pool. No G2 training arms were started.")
    if feasibility["witness_ledger"]["verified_successes"] == 0 or feasibility["witness_ledger"]["verified_failures"] == 0:
        raise RuntimeError("G2 witness arm requires at least one verified success and one verified failure to preserve the mixed success/correction treatment. No G2 training arms were started.")

    selectors = {
        "naive_confidence": lambda rows: select_naive_confidence(rows, None, args.seed, fraction=0.5),
        "verified_success": lambda rows: select_verified_success(rows, None, args.seed, fraction=0.5),
        "witness_ledger": lambda rows: select_witness_preserving(
            rows, tasks_by_id, per_category=None, seed=args.seed, fraction=0.5, failure_fraction=0.5,
        ),
    }

    g1_rows_by_arm = dict(zip(ARMS, g1_rows_list))
    g2_rows_by_arm: dict[str, list[dict[str, Any]]] = {}
    lineage_edges: list[dict[str, Any]] = []

    for arm_index, arm in enumerate(ARMS):
        generation_dir = out / arm / "G2"
        generation_dir.mkdir(parents=True, exist_ok=True)
        ledger = WitnessLedger(generation_dir / "ledger.jsonl")
        valid, message = ledger.verify_chain()
        if not valid:
            raise RuntimeError(f"{arm}/G2 ledger invalid: {message}")
        candidates = ledger.read_all()
        by_task = {r["task_id"]: r for r in candidates}
        if len(by_task) != len(train_tasks):
            raise RuntimeError(f"{arm}/G2 candidate count differs from training split.")
        selected = selectors[arm](candidates)
        desired_count = max(1, (len(train_tasks) + 1) // 2)
        if len(selected) != desired_count:
            raise RuntimeError(f"{arm}/G2 selected {len(selected)} rows; expected {desired_count}.")
        selection_manifest = _selection_manifest(selected)
        training_rows = [{"prompt": build_prompt(tasks_by_id[row["task_id"]]), "target": row["target"]} for row in selected]
        write_json_atomic(generation_dir / "selection_manifest.json", selection_manifest)
        write_json_atomic(generation_dir / "selected_training_rows.json", training_rows)
        write_json_atomic(generation_dir / "selection_summary.json", _summarize_selection(selected))

        parent_adapter = parent_dir / arm / "G1" / "adapter"
        adapter_dir = generation_dir / "adapter"
        training_result_path = generation_dir / "training_result.json"
        training_result = read_json(training_result_path)
        if training_result is None:
            write_state(out, "running", f"{arm}_G2_training", {"selected_examples": len(training_rows), "parent_adapter": str(parent_adapter)})
            training_result = train_lora_generation(
                model_id, revision, training_rows, adapter_dir,
                parent_adapter=str(parent_adapter), epochs=1.0, learning_rate=args.learning_rate,
                max_steps=args.max_steps, max_length=args.max_length,
                gradient_accumulation_steps=args.gradient_accumulation_steps,
                checkpoint_every_steps=args.checkpoint_every_steps,
                resume=args.resume, seed=args.seed + 1,
            )
            training_result["parent_adapter"] = str(parent_adapter)
            training_result["parent_adapter_sha256"] = file_sha256(parent_adapter / "adapter_model.safetensors")
            training_result["generation"] = "G2"
            write_json_atomic(training_result_path, training_result)
        if training_result.get("weights_changed") is not True or training_result.get("optimizer_steps") != args.max_steps:
            raise RuntimeError(f"{arm}/G2 training evidence does not confirm the requested update.")

        evaluation_path = generation_dir / "evaluation.json"
        successor = HuggingFaceCausalAdapter(
            model_id, revision, str(adapter_dir), max_new_tokens=max_new_tokens,
        )
        metrics, rows = evaluate(successor, test_tasks, evaluation_path, resume=args.resume)
        del successor
        release_model_memory()
        g2_rows_by_arm[arm] = rows

        valid, message = ledger.verify_chain()
        if not valid:
            raise RuntimeError(f"{arm}/G2 ledger integrity failed: {message}")
        selected_counts = _summarize_selection(selected)
        arm_summary = {
            "metrics": metrics,
            "training": training_result,
            "candidate_count": len(candidates),
            **selected_counts,
            "selection_protocol": "matched overall example count; G2 candidates generated from this arm's own G1 adapter",
            "parent_adapter": str(parent_adapter),
            "parent_adapter_sha256": file_sha256(parent_adapter / "adapter_model.safetensors"),
            "parent_lineage_linked_samples": sum(bool(r.get("parent_record_id")) for r in candidates),
            "ledger_chain": {"valid": valid, "message": message},
            "adapter_file_hashes": {
                p.name: file_sha256(p) for p in adapter_dir.glob("adapter_model.*") if p.is_file()
            },
        }
        write_json_atomic(generation_dir / "arm_summary.json", arm_summary)
        summary["G2"][arm] = metrics
        summary.setdefault("arms", {}).setdefault(arm, {})["G2"] = arm_summary

        for record in candidates:
            lineage_edges.append({
                "arm": arm, "generation": "G1->G2", "task_id": record["task_id"],
                "parent_record_id": record.get("parent_record_id"),
                "child_record_id": record.get("record_hash"),
            })
        write_json_atomic(out / "lineage_edges.json", lineage_edges)
        summary["updated_at_utc"] = utc_now()
        write_json_atomic(out / "run_summary.json", summary)
        print(f"[COMPLETE] {arm}/G2: {metrics}", flush=True)

    comparison = _write_g2_comparison(out, parent_dir, g0_rows, g1_rows_by_arm, g2_rows_by_arm)
    if comparison.get("status") != "complete":
        raise RuntimeError("G0/G1/G2 comparison generation failed.")
    summary["comparison_status"] = "complete"
    summary["scope"] = "G0 baseline, validated G1 parents and one G2 continuation per arm; one seed; descriptive comparison only."
    summary["completed_at_utc"] = utc_now()
    write_json_atomic(out / "run_summary.json", summary)
    write_state(out, "completed", "all_three_g2_arms_evaluated", {
        "completed_arms": list(ARMS), "g2_rows_per_arm": len(test_tasks), "optimizer_steps_per_arm": args.max_steps,
    })
    print("\nTHE WITNESS LEDGER G2 CONTINUATION COMPLETED. Run scripts/validate_g2_continuation.py before interpreting results.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    # The outer backup wrapper passes only runner args to this script.
    run()


if __name__ == "__main__":
    try:
        main()
    except BaseException as exc:
        # Preserve state whenever the output directory was configured.
        try:
            if "--output-dir" in sys.argv:
                idx = sys.argv.index("--output-dir")
                path = Path(sys.argv[idx + 1])
                if not path.is_absolute():
                    path = ROOT / path
                if (path / "run_config.json").exists():
                    write_state(path, "failed", "runner_exception", {"error_type": type(exc).__name__, "error": str(exc)})
        except Exception:
            pass
        raise
