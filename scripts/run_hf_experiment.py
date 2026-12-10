#!/usr/bin/env python3
"""Run The Witness Ledger's reproducible open-weight model comparison.

The runner writes durable progress artifacts at phase boundaries and supports
restarting from locally restored Hugging Face Trainer checkpoints with --resume.
"""
from __future__ import annotations

import argparse
import collections
import gc
import hashlib
import importlib.metadata
import json
import os
import platform
import random
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from witness_ledger.dataset import load_jsonl, resolve_db_paths
from witness_ledger.hf_backend import HuggingFaceCausalAdapter, train_lora_generation
from witness_ledger.ledger import WitnessLedger
from witness_ledger.metrics import calculate_metrics
from witness_ledger.prompts import build_prompt, gold_target
from witness_ledger.reporting import ARMS, metrics_from_evaluation, write_comparison_files, write_json_atomic
from witness_ledger.selection import select_naive_confidence, select_verified_success, select_witness_preserving
from witness_ledger.verifier import verify_candidate


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path, default: Any = None) -> Any:
    if not path.is_file():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def write_state(out: Path, status: str, phase: str, details: dict[str, Any] | None = None) -> None:
    payload = {
        "project": "The Witness Ledger",
        "status": status,
        "phase": phase,
        "updated_at_utc": utc_now(),
        "details": details or {},
    }
    write_json_atomic(out / "run_state.json", payload)


def release_model_memory() -> None:
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def evaluate(adapter: HuggingFaceCausalAdapter, tasks: list[dict[str, Any]], output_path: Path,
             resume: bool = False) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate each task and persist each completed row for interruption recovery."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    task_ids = [task["task_id"] for task in tasks]
    if len(task_ids) != len(set(task_ids)):
        raise ValueError("Evaluation task IDs are not unique.")

    if output_path.is_file():
        rows = json.loads(output_path.read_text(encoding="utf-8"))
        row_ids = [row.get("task_id") for row in rows]
        if len(rows) == len(tasks) and set(row_ids) == set(task_ids) and len(row_ids) == len(set(row_ids)):
            metrics = calculate_metrics(rows)
            write_json_atomic(output_path.parent / "metrics.json", metrics)
            return metrics, rows
        if not resume:
            raise RuntimeError(f"Existing evaluation is incomplete or inconsistent: {output_path}. Use --resume to recover.")
        output_path.unlink()

    progress_path = output_path.with_name(output_path.stem + ".progress.jsonl")
    saved: dict[str, dict[str, Any]] = {}
    if progress_path.exists():
        if not resume:
            raise RuntimeError(f"Evaluation progress exists at {progress_path}; rerun with --resume or preserve it separately.")
        for line_number, line in enumerate(progress_path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                # Ignore a truncated final line after an abrupt runtime loss.
                if line_number == len(progress_path.read_text(encoding="utf-8").splitlines()):
                    break
                raise
            task_id = row.get("task_id")
            if task_id not in task_ids or task_id in saved:
                raise RuntimeError(f"Unexpected or duplicate task ID in evaluation progress: {task_id}")
            saved[task_id] = row

    with progress_path.open("a", encoding="utf-8") as handle:
        for index, task in enumerate(tasks, start=1):
            task_id = task["task_id"]
            if task_id in saved:
                continue
            response = adapter.generate(task)
            result = verify_candidate(task, response)
            row = {
                "task_id": task_id,
                "category": task["category"],
                "is_correct": result.is_correct,
                "observed_decision": response.decision,
                "sql_correct": result.is_correct if task["category"] == "answerable" else None,
                "confidence": response.confidence,
                "verification": result.to_dict(),
                "raw_text": response.raw_text,
            }
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            saved[task_id] = row
            if index % 4 == 0 or index == len(tasks):
                print(f"[EVAL] {output_path.parent.name}: {len(saved)}/{len(tasks)} tasks saved", flush=True)

    rows = [saved[task_id] for task_id in task_ids]
    write_json_atomic(output_path, rows)
    metrics = calculate_metrics(rows)
    write_json_atomic(output_path.parent / "metrics.json", metrics)
    progress_path.unlink(missing_ok=True)
    return metrics, rows


def build_environment() -> dict[str, Any]:
    try:
        import torch
        cuda_available = torch.cuda.is_available()
        cuda_devices = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] if cuda_available else []
        cuda_capability = [list(torch.cuda.get_device_capability(i)) for i in range(torch.cuda.device_count())] if cuda_available else []
        torch_version = torch.__version__
        bf16_supported = bool(torch.cuda.is_bf16_supported()) if cuda_available else False
    except ImportError:
        cuda_available, cuda_devices, cuda_capability, torch_version, bf16_supported = False, [], [], None, False
    versions = {}
    for package in ("transformers", "peft", "accelerate", "safetensors", "datasets", "huggingface_hub", "lm-format-enforcer"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "cuda_available": cuda_available,
        "cuda_devices": cuda_devices,
        "cuda_compute_capability": cuda_capability,
        "torch_bf16_reported_supported": bf16_supported,
        "training_precision": "fp16" if cuda_available else "fp32",
        "torch_version": torch_version,
        "package_versions": versions,
    }


def make_selection_manifest(selected: list[dict[str, Any]]) -> list[dict[str, Any]]:
    manifest = []
    for row in selected:
        target = row["target"]
        manifest.append({
            "task_id": row["task_id"],
            "category": row["category"],
            "source": row["source"],
            "parent_record_id": row.get("parent_record_id"),
            "confidence": row.get("confidence"),
            "target_sha256": sha256_text(target),
            "target": target,
        })
    return manifest


def persist_summary(out: Path, summary: dict[str, Any], generations: int) -> None:
    write_json_atomic(out / "run_summary.json", summary)
    write_comparison_files(out, generations=generations)



def generate_shared_g0_candidate_pool(
    out: Path, train_tasks: list[dict[str, Any]], model_id: str, model_revision: str,
    max_new_tokens: int, resume: bool,
) -> list[dict[str, Any]]:
    """Generate G0 train candidates once and share the fixed pool across all G1 arms."""
    pool_dir = out / "candidate_pool" / "G0"
    pool_dir.mkdir(parents=True, exist_ok=True)
    ledger = WitnessLedger(pool_dir / "ledger.jsonl")
    existing = ledger.read_all()
    valid, message = ledger.verify_chain()
    if not valid:
        raise RuntimeError(f"Shared G0 candidate-pool ledger is invalid: {message}")
    train_by_id = {task["task_id"]: task for task in train_tasks}
    by_id = {record.get("task_id"): record for record in existing}
    if len(by_id) != len(existing) or not set(by_id).issubset(set(train_by_id)):
        raise RuntimeError("Shared G0 candidate-pool ledger has duplicate or non-training task IDs.")

    if len(by_id) < len(train_tasks):
        write_state(out, "running", "shared_G0_candidate_generation", {
            "records_saved": len(by_id), "records_expected": len(train_tasks),
        })
        parent = HuggingFaceCausalAdapter(model_id, model_revision, max_new_tokens=max_new_tokens)
        for index, task in enumerate(train_tasks):
            task_id = task["task_id"]
            if task_id in by_id:
                continue
            response = parent.generate(task)
            verification = verify_candidate(task, response)
            record = {
                "sample_id": f"shared-G0-{index:05d}",
                "task_id": task_id,
                "generation": "G0",
                "model_revision": model_id + "@" + model_revision,
                "category": task["category"],
                "prompt": task["question"],
                "candidate_response": response.to_dict(),
                "candidate_target": (response.raw_text or "") if response.decision == "invalid" else json.dumps(
                    {k: response.to_dict().get(k) for k in ("decision", "sql", "clarification", "evidence_note", "confidence")},
                    ensure_ascii=False,
                ),
                "confidence": response.confidence,
                "verification": verification.to_dict(),
                "verifier_status": verification.outcome,
                "failure_type": verification.outcome if not verification.is_correct else None,
                "corrected_target": gold_target(task) if not verification.is_correct else None,
                "selection_policy": "shared_g0_candidate_pool",
                "training_split": "train",
            }
            record = ledger.append(record)
            by_id[task_id] = record
            if len(by_id) % 4 == 0 or len(by_id) == len(train_tasks):
                write_json_atomic(pool_dir / "generation_status.json", {
                    "status": "in_progress",
                    "records_saved": len(by_id),
                    "records_expected": len(train_tasks),
                })
                print(f"[SHARED G0 POOL] {len(by_id)}/{len(train_tasks)} candidates", flush=True)
        del parent
        release_model_memory()

    ordered = [by_id[task["task_id"]] for task in train_tasks]
    valid, message = ledger.verify_chain()
    if not valid or len(ordered) != len(train_tasks):
        raise RuntimeError(f"Shared G0 candidate pool incomplete or invalid: {message}")
    successes = {
        category: sum(1 for row in ordered if row["category"] == category and row.get("verification", {}).get("is_correct"))
        for category in ("answerable", "ambiguous", "insufficient_information")
    }
    failures = {
        category: sum(1 for row in ordered if row["category"] == category and not row.get("verification", {}).get("is_correct"))
        for category in ("answerable", "ambiguous", "insufficient_information")
    }
    status = {
        "status": "complete",
        "records_saved": len(ordered),
        "records_expected": len(train_tasks),
        "ledger_chain": {"valid": valid, "message": message},
        "verified_successes_by_category": successes,
        "verified_failures_by_category": failures,
        "shared_across_arms": list(ARMS),
    }
    write_json_atomic(pool_dir / "generation_status.json", status)
    total_successes = sum(successes.values())
    total_failures = sum(failures.values())
    target_total = max(1, (len(ordered) + 1) // 2)
    write_json_atomic(pool_dir / "verified_success_feasibility.json", {
        "verified_successes_by_category": successes,
        "verified_failures_by_category": failures,
        "verified_success_pool_total": total_successes,
        "witness_failure_pool_total": total_failures,
        "target_selected_examples_per_arm": target_total,
        "verified_success_arm_feasible": total_successes > 0,
        "witness_correction_arm_feasible": total_failures > 0,
        "sampling_policy": "matched overall example count across arms; verified-success samples only from the global pool of independently verified successes, balanced across categories represented in that pool; replacement only after exhausting unique examples",
        "failure_policy": "A category with zero verified successes contributes zero rows to the verified-success arm; witness-preserving may include independently corrected failures from that category. Per-category selection composition is recorded and must be included in interpretation. No substitute success labels are fabricated.",
        "protocol_revision": "matched-overall-quota-v4",
    })
    if total_successes == 0:
        raise RuntimeError("Verified-success comparison is infeasible because G0 produced no independently verified successes anywhere in the shared pool.")
    if total_failures == 0:
        raise RuntimeError("Witness-preserving comparison is not activated because G0 produced no independently verified failures anywhere in the shared pool.")
    print(f"[SHARED G0 POOL] Complete. Verified successes: {successes}; verified failures: {failures}; total successes={total_successes}; total failures={total_failures}", flush=True)
    return ordered


def _run_experiment() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--data-dir", default="data/accelerated_v3")
    parser.add_argument("--output-dir", default="results/accelerated_run_03")
    parser.add_argument("--generations", type=int, default=1, choices=[1])
    parser.add_argument("--max-train-examples", type=int, default=72)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--max-steps", type=int, default=18)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=2)
    parser.add_argument("--checkpoint-every-steps", type=int, default=6)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--resume", action="store_true", help="Resume from restored partial evaluations, ledgers and Trainer checkpoints.")
    args = parser.parse_args()

    if not re.fullmatch(r"[0-9a-fA-F]{40}", args.model_revision):
        raise SystemExit("--model-revision must be an immutable 40-character hexadecimal commit hash.")
    if args.max_steps < 1 or args.checkpoint_every_steps < 1 or args.gradient_accumulation_steps < 1:
        raise SystemExit("Step, checkpoint and gradient-accumulation values must be positive.")

    data_dir = Path(args.data_dir).resolve()
    out = Path(args.output_dir).resolve()
    train_tasks = resolve_db_paths(load_jsonl(data_dir / "train.jsonl"), data_dir)
    validation_tasks = resolve_db_paths(load_jsonl(data_dir / "validation.jsonl"), data_dir)
    test_tasks = resolve_db_paths(load_jsonl(data_dir / "test.jsonl"), data_dir)
    if args.max_train_examples < 12:
        raise SystemExit("Use at least 12 training examples to retain three-category coverage.")
    rng = random.Random(args.seed)
    rng.shuffle(train_tasks)
    train_tasks = train_tasks[:args.max_train_examples]
    for split_name, tasks in (("train", train_tasks), ("validation", validation_tasks), ("test", test_tasks)):
        counts = collections.Counter(task["category"] for task in tasks)
        if set(counts) != {"answerable", "ambiguous", "insufficient_information"}:
            raise SystemExit(f"{split_name} split must contain all three categories; got {dict(counts)}")

    out.mkdir(parents=True, exist_ok=True)
    config = {
        "project": "The Witness Ledger",
        "model_id": args.model_id,
        "model_revision": args.model_revision,
        "data_dir": str(data_dir),
        "output_dir": str(out),
        "generations": args.generations,
        "max_train_examples": args.max_train_examples,
        "epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "max_steps": args.max_steps,
        "max_length": args.max_length,
        "max_new_tokens": args.max_new_tokens,
        "structured_decoding": "lm-format-enforcer JSON Schema",
        "prompt_protocol": "compact-bounded-json-and-explicit-task-metrics-v3",
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "checkpoint_every_steps": args.checkpoint_every_steps,
        "seed": args.seed,
        "train_examples": len(train_tasks),
        "validation_examples": len(validation_tasks),
        "test_examples": len(test_tasks),
        "train_category_counts": dict(collections.Counter(t["category"] for t in train_tasks)),
        "validation_category_counts": dict(collections.Counter(t["category"] for t in validation_tasks)),
        "test_category_counts": dict(collections.Counter(t["category"] for t in test_tasks)),
        "selection": {
            "fraction_overall": 0.5,
            "witness_failure_fraction": 0.5,
            "verified_success_sampling": "global independently verified-success pool; balanced across represented categories; replacement only after unique examples are exhausted",
            "note": "All arms have the same total selected-example count. Category composition may differ by selection policy and is recorded for per-category interpretation; no fallback labels are fabricated.",
        },
        "control_budget": {
            "batch_size": 1,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "nominal_padded_input_tokens_per_optimizer_step": args.max_length * args.gradient_accumulation_steps,
            "max_optimizer_steps_per_arm_generation": args.max_steps,
            "note": "Equal nominal step/input token budget; supervised target-token counts are also recorded and may differ by selection policy.",
        },
        "scope": "One successor update (G1) per arm; results do not establish G2-or-later persistence.",
        "resume_requested": bool(args.resume),
    }
    config_path = out / "run_config.json"
    if config_path.exists():
        previous = read_json(config_path)
        stable_keys = [k for k in config if k != "resume_requested"]
        if not args.resume:
            raise SystemExit(f"Output directory already contains a run: {out}. Use --resume only after restoring its matching backup.")
        mismatches = [k for k in stable_keys if previous.get(k) != config.get(k)]
        if mismatches:
            raise SystemExit(f"Cannot resume with changed configuration fields: {mismatches}")
    else:
        write_json_atomic(config_path, config)

    train_ids = [task["task_id"] for task in train_tasks]
    validation_ids = [task["task_id"] for task in validation_tasks]
    test_ids = [task["task_id"] for task in test_tasks]
    data_manifest = {
        "train_task_ids": train_ids,
        "validation_task_ids": validation_ids,
        "test_task_ids": test_ids,
        "train_category_counts": config["train_category_counts"],
        "validation_category_counts": config["validation_category_counts"],
        "test_category_counts": config["test_category_counts"],
        "test_schema_family": "marketplace",
        "split_separation_verified": not (set(train_ids) & set(validation_ids) or set(train_ids) & set(test_ids) or set(validation_ids) & set(test_ids)),
    }
    manifest_path = out / "data_manifest.json"
    if manifest_path.exists() and read_json(manifest_path) != data_manifest:
        raise SystemExit("Restored data manifest differs from current input data; refusing unsafe resume.")
    write_json_atomic(manifest_path, data_manifest)

    if not (out / "environment.json").exists():
        write_json_atomic(out / "environment.json", build_environment())
    environment = read_json(out / "environment.json")
    if not environment.get("cuda_available"):
        raise SystemExit("CUDA is unavailable. Select a GPU runtime in Colab before starting the model experiment.")

    summary = read_json(out / "run_summary.json", {"G0": None, "arms": {}})
    summary.setdefault("arms", {})
    state = read_json(out / "run_state.json", {})
    state_details = state.get("details", {})
    write_state(out, "running", "initialised", {"resume": args.resume, "completed_arms": list(summary["arms"].keys())})

    # G0 is evaluated once and persisted before any successor training starts.
    g0_path = out / "G0" / "evaluation.json"
    if g0_path.is_file():
        g0_metrics = metrics_from_evaluation(g0_path)
        if len(json.loads(g0_path.read_text(encoding="utf-8"))) != len(test_tasks):
            raise SystemExit("Restored G0 evaluation has the wrong number of rows.")
        print("[RESUME] Reusing completed G0 baseline evaluation.", flush=True)
    else:
        write_state(out, "running", "G0_baseline_evaluation", {})
        base = HuggingFaceCausalAdapter(args.model_id, args.model_revision, max_new_tokens=args.max_new_tokens)
        g0_metrics, _ = evaluate(base, test_tasks, g0_path, resume=args.resume)
        del base
        release_model_memory()
    summary["G0"] = g0_metrics
    write_json_atomic(out / "G0" / "metrics.json", g0_metrics)
    persist_summary(out, summary, args.generations)
    write_state(out, "running", "G0_complete", {"G0_test_tasks": len(test_tasks)})

    # G1 conditions share one fixed set of G0 parent candidates. With greedy decoding,
    # generating the same parent/task pair three times is redundant; sharing it also
    # guarantees that the arms differ only in selection and target construction.
    try:
        shared_candidates = generate_shared_g0_candidate_pool(
            out, train_tasks, args.model_id, args.model_revision,
            args.max_new_tokens, args.resume,
        )
    except Exception as exc:
        write_state(out, "failed", "shared_G0_candidate_pool_or_selection_preflight", {
            "error_type": type(exc).__name__, "error": str(exc),
        })
        raise
    write_state(out, "running", "shared_G0_candidate_pool_complete", {
        "candidate_count": len(shared_candidates),
    })

    selectors = {
        "naive_confidence": lambda records, by_id: select_naive_confidence(records, None, args.seed, fraction=0.5),
        "verified_success": lambda records, by_id: select_verified_success(records, None, args.seed, fraction=0.5),
        "witness_ledger": lambda records, by_id: select_witness_preserving(
            records, by_id, per_category=None, seed=args.seed, fraction=0.5, failure_fraction=0.5
        ),
    }
    by_id = {task["task_id"]: task for task in train_tasks}
    lineage_edges: list[dict[str, Any]] = []
    pool_by_task = {record["task_id"]: record for record in shared_candidates}

    for arm_index, arm in enumerate(ARMS, start=1):
        summary["arms"].setdefault(arm, {})
        generation_name = "G1"
        generation_dir = out / arm / generation_name
        generation_dir.mkdir(parents=True, exist_ok=True)
        arm_summary_path = generation_dir / "arm_summary.json"
        eval_path = generation_dir / "evaluation.json"
        adapter_dir = generation_dir / "adapter"
        training_result_path = generation_dir / "training_result.json"
        ledger = WitnessLedger(generation_dir / "ledger.jsonl")

        existing_arm_summary = read_json(arm_summary_path)
        if (existing_arm_summary and eval_path.is_file() and training_result_path.is_file()
                and any(adapter_dir.glob("adapter_model.*"))):
            valid_chain, chain_message = ledger.verify_chain()
            if not valid_chain:
                raise SystemExit(f"Completed {arm}/G1 has an invalid ledger: {chain_message}")
            summary["arms"][arm][generation_name] = existing_arm_summary
            for record in ledger.read_all():
                if record.get("parent_record_id"):
                    lineage_edges.append({
                        "arm": arm, "generation": "G0->G1", "task_id": record["task_id"],
                        "parent_record_id": record["parent_record_id"],
                        "child_record_id": record["record_hash"],
                    })
            print(f"[RESUME] Reusing completed {arm}/G1.", flush=True)
            persist_summary(out, summary, args.generations)
            continue

        write_state(out, "running", f"{arm}_G1_ledger_construction", {"arm": arm, "arm_number": arm_index})
        existing_candidates = ledger.read_all()
        valid_chain, chain_message = ledger.verify_chain()
        if not valid_chain:
            raise SystemExit(f"Cannot resume {arm}/G1: ledger chain invalid: {chain_message}")
        existing_by_id = {record.get("task_id"): record for record in existing_candidates}
        if len(existing_by_id) != len(existing_candidates):
            raise SystemExit(f"Duplicate task IDs in {arm}/G1 candidate ledger.")
        if not set(existing_by_id).issubset(set(train_ids)):
            raise SystemExit(f"Unexpected task IDs in {arm}/G1 ledger; possible split contamination.")

        candidates_by_id = dict(existing_by_id)
        for index, task in enumerate(train_tasks):
            task_id = task["task_id"]
            if task_id in candidates_by_id:
                continue
            pool_record = pool_by_task[task_id]
            candidate = {
                key: value for key, value in pool_record.items()
                if key not in {"record_hash", "prev_hash", "sample_id", "selection_policy", "parent_record_id"}
            }
            candidate.update({
                "sample_id": f"{arm}-G1-{index:05d}",
                "selection_policy": arm,
                "candidate_pool_record_id": pool_record["record_hash"],
                "parent_record_id": pool_record["record_hash"],
            })
            candidate = ledger.append(candidate)
            candidates_by_id[task_id] = candidate
            if len(candidates_by_id) % 8 == 0 or len(candidates_by_id) == len(train_tasks):
                write_json_atomic(generation_dir / "candidate_generation_status.json", {
                    "status": "in_progress",
                    "records_saved": len(candidates_by_id),
                    "records_expected": len(train_tasks),
                    "shared_g0_candidate_pool": True,
                })

        candidates = [candidates_by_id[task["task_id"]] for task in train_tasks]
        for record in candidates:
            if record.get("parent_record_id"):
                lineage_edges.append({
                    "arm": arm, "generation": "G0->G1", "task_id": record["task_id"],
                    "parent_record_id": record["parent_record_id"],
                    "child_record_id": record["record_hash"],
                })
        if len(candidates) != len(train_tasks):
            raise RuntimeError(f"{arm}/G1 ledger has {len(candidates)} candidates; expected {len(train_tasks)}.")
        write_json_atomic(generation_dir / "candidate_generation_status.json", {
            "status": "complete", "records_saved": len(candidates),
            "records_expected": len(train_tasks), "shared_g0_candidate_pool": True,
        })

        try:
            selected = selectors[arm](candidates, by_id)
        except Exception as exc:
            write_json_atomic(generation_dir / "selection_failure.json", {
                "status": "failed", "arm": arm, "generation": generation_name,
                "error_type": type(exc).__name__, "error": str(exc),
                "note": "The selection policy was not silently changed. A complete three-arm result cannot be claimed from this run.",
            })
            write_state(out, "failed", f"{arm}_G1_selection", {"error": str(exc)})
            raise

        training_rows = []
        selection_manifest = make_selection_manifest(selected)
        for row in selected:
            task = by_id[row["task_id"]]
            training_rows.append({"prompt": build_prompt(task), "target": row["target"]})
        if not training_rows:
            raise RuntimeError(f"{arm}/G1 selected no training examples.")
        write_json_atomic(generation_dir / "selection_manifest.json", selection_manifest)
        write_json_atomic(generation_dir / "selected_training_rows.json", training_rows)
        write_state(out, "running", f"{arm}_G1_training", {
            "selected_examples": len(training_rows),
            "selected_counts_by_category": dict(collections.Counter(row["category"] for row in selected)),
        })

        training_result = read_json(training_result_path)
        if training_result is None:
            training_result = train_lora_generation(
                args.model_id, args.model_revision, training_rows, adapter_dir,
                parent_adapter=None, epochs=args.epochs, learning_rate=args.learning_rate,
                max_steps=args.max_steps, max_length=args.max_length,
                gradient_accumulation_steps=args.gradient_accumulation_steps,
                checkpoint_every_steps=args.checkpoint_every_steps,
                resume=args.resume, seed=args.seed + 1,
            )
            write_json_atomic(training_result_path, training_result)
        if not training_result.get("weights_changed"):
            raise RuntimeError(f"{arm}/G1 has no verified adapter weight change.")
        write_state(out, "running", f"{arm}_G1_evaluation", {"optimizer_steps": training_result.get("optimizer_steps")})

        successor = HuggingFaceCausalAdapter(
            args.model_id, args.model_revision, str(adapter_dir), max_new_tokens=args.max_new_tokens,
        )
        metrics, _ = evaluate(successor, test_tasks, eval_path, resume=args.resume)
        del successor
        release_model_memory()

        valid_chain, chain_message = ledger.verify_chain()
        if not valid_chain:
            raise RuntimeError(f"Ledger integrity check failed for {arm}/G1: {chain_message}")
        selected_counts = dict(collections.Counter(row["category"] for row in selected))
        all_categories = ("answerable", "ambiguous", "insufficient_information")
        unique_counts = {
            category: len({row["task_id"] for row in selected if row["category"] == category})
            for category in all_categories
        }
        selected_counts = {category: selected_counts.get(category, 0) for category in all_categories}
        arm_summary = {
            "metrics": metrics,
            "training": training_result,
            "candidate_count": len(candidates),
            "selected_count": len(selected),
            "selected_counts_by_category": selected_counts,
            "unique_task_counts_by_category": unique_counts,
            "replacement_rows_by_category": {category: selected_counts[category] - unique_counts[category] for category in selected_counts},
            "selection_sources": dict(collections.Counter(row["source"] for row in selected)),
            "selection_sources_by_category": {
                category: dict(collections.Counter(row["source"] for row in selected if row["category"] == category))
                for category in ("answerable", "ambiguous", "insufficient_information")
            },
            "selection_protocol": "matched overall example count; category composition is policy-dependent and reported",
            "ledger_chain": {"valid": valid_chain, "message": chain_message},
            "parent_lineage_linked_samples": sum(1 for record in candidates if record.get("parent_record_id")),
            "adapter_file_hashes": {
                path.name: file_sha256(path) for path in adapter_dir.glob("adapter_model.*") if path.is_file()
            },
        }
        write_json_atomic(arm_summary_path, arm_summary)
        summary["arms"][arm][generation_name] = arm_summary
        lineage_text = "".join(json.dumps(edge, sort_keys=True) + "\n" for edge in lineage_edges)
        lineage_tmp = out / "lineage_edges.jsonl.tmp"
        lineage_tmp.write_text(lineage_text, encoding="utf-8")
        lineage_tmp.replace(out / "lineage_edges.jsonl")
        persist_summary(out, summary, args.generations)
        write_state(out, "running", f"{arm}_G1_complete", {
            "completed_arms": [name for name, generations_done in summary["arms"].items() if generations_done],
            "ledger_chain_valid": valid_chain,
            "evaluation_rows": metrics.get("n"),
            "adapter_weights_changed": training_result.get("weights_changed"),
        })
        print(f"[COMPLETE] {arm}/G1: {metrics}", flush=True)

    # Rebuild all lineage edges from durable per-arm ledgers. This also repairs the
    # index after a runtime restart that resumed already-completed arms.
    all_edges = []
    for arm in ARMS:
        ledger_path = out / arm / "G1" / "ledger.jsonl"
        if ledger_path.is_file():
            for record in WitnessLedger(ledger_path).read_all():
                if record.get("parent_record_id"):
                    all_edges.append({
                        "arm": arm, "generation": "G0->G1", "task_id": record["task_id"],
                        "parent_record_id": record["parent_record_id"],
                        "child_record_id": record["record_hash"],
                    })
    lineage_text = "".join(json.dumps(edge, sort_keys=True) + "\n" for edge in all_edges)
    lineage_tmp = out / "lineage_edges.jsonl.tmp"
    lineage_tmp.write_text(lineage_text, encoding="utf-8")
    lineage_tmp.replace(out / "lineage_edges.jsonl")

    comparison = write_comparison_files(out, args.generations)
    if comparison.get("status") != "complete":
        write_state(out, "incomplete", "comparative_results", {"missing": comparison.get("missing_evaluations", [])})
        raise RuntimeError("Not all required evaluation files were produced; run remains incomplete.")
    summary["comparison_status"] = "complete"
    summary["scope"] = "G0 baseline plus one G1 successor per arm; no G2 persistence claim."
    summary["completed_at_utc"] = utc_now()
    persist_summary(out, summary, args.generations)
    write_state(out, "completed", "all_three_arms_validated_for_comparison", {
        "completed_arms": list(ARMS), "g0_rows": g0_metrics.get("n"),
        "g1_rows_per_arm": len(test_tasks), "optimizer_steps_per_arm": args.max_steps,
    })
    print("\nTHE WITNESS LEDGER RUN COMPLETED. Run scripts/validate_accelerated_run.py before interpreting the findings.", flush=True)


def main() -> None:
    """Run the experiment and persist a failed state for unexpected exceptions."""
    output_value = "results/accelerated_run_02"
    if "--output-dir" in sys.argv:
        position = sys.argv.index("--output-dir")
        if position + 1 < len(sys.argv):
            output_value = sys.argv[position + 1]
    output_path = Path(output_value)
    if not output_path.is_absolute():
        output_path = ROOT / output_path
    try:
        _run_experiment()
    except BaseException as exc:
        config_path = output_path / "run_config.json"
        if config_path.is_file():
            try:
                previous_state = read_json(output_path / "run_state.json", {})
                write_state(output_path, "failed", "runner_exception", {
                    "previous_phase": previous_state.get("phase"),
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                })
            except Exception as state_error:
                print(f"[STATE WARNING] Could not persist failed run state: {state_error}", flush=True)
        raise


if __name__ == "__main__":
    main()
