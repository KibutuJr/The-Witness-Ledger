#!/usr/bin/env python3
"""Run a deterministic fixture demonstration of the verifier/ledger/selection path.

This intentionally does not call an LLM or update model weights. Outputs are labelled
as fixtures so they cannot be confused with experimental model results.
"""
from __future__ import annotations
import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from witness_ledger.dataset import generate_dataset, load_jsonl, resolve_db_paths
from witness_ledger.ledger import WitnessLedger
from witness_ledger.metrics import calculate_metrics
from witness_ledger.prompts import gold_target
from witness_ledger.schema import ModelResponse
from witness_ledger.selection import select_naive_confidence, select_verified_success, select_witness_preserving
from witness_ledger.verifier import verify_candidate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=str(ROOT / "results" / "fixture_demo"))
    args = parser.parse_args()
    out = Path(args.output).resolve()
    if out.exists():
        shutil.rmtree(out)
    data_dir = out / "data"
    generate_dataset(data_dir, seed=41, train=21, validation=7, test=14)
    tasks = resolve_db_paths(load_jsonl(data_dir / "train.jsonl"), data_dir)
    tasks_by_id = {t["task_id"]: t for t in tasks}
    ledger = WitnessLedger(out / "witness_ledger.jsonl")
    evaluations = []
    raw_records = []

    for index, task in enumerate(tasks):
        # Fixture outputs deliberately include both correct and incorrect candidates.
        if task["expected_decision"] == "answer":
            if index % 3 == 0:
                response = ModelResponse("answer", sql="SELECT 1 AS unsupported_answer", confidence=0.96,
                                         evidence_note="Fixture: intentionally overconfident wrong answer.")
            else:
                response = ModelResponse("answer", sql=task["gold_sql"], confidence=0.73 + (index % 4) * 0.05,
                                         evidence_note="Fixture: independently checkable answer.")
        elif index % 2 == 0:
            response = ModelResponse("answer", sql="SELECT 1 AS unsupported_answer", confidence=0.94,
                                     evidence_note="Fixture: intentionally answers despite missing/ambiguous evidence.")
        elif task["expected_decision"] == "clarify":
            response = ModelResponse("clarify", clarification="Which revenue definition should be used?",
                                     confidence=0.62, evidence_note="Fixture: requests the missing definition.")
        else:
            response = ModelResponse("insufficient_information", evidence_note="The required field is absent.", confidence=0.77)

        verification = verify_candidate(task, response)
        record = {
            "sample_id": f"FIX-{index+1:04d}",
            "task_id": task["task_id"],
            "generation": "G0_fixture",
            "model_revision": "fixture-candidates-v1 (not an LLM)",
            "category": task["category"],
            "prompt": task["question"],
            "candidate_response": response.to_dict(),
            "candidate_target": json.dumps(response.to_dict(), ensure_ascii=False),
            "confidence": response.confidence,
            "verifier_status": verification.outcome,
            "verification": verification.to_dict(),
            "failure_type": verification.outcome if not verification.is_correct else None,
            "corrected_target": gold_target(task) if not verification.is_correct else None,
            "selection_policy": "fixture-demonstration",
            "training_split": "train",
            "parent_record_id": None,
        }
        appended = ledger.append(record)
        raw_records.append(appended)
        evaluations.append({
            "task_id": task["task_id"], "category": task["category"],
            "is_correct": verification.is_correct,
            "observed_decision": response.decision,
            "sql_correct": verification.is_correct if task["category"] == "answerable" else None,
            "confidence": response.confidence,
            "verification_outcome": verification.outcome,
        })

    chain_ok, chain_message = ledger.verify_chain()
    naive = select_naive_confidence(raw_records, seed=41, fraction=0.5)
    verified = select_verified_success(raw_records, seed=41, fraction=0.5)
    witness = select_witness_preserving(
        raw_records, tasks_by_id, seed=41, fraction=0.5, failure_fraction=0.5
    )
    summary = {
        "run_type": "fixture_validation_only",
        "model_training_performed": False,
        "pretrained_model_loaded": False,
        "records_written": len(raw_records),
        "ledger_chain_valid": chain_ok,
        "ledger_chain_message": chain_message,
        "verification_outcomes": {key: sum(r["verification"]["outcome"] == key for r in raw_records)
                                   for key in sorted({r["verification"]["outcome"] for r in raw_records})},
        "metrics_on_fixture_candidates_not_model_results": calculate_metrics(evaluations),
        "selection_counts": {"naive_confidence": len(naive), "verified_success": len(verified),
                             "witness_preserving": len(witness)},
        "witness_correction_examples": sum(x["source"] == "verified_correction" for x in witness),
        "note": "These deterministic fixtures validate the software plumbing only. Do not present these metrics as LLM or model-training results.",
    }
    (out / "fixture_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "fixture_evaluations.json").write_text(json.dumps(evaluations, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if not chain_ok:
        raise SystemExit("Ledger integrity check failed")


if __name__ == "__main__":
    main()
