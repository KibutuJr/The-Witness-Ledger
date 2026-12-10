from __future__ import annotations

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import run_g2_continuation as g2
from witness_ledger.ledger import WitnessLedger
from witness_ledger.parsing import parse_response


def _task(task_id: str) -> dict:
    return {
        "task_id": task_id,
        "category": "insufficient_information",
        "question": "Calculate average income by region.",
        "expected_decision": "insufficient_information",
        "gold_sql": None,
        "gold_clarification": None,
        "gold_evidence_note": "Income data is absent from the supplied schema.",
        "db_path": "/unused-for-uncertainty-task.sqlite",
    }


class _FakeAdapter:
    def __init__(self, model_id, revision, adapter_path=None, max_new_tokens=384):
        self.adapter_path = adapter_path

    def generate(self, task):
        return parse_response(json.dumps({
            "decision": "insufficient_information",
            "sql": "",
            "clarification": "",
            "evidence_note": "Income data is absent from the supplied schema.",
            "confidence": 0.9,
        }))


def test_g2_selection_manifest_hashes_targets():
    selected = [{
        "task_id": "TRN-0001", "category": "answerable", "source": "verified_success",
        "parent_record_id": "abc", "confidence": 0.9, "target": '{"decision":"answer"}',
    }]
    manifest = g2._selection_manifest(selected)
    assert manifest[0]["target_sha256"] == g2.sha256_text(selected[0]["target"])
    assert manifest[0]["parent_record_id"] == "abc"


def test_g2_selection_summary_tracks_unique_and_replacement_rows():
    selected = [
        {"task_id": "TRN-1", "category": "answerable", "source": "verified_success"},
        {"task_id": "TRN-1", "category": "answerable", "source": "verified_success"},
        {"task_id": "TRN-2", "category": "ambiguous", "source": "verified_correction"},
    ]
    result = g2._summarize_selection(selected)
    assert result["selected_count"] == 3
    assert result["selected_counts_by_category"]["answerable"] == 2
    assert result["unique_task_counts_by_category"]["answerable"] == 1
    assert result["replacement_rows_by_category"]["answerable"] == 1


def test_g2_candidate_records_link_to_same_task_g1_parent(tmp_path, monkeypatch):
    parent_dir = tmp_path / "parent"
    out = tmp_path / "g2"
    arm = "naive_confidence"
    g1_dir = parent_dir / arm / "G1"
    (g1_dir / "adapter").mkdir(parents=True)
    (g1_dir / "adapter" / "adapter_model.safetensors").write_bytes(b"parent-adapter")
    tasks = [_task("TRN-0001"), _task("TRN-0002")]
    parent_ledger = WitnessLedger(g1_dir / "ledger.jsonl")
    parent_records = {}
    for i, task in enumerate(tasks):
        record = parent_ledger.append({"task_id": task["task_id"], "generation": "G1", "sample_id": f"g1-{i}"})
        parent_records[task["task_id"]] = record

    monkeypatch.setattr(g2, "HuggingFaceCausalAdapter", _FakeAdapter)
    monkeypatch.setattr(g2, "release_model_memory", lambda: None)

    records = g2.generate_g2_candidates(
        arm=arm,
        parent_dir=parent_dir,
        out=out,
        train_tasks=tasks,
        model_id="test/model",
        revision="a" * 40,
        max_new_tokens=32,
        resume=False,
    )

    assert len(records) == 2
    for record in records:
        assert record["generation"] == "G2"
        assert record["parent_generation"] == "G1"
        assert record["parent_record_id"] == parent_records[record["task_id"]]["record_hash"]
        assert record["verification"]["is_correct"] is True
    valid, message = WitnessLedger(out / arm / "G2" / "ledger.jsonl").verify_chain()
    assert valid, message
