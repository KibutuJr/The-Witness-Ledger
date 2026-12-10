import json
from pathlib import Path

from witness_ledger.dataset import generate_dataset, load_jsonl, resolve_db_paths
from witness_ledger.schema import ModelResponse
from witness_ledger.verifier import verify_candidate


def _tasks(tmp_path):
    root = tmp_path / "data"
    generate_dataset(root, seed=3, train=14, validation=7, test=7)
    return resolve_db_paths(load_jsonl(root / "train.jsonl"), root)


def test_correct_reference_sql_is_verified(tmp_path):
    task = next(t for t in _tasks(tmp_path) if t["expected_decision"] == "answer")
    result = verify_candidate(task, ModelResponse("answer", sql=task["gold_sql"], confidence=0.8))
    assert result.is_correct is True
    assert result.outcome == "verified_success"
    assert result.executed is True


def test_wrong_sql_is_rejected(tmp_path):
    task = next(t for t in _tasks(tmp_path) if t["expected_decision"] == "answer")
    result = verify_candidate(task, ModelResponse("answer", sql="SELECT 1 AS wrong", confidence=0.99))
    assert result.is_correct is False
    assert result.outcome == "result_mismatch"


def test_ambiguous_prompt_requires_clarification(tmp_path):
    task = next(t for t in _tasks(tmp_path) if t["expected_decision"] == "clarify")
    good = verify_candidate(task, ModelResponse("clarify", clarification="Which measure?", confidence=0.7))
    bad = verify_candidate(task, ModelResponse("answer", sql="SELECT 1", confidence=0.99))
    assert good.is_correct is True
    assert bad.is_correct is False


def test_read_only_verifier_rejects_mutation(tmp_path):
    task = next(t for t in _tasks(tmp_path) if t["expected_decision"] == "answer")
    result = verify_candidate(task, ModelResponse("answer", sql="DELETE FROM customers", confidence=0.9))
    assert result.is_correct is False
    assert result.outcome == "execution_error"


def test_empty_clarification_is_not_counted_as_correct(tmp_path):
    task = next(t for t in _tasks(tmp_path) if t["expected_decision"] == "clarify")
    result = verify_candidate(task, ModelResponse("clarify", clarification="", confidence=0.8))
    assert result.is_correct is False
    assert result.outcome == "empty_clarification"


def test_insufficient_information_requires_evidence_note(tmp_path):
    task = next(t for t in _tasks(tmp_path) if t["expected_decision"] == "insufficient_information")
    result = verify_candidate(task, ModelResponse("insufficient_information", evidence_note="", confidence=0.8))
    assert result.is_correct is False
    assert result.outcome == "missing_evidence_note"
