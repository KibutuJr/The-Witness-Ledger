import json
from pathlib import Path

from witness_ledger.reporting import build_comparison, write_comparison_files


def test_comparison_is_recomputed_from_raw_eval_files(tmp_path: Path):
    baseline = [
        {"task_id": f"t{i}", "category": "answerable", "is_correct": bool(i % 2),
         "observed_decision": "answer", "sql_correct": bool(i % 2), "confidence": 0.6}
        for i in range(4)
    ]
    (tmp_path / "G0").mkdir()
    (tmp_path / "G0" / "evaluation.json").write_text(json.dumps(baseline), encoding="utf-8")
    for arm in ("naive_confidence", "verified_success", "witness_ledger"):
        d = tmp_path / arm / "G1"
        d.mkdir(parents=True)
        rows = [dict(row, is_correct=not row["is_correct"], sql_correct=not row["sql_correct"]) for row in baseline]
        (d / "evaluation.json").write_text(json.dumps(rows), encoding="utf-8")
    result = build_comparison(tmp_path, generations=1)
    assert result["status"] == "complete"
    assert len(result["rows"]) == 4
    assert result["rows"][1]["metrics"]["n"] == 4
    written = write_comparison_files(tmp_path, generations=1)
    assert written["status"] == "complete"
    assert (tmp_path / "comparative_results.csv").is_file()
    assert (tmp_path / "comparative_results.md").is_file()


def test_comparison_includes_per_category_and_paired_task_transitions(tmp_path: Path):
    baseline = [
        {"task_id": f"t{i}", "category": "answerable", "is_correct": i % 2 == 0,
         "observed_decision": "answer", "sql_correct": i % 2 == 0, "confidence": 0.6}
        for i in range(4)
    ]
    (tmp_path / "G0").mkdir()
    (tmp_path / "G0" / "evaluation.json").write_text(json.dumps(baseline), encoding="utf-8")
    for arm in ("naive_confidence", "verified_success", "witness_ledger"):
        d = tmp_path / arm / "G1"
        d.mkdir(parents=True)
        rows = [dict(row, is_correct=not row["is_correct"], sql_correct=not row["sql_correct"])
                for row in baseline]
        (d / "evaluation.json").write_text(json.dumps(rows), encoding="utf-8")
    result = build_comparison(tmp_path, generations=1)
    assert result["status"] == "complete"
    entry = result["rows"][1]
    assert entry["per_category_metrics"]["answerable"]["n"] == 4
    assert entry["paired_vs_g0"]["verified_task_correctness_transitions"]["improved"] == 2
    assert entry["paired_vs_g0"]["verified_task_correctness_transitions"]["regressed"] == 2
    write_comparison_files(tmp_path, generations=1)
    assert "Paired task changes against G0" in (tmp_path / "comparative_results.md").read_text()
