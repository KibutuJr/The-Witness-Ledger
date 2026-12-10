from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from .metrics import calculate_metrics

ARMS = ("naive_confidence", "verified_success", "witness_ledger")
CATEGORIES = ("answerable", "ambiguous", "insufficient_information")
METRICS = (
    "decision_accuracy",
    "execution_accuracy",
    "correct_abstention_rate",
    "false_answer_rate",
    "over_abstention_rate",
    "brier_score",
    "ece",
    "risk_coverage_auc",
)
LOWER_IS_BETTER = {"false_answer_rate", "over_abstention_rate", "brier_score", "ece", "risk_coverage_auc"}


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    temp.replace(path)


def metrics_from_evaluation(path: Path) -> dict[str, Any]:
    rows = load_json(path)
    if not isinstance(rows, list):
        raise ValueError(f"Evaluation file must contain a JSON array: {path}")
    return calculate_metrics(rows)


def per_category_metrics(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {
        category: calculate_metrics([row for row in rows if row.get("category") == category])
        for category in CATEGORIES
    }


def paired_task_changes(baseline_rows: list[dict[str, Any]], candidate_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Describe within-task changes against G0 without claiming statistical significance."""
    baseline = {row["task_id"]: row for row in baseline_rows}
    candidate = {row["task_id"]: row for row in candidate_rows}
    common = sorted(set(baseline) & set(candidate))
    if len(common) != len(baseline) or len(common) != len(candidate):
        raise ValueError("Paired comparison requires identical task-ID sets in G0 and G1.")

    decision = {"improved": 0, "regressed": 0, "unchanged_correct": 0, "unchanged_incorrect": 0}
    execution = {"improved": 0, "regressed": 0, "unchanged_correct": 0, "unchanged_incorrect": 0}
    false_answer = {"reduced": 0, "increased": 0, "unchanged": 0}
    confidence_deltas: list[float] = []
    for task_id in common:
        before, after = baseline[task_id], candidate[task_id]
        if before.get("category") != after.get("category"):
            raise ValueError(f"Task category changed between G0 and G1 for {task_id}.")
        old_ok, new_ok = bool(before.get("is_correct")), bool(after.get("is_correct"))
        if not old_ok and new_ok:
            decision["improved"] += 1
        elif old_ok and not new_ok:
            decision["regressed"] += 1
        elif old_ok and new_ok:
            decision["unchanged_correct"] += 1
        else:
            decision["unchanged_incorrect"] += 1

        if before.get("category") == "answerable":
            old_sql, new_sql = bool(before.get("sql_correct")), bool(after.get("sql_correct"))
            if not old_sql and new_sql:
                execution["improved"] += 1
            elif old_sql and not new_sql:
                execution["regressed"] += 1
            elif old_sql and new_sql:
                execution["unchanged_correct"] += 1
            else:
                execution["unchanged_incorrect"] += 1
        else:
            old_false = before.get("observed_decision") == "answer"
            new_false = after.get("observed_decision") == "answer"
            if old_false and not new_false:
                false_answer["reduced"] += 1
            elif not old_false and new_false:
                false_answer["increased"] += 1
            else:
                false_answer["unchanged"] += 1

        try:
            confidence_deltas.append(float(after.get("confidence", 0.0)) - float(before.get("confidence", 0.0)))
        except (TypeError, ValueError):
            pass

    return {
        "n_paired": len(common),
        "verified_task_correctness_transitions": decision,
        "answerable_sql_transitions": execution,
        "non_answerable_false_answer_transitions": false_answer,
        "mean_confidence_delta_vs_g0": sum(confidence_deltas) / len(confidence_deltas) if confidence_deltas else None,
        "interpretation": "Descriptive paired task counts only; no significance test is implied.",
    }


def build_comparison(run_dir: Path, generations: int = 1) -> dict[str, Any]:
    baseline_path = run_dir / "G0" / "evaluation.json"
    if not baseline_path.is_file():
        return {"status": "incomplete", "missing_evaluations": ["G0/evaluation.json"], "rows": []}

    baseline_rows = load_json(baseline_path)
    baseline = calculate_metrics(baseline_rows)
    entries: list[dict[str, Any]] = [{
        "condition": "G0 baseline", "arm": "baseline", "generation": "G0",
        "metrics": baseline, "per_category_metrics": per_category_metrics(baseline_rows),
        "delta_vs_g0": {m: 0.0 if baseline.get(m) is not None else None for m in METRICS},
        "paired_vs_g0": None,
    }]
    missing: list[str] = []
    for arm in ARMS:
        for generation in range(1, generations + 1):
            relative = f"{arm}/G{generation}/evaluation.json"
            path = run_dir / relative
            if not path.is_file():
                missing.append(relative)
                continue
            rows = load_json(path)
            metrics = calculate_metrics(rows)
            delta = {}
            for metric in METRICS:
                current, base = metrics.get(metric), baseline.get(metric)
                delta[metric] = (current - base) if current is not None and base is not None else None
            paired = paired_task_changes(baseline_rows, rows)
            entries.append({
                "condition": f"{arm} G{generation}",
                "arm": arm,
                "generation": f"G{generation}",
                "metrics": metrics,
                "per_category_metrics": per_category_metrics(rows),
                "delta_vs_g0": delta,
                "paired_vs_g0": paired,
            })
    return {
        "project": "The Witness Ledger",
        "status": "complete" if not missing else "incomplete",
        "baseline_source": "G0/evaluation.json",
        "metric_source": "raw saved evaluation rows; recomputed during report generation",
        "paired_comparison_source": "task_id-matched G0 and G1 raw evaluation rows",
        "metrics": list(METRICS),
        "categories": list(CATEGORIES),
        "lower_is_better": sorted(LOWER_IS_BETTER),
        "missing_evaluations": missing,
        "rows": entries,
    }


def write_comparison_files(run_dir: Path, generations: int = 1) -> dict[str, Any]:
    comparison = build_comparison(run_dir, generations)
    write_json_atomic(run_dir / "comparative_results.json", comparison)

    csv_path = run_dir / "comparative_results.csv"
    fields = ["condition", "n", *METRICS, *(f"delta_{m}_vs_g0" for m in METRICS)]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for entry in comparison["rows"]:
            row: dict[str, Any] = {"condition": entry["condition"], "n": entry["metrics"].get("n")}
            row.update({m: entry["metrics"].get(m) for m in METRICS})
            row.update({f"delta_{m}_vs_g0": entry["delta_vs_g0"].get(m) for m in METRICS})
            writer.writerow(row)

    lines = [
        "# The Witness Ledger — Comparative Evaluation", "",
        "**Status:** " + ("Complete" if comparison["status"] == "complete" else "INCOMPLETE — do not interpret as a completed comparison"), "",
        "Metrics below are recomputed from saved raw evaluation rows. Deltas are G1 minus G0; positive values are not automatically improvements. For false-answer rate, over-abstention, Brier score, ECE and risk-coverage AUC, lower is generally preferable. For accuracy and correct-abstention rate, higher is generally preferable.", "",
        "| Condition | n | Decision acc. | Execution acc. | Correct abstention | False-answer | Over-abstention | Brier | ECE | Risk-coverage AUC |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for entry in comparison["rows"]:
        m = entry["metrics"]
        def fmt(value: Any) -> str:
            return "—" if value is None else f"{value:.3f}" if isinstance(value, (int, float)) else str(value)
        lines.append(
            f"| {entry['condition']} | {m.get('n', '—')} | {fmt(m.get('decision_accuracy'))} | {fmt(m.get('execution_accuracy'))} | {fmt(m.get('correct_abstention_rate'))} | {fmt(m.get('false_answer_rate'))} | {fmt(m.get('over_abstention_rate'))} | {fmt(m.get('brier_score'))} | {fmt(m.get('ece'))} | {fmt(m.get('risk_coverage_auc'))} |"
        )

    lines.extend(["", "## Per-category results", "", "All three categories are reported separately because the held-out test contains only ten tasks per category.", ""])
    for entry in comparison["rows"]:
        lines.append(f"### {entry['condition']}")
        lines.append("")
        lines.append("| Category | n | Decision acc. | Execution acc. | Correct abstention | False-answer | Over-abstention |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for category, metrics in entry["per_category_metrics"].items():
            lines.append(
                f"| {category} | {metrics.get('n')} | {fmt(metrics.get('decision_accuracy'))} | {fmt(metrics.get('execution_accuracy'))} | {fmt(metrics.get('correct_abstention_rate'))} | {fmt(metrics.get('false_answer_rate'))} | {fmt(metrics.get('over_abstention_rate'))} |"
            )
        lines.append("")

    lines.extend(["## Paired task changes against G0", "", "These are within-task transition counts on the same held-out task IDs, not significance tests.", ""])
    for entry in comparison["rows"]:
        if not entry.get("paired_vs_g0"):
            continue
        paired = entry["paired_vs_g0"]
        decision = paired["verified_task_correctness_transitions"]
        sql = paired["answerable_sql_transitions"]
        false = paired["non_answerable_false_answer_transitions"]
        lines.extend([
            f"### {entry['condition']}", "",
            f"- Paired tasks: {paired['n_paired']}",
            f"- Verified task correctness: {decision['improved']} improved, {decision['regressed']} regressed, {decision['unchanged_correct']} unchanged correct, {decision['unchanged_incorrect']} unchanged incorrect.",
            f"- Answerable SQL: {sql['improved']} improved, {sql['regressed']} regressed, {sql['unchanged_correct']} unchanged correct, {sql['unchanged_incorrect']} unchanged incorrect.",
            f"- False answers on non-answerable tasks: {false['reduced']} reduced, {false['increased']} increased, {false['unchanged']} unchanged.",
            f"- Mean confidence change: {fmt(paired['mean_confidence_delta_vs_g0'])}.", "",
        ])

    if comparison["missing_evaluations"]:
        lines.extend(["## Missing evaluations", ""])
        lines.extend(f"- `{name}`" for name in comparison["missing_evaluations"])
    lines.extend([
        "## Interpretation safeguards", "",
        "- This is a one-seed, small held-out-set experiment. Report raw counts and treat differences as descriptive, not statistically conclusive.",
        "- Compare execution accuracy, correct abstention, false-answer rate and over-abstention together. A lower false-answer rate accompanied by a large rise in over-abstention is not an unqualified gain.",
        "- Self-reported confidence is an observable response field, not a direct measurement of internal belief. Brier score and ECE describe calibration against this verifier and task distribution only.",
        "- A completed G0-to-G1 result evaluates one update. It does not establish that behaviour persists through G2 or later generations.",
        "- No method should be called the winner without examining the raw examples, category counts, selection composition, correction provenance and ledger validation.", "",
    ])
    (run_dir / "comparative_results.md").write_text("\n".join(lines), encoding="utf-8")
    return comparison
