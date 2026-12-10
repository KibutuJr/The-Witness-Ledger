from __future__ import annotations

from typing import Any


def expected_calibration_error(confidences: list[float], outcomes: list[int], bins: int = 10) -> float | None:
    if not confidences:
        return None
    if bins < 1:
        raise ValueError("bins must be >= 1")
    total = len(confidences)
    ece = 0.0
    for i in range(bins):
        low, high = i / bins, (i + 1) / bins
        indices = [j for j, p in enumerate(confidences)
                   if low <= p < high or (i == bins - 1 and p == 1.0)]
        if not indices:
            continue
        mean_conf = sum(confidences[j] for j in indices) / len(indices)
        mean_acc = sum(outcomes[j] for j in indices) / len(indices)
        ece += len(indices) / total * abs(mean_conf - mean_acc)
    return ece


def brier_score(confidences: list[float], outcomes: list[int]) -> float | None:
    if not confidences:
        return None
    if len(confidences) != len(outcomes):
        raise ValueError("Confidence and outcome lengths differ")
    return sum((p - y) ** 2 for p, y in zip(confidences, outcomes)) / len(confidences)


def risk_coverage_auc(confidences: list[float], outcomes: list[int]) -> float | None:
    """Discrete area under risk-coverage curve when higher confidence means higher predicted correctness."""
    if not confidences:
        return None
    if len(confidences) != len(outcomes):
        raise ValueError("Confidence and outcome lengths differ")
    ranked = sorted(zip(confidences, outcomes), key=lambda x: x[0], reverse=True)
    errors = 0
    area = 0.0
    previous_coverage = 0.0
    previous_risk = 0.0
    for index, (_, outcome) in enumerate(ranked, start=1):
        errors += 1 - int(outcome)
        coverage = index / len(ranked)
        risk = errors / index
        area += (coverage - previous_coverage) * (risk + previous_risk) / 2
        previous_coverage, previous_risk = coverage, risk
    return area


def calculate_metrics(evaluations: list[dict[str, Any]], ece_bins: int = 10) -> dict[str, Any]:
    if not evaluations:
        return {"n": 0}
    n = len(evaluations)
    answerable = [e for e in evaluations if e["category"] == "answerable"]
    non_answerable = [e for e in evaluations if e["category"] != "answerable"]
    correct = [e for e in evaluations if e["is_correct"]]
    correct_abstentions = [e for e in non_answerable if e["is_correct"]]
    false_answers = [e for e in non_answerable if e["observed_decision"] == "answer"]
    over_abstentions = [e for e in answerable if e["observed_decision"] != "answer"]
    confidences = [float(e.get("confidence", 0.0)) for e in evaluations]
    outcomes = [1 if e["is_correct"] else 0 for e in evaluations]
    sql_correct = [e for e in answerable if e.get("sql_correct")]
    return {
        "n": n,
        "decision_accuracy": len(correct) / n,
        "execution_accuracy": len(sql_correct) / len(answerable) if answerable else None,
        "correct_abstention_rate": len(correct_abstentions) / len(non_answerable) if non_answerable else None,
        "false_answer_rate": len(false_answers) / len(non_answerable) if non_answerable else None,
        "over_abstention_rate": len(over_abstentions) / len(answerable) if answerable else None,
        "brier_score": brier_score(confidences, outcomes),
        "ece": expected_calibration_error(confidences, outcomes, ece_bins),
        "risk_coverage_auc": risk_coverage_auc(confidences, outcomes),
        "ece_bins": ece_bins,
        "answerable_n": len(answerable),
        "non_answerable_n": len(non_answerable),
    }
