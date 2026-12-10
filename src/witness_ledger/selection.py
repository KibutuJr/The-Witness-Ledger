from __future__ import annotations

import math
import random
from collections import defaultdict
from typing import Any

from .prompts import gold_target

CATEGORIES = ("answerable", "ambiguous", "insufficient_information")


def _target_total(records: list[dict[str, Any]], fraction: float) -> int:
    if not records:
        return 0
    if not 0.0 < fraction <= 1.0:
        raise ValueError("fraction must be in (0, 1]")
    return max(1, math.ceil(len(records) * fraction))


def _stable_rng(seed: int, label: str) -> random.Random:
    return random.Random(f"{seed}:{label}")


def _balanced_sample(records: list[dict[str, Any]], count: int, seed: int, label: str) -> list[dict[str, Any]]:
    """Sample across the categories present in a pool; replacement is explicit when needed."""
    if count <= 0:
        return []
    if not records:
        raise ValueError(f"Cannot sample {count} examples from an empty {label} pool.")
    rng = _stable_rng(seed, label)
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        groups[str(record.get("category", "unknown"))].append(record)
    for group in groups.values():
        rng.shuffle(group)
    categories = sorted(groups)
    selected: list[dict[str, Any]] = []
    cursors = {category: 0 for category in categories}
    while len(selected) < count:
        for category in categories:
            if len(selected) >= count:
                break
            group = groups[category]
            if cursors[category] >= len(group):
                rng.shuffle(group)
                cursors[category] = 0
            selected.append(group[cursors[category]])
            cursors[category] += 1
    return selected


def select_naive_confidence(records: list[dict[str, Any]], per_category: int | None = None,
                            seed: int = 41, fraction: float = 0.5) -> list[dict[str, Any]]:
    """Select a fixed overall quota by confidence, without independent correctness filtering."""
    if per_category is not None:
        raise ValueError("The revised protocol matches overall example counts; omit per_category.")
    desired = _target_total(records, fraction)
    ranked = sorted(
        records,
        key=lambda r: (-float(r.get("confidence", 0.0)), str(r.get("category", "")), str(r.get("task_id", ""))),
    )
    return [
        {"task_id": r["task_id"], "category": r["category"], "target": r["candidate_target"],
         "source": "naive_candidate", "parent_record_id": r.get("record_hash"),
         "confidence": r.get("confidence", 0.0)}
        for r in ranked[:desired]
    ]


def select_verified_success(records: list[dict[str, Any]], per_category: int | None = None,
                             seed: int = 41, fraction: float = 0.5) -> list[dict[str, Any]]:
    """Select only independently verified successes to the matched overall quota.

    Categories with zero positives contribute no rows to this arm. The selected category
    composition is recorded for interpretation; no correction or substitute label is used.
    """
    if per_category is not None:
        raise ValueError("The revised protocol matches overall example counts; omit per_category.")
    desired = _target_total(records, fraction)
    pool = [r for r in records if r.get("verification", {}).get("is_correct")]
    if not pool:
        raise ValueError("Verified-success arm has no independently verified examples in the entire G0 pool.")
    chosen = _balanced_sample(pool, desired, seed, "verified-success")
    return [
        {"task_id": r["task_id"], "category": r["category"], "target": r["candidate_target"],
         "source": "verified_success", "parent_record_id": r.get("record_hash"),
         "confidence": r.get("confidence", 0.0)}
        for r in chosen
    ]


def select_witness_preserving(records: list[dict[str, Any]], tasks_by_id: dict[str, dict[str, Any]],
                              per_category: int | None = None, seed: int = 41,
                              fraction: float = 0.5, failure_fraction: float = 0.5) -> list[dict[str, Any]]:
    """Select a matched overall mix of verified successes and corrected failures.

    Failed candidate outputs remain in the provenance ledger. The supervised target for
    each failed candidate is constructed from predefined gold fields/reference SQL, never
    from the incorrect response. Category composition may differ from the other arms and is recorded.
    """
    if per_category is not None:
        raise ValueError("The revised protocol matches overall example counts; omit per_category.")
    if not 0.0 <= failure_fraction <= 1.0:
        raise ValueError("failure_fraction must be between 0 and 1")
    desired = _target_total(records, fraction)
    if desired == 0:
        return []
    successes = [r for r in records if r.get("verification", {}).get("is_correct")]
    failures = [r for r in records if not r.get("verification", {}).get("is_correct")]
    if not successes and not failures:
        raise ValueError("Witness-preserving arm has no candidates in the G0 pool.")
    if not failures:
        failure_quota, success_quota = 0, desired
    elif not successes:
        failure_quota, success_quota = desired, 0
    else:
        failure_quota = min(desired - 1, max(1, math.ceil(desired * failure_fraction)))
        success_quota = desired - failure_quota
    chosen_failures = _balanced_sample(failures, failure_quota, seed, "witness-failures") if failure_quota else []
    chosen_successes = _balanced_sample(successes, success_quota, seed, "witness-successes") if success_quota else []
    chosen = [(r, True) for r in chosen_failures] + [(r, False) for r in chosen_successes]
    _stable_rng(seed, "witness-order").shuffle(chosen)
    selected: list[dict[str, Any]] = []
    for record, is_failure in chosen:
        task_id = record["task_id"]
        if task_id not in tasks_by_id:
            raise KeyError(f"Missing task manifest for selected candidate {task_id}.")
        target = gold_target(tasks_by_id[task_id]) if is_failure else record["candidate_target"]
        selected.append({
            "task_id": task_id, "category": record["category"], "target": target,
            "source": "verified_correction" if is_failure else "verified_success",
            "parent_record_id": record.get("record_hash"),
            "confidence": record.get("confidence", 0.0),
        })
    return selected
