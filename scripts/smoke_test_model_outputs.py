#!/usr/bin/env python3
"""Small G0 output-format/decision preflight before the full accelerated run."""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from witness_ledger.dataset import load_jsonl, resolve_db_paths  # noqa: E402
from witness_ledger.hf_backend import HuggingFaceCausalAdapter  # noqa: E402
from witness_ledger.verifier import verify_candidate  # noqa: E402
from witness_ledger.parsing import extract_decision_prefix  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--data-dir", default="data/accelerated")
    parser.add_argument("--samples-per-category", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--output", default="results/g0_output_smoke_test.json")
    args = parser.parse_args()

    if args.samples_per_category < 1:
        raise SystemExit("--samples-per-category must be at least one.")
    data_dir = Path(args.data_dir).resolve()
    tasks = resolve_db_paths(load_jsonl(data_dir / "train.jsonl"), data_dir)
    grouped: dict[str, list[dict]] = defaultdict(list)
    for task in tasks:
        grouped[task["category"]].append(task)
    expected_categories = ("answerable", "ambiguous", "insufficient_information")
    if any(len(grouped[category]) < args.samples_per_category for category in expected_categories):
        raise SystemExit("The training split lacks enough examples in one or more categories.")

    rng = random.Random(args.seed)
    sample = []
    for category in expected_categories:
        sample.extend(rng.sample(grouped[category], args.samples_per_category))

    adapter = HuggingFaceCausalAdapter(
        args.model_id, args.model_revision, max_new_tokens=args.max_new_tokens
    )
    rows = []
    successes = {category: 0 for category in expected_categories}
    prefix_matches = {category: 0 for category in expected_categories}
    prefix_counts = {category: 0 for category in expected_categories}
    for index, task in enumerate(sample, start=1):
        response = adapter.generate(task)
        verification = verify_candidate(task, response)
        prefix_decision = extract_decision_prefix(response.raw_text or "")
        prefix_counts[task["category"]] += int(prefix_decision is not None)
        prefix_matches[task["category"]] += int(prefix_decision == task["expected_decision"])
        row = {
            "task_id": task["task_id"],
            "category": task["category"],
            "expected_decision": task["expected_decision"],
            "response": response.to_dict(),
            "decision_prefix_diagnostic": prefix_decision,
            "format_valid": response.decision != "invalid",
            "verification": verification.to_dict(),
        }
        rows.append(row)
        if verification.is_correct:
            successes[task["category"]] += 1
        print(
            f"[{index}/{len(sample)}] {task['category']}: "
            f"decision={response.decision}; prefix_decision={prefix_decision}; "
            f"format_valid={response.decision != 'invalid'}; "
            f"outcome={verification.outcome}; correct={verification.is_correct}",
            flush=True,
        )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({
        "model_id": args.model_id,
        "model_revision": args.model_revision,
        "samples_per_category": args.samples_per_category,
        "verified_successes_by_category": successes,
        "decision_prefix_matches_by_category": prefix_matches,
        "decision_prefix_observations_by_category": prefix_counts,
        "global_verified_success_pool_feasible": sum(successes.values()) > 0,
        "global_failure_pool_feasible": sum(
            1 for row in rows if not row["verification"].get("is_correct")
        ) > 0,
        "rows": rows,
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\nSmoke-test verified successes:", successes)
    print("Decision-prefix matches (diagnostic only):", prefix_matches)
    print("Decision-prefix observations:", prefix_counts)
    print("Saved:", output)
    global_successes = sum(successes.values())
    global_failures = sum(1 for row in rows if not row["verification"].get("is_correct"))
    print(f"Global verified successes: {global_successes}; global verified failures: {global_failures}")
    if global_successes == 0 or global_failures == 0:
        print(
            "PREFLIGHT NOT PASSED: the overall G0 pool must contain both at least one "
            "independently verified success and at least one independently verified failure."
        )
        return 2
    print(
        "PREFLIGHT PASSED for the matched-overall-quota protocol. Category composition "
        "may differ across arms and must be reported and interpreted per category."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
