#!/usr/bin/env python3
"""Create a reduced, stratified, semantically clarified Witness Ledger dataset."""
from __future__ import annotations
import argparse
import collections
import hashlib
import json
import random
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CATEGORIES = ("answerable", "ambiguous", "insufficient_information")
DATABASES = ("train_commerce.sqlite", "validation_retail.sqlite", "test_marketplace.sqlite")

QUESTION_VARIANTS = {
    "sales_by_month": [
        "Calculate the total value of goods ordered in each calendar month. For each line item, multiply ordered units by the listed item price, then group by the order date.",
        "Report monthly ordered-item sales as the sum of line-item quantity multiplied by listed unit price, grouped by the order or transaction date.",
        "For each month, compute the value of goods ordered from line quantities times listed item prices; use the order or transaction date.",
    ],
    "top_customers": [
        "Return the three buyers with the highest total value of items ordered. Calculate each line value as ordered units multiplied by the item's listed unit price.",
        "Rank buyers by the sum of ordered quantity times listed item price across their order lines; return the top three.",
        "Show the three customers or accounts with the greatest ordered-item value, defined as line quantity multiplied by listed unit price and summed across their orders.",
    ],
    "low_stock": [
        "List products or items whose available stock is strictly below 20 units. Show the item name and available quantity.",
        "Return the name and current stock count for every item with fewer than 20 units available.",
        "Which products have inventory below 20 units? Show each product name and its stock quantity.",
    ],
    "payments_by_month": [
        "Calculate the total cash payments actually received in each calendar month, grouped by the payment or receipt date.",
        "Report monthly cash received by summing recorded payment or receipt amounts and grouping by their received date.",
    ],
}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def canonical_question(row: dict) -> str:
    variants = QUESTION_VARIANTS.get(row.get("task_kind"))
    if not variants:
        return row["question"]
    task_id = row["task_id"]
    selector = int(hashlib.sha256(task_id.encode("utf-8")).hexdigest()[:8], 16)
    return variants[selector % len(variants)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="data/generated")
    parser.add_argument("--output", default="data/accelerated_v3")
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--train-per-category", type=int, default=24)
    parser.add_argument("--validation-per-category", type=int, default=6)
    parser.add_argument("--test-per-category", type=int, default=10)
    args = parser.parse_args()
    source, output = (ROOT / args.source).resolve(), (ROOT / args.output).resolve()
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True)
    counts = {"train": args.train_per_category, "validation": args.validation_per_category, "test": args.test_per_category}
    hashes, category_counts, task_kinds = {}, {}, {}
    normalised_count = 0
    for split, per_category in counts.items():
        source_path = source / f"{split}.jsonl"
        hashes[split] = hashlib.sha256(source_path.read_bytes()).hexdigest()
        original = read_jsonl(source_path)
        selected = []
        for category in CATEGORIES:
            group = [row for row in original if row.get("category") == category]
            if len(group) < per_category:
                raise SystemExit(f"{split} has only {len(group)} rows for {category}; requested {per_category}.")
            rng = random.Random(f"{args.seed}:{split}:{category}")
            selected.extend(rng.sample(group, per_category))
        random.Random(f"{args.seed}:{split}:order").shuffle(selected)
        for row in selected:
            row["original_question"] = row["question"]
            revised = canonical_question(row)
            if revised != row["question"]:
                row["question"] = revised
                normalised_count += 1
        (output / f"{split}.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in selected), encoding="utf-8"
        )
        category_counts[split] = dict(collections.Counter(row["category"] for row in selected))
        task_kinds[split] = dict(collections.Counter(row.get("task_kind", "unknown") for row in selected))
    (output / "databases").mkdir()
    for name in DATABASES:
        shutil.copy2(source / "databases" / name, output / "databases" / name)
    accelerated_hashes = {
        path.relative_to(output).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(output.rglob("*")) if path.is_file()
    }
    metadata = {
        "project": "The Witness Ledger",
        "dataset_name": "The Witness Ledger accelerated synthetic text-to-SQL dataset v3",
        "seed": args.seed,
        "sampling": "Deterministic stratified sampling without replacement from the original generated split.",
        "prompt_protocol": "v3 semantics-clarified paraphrases for answerable task kinds; original_question retained for audit.",
        "prompt_normalisation_count": normalised_count,
        "split_sizes": {split: per_category * len(CATEGORIES) for split, per_category in counts.items()},
        "per_category_counts": {split: {category: count for category, count in zip(CATEGORIES, [per_category]*len(CATEGORIES))} for split, per_category in counts.items()},
        "categories": category_counts,
        "task_kinds": task_kinds,
        "schema_split_design": {"train": "commerce", "validation": "retail", "test": "marketplace"},
        "source_manifest_sha256": hashes,
        "accelerated_file_sha256": accelerated_hashes,
        "database_files": [f"databases/{name}" for name in DATABASES],
        "protocol_notes": [
            "Revision 4 matches the overall selected row quota across arms; category composition is policy-dependent and must be reported.",
            "The verified-success arm selects only independently verified positive candidates from the global pool; categories with zero positives contribute zero rows.",
            "Replacement sampling is recorded when the number of unique verified positives is smaller than the matched arm quota.",
            "The witness-preserving arm retains verified failures as evidence and uses reference-derived corrections as targets; failed outputs are never ground-truth targets.",
            "Marketplace test schema remains separate from training and validation schema families and is evaluation-only.",
            "Original sampled wording is retained in original_question; build_prompt uses question only.",
            "Gold fields remain in task manifests for independent verification and correction-target construction; build_prompt excludes gold fields.",
            "The same deterministic G0 candidate pool is shared across all three arms to avoid redundant inference.",
            "The experiment uses one seed and a 30-task held-out test set; results are descriptive and not statistically powered.",
        ],
    }
    (output / "dataset_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
