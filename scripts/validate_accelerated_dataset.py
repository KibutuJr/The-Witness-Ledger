#!/usr/bin/env python3
"""Validate a balanced, reduced The Witness Ledger dataset split."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
import sqlite3

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = {"train": 24, "validation": 6, "test": 10}
CATEGORIES = {"answerable", "ambiguous", "insufficient_information"}


def validate(data_dir: Path) -> list[str]:
    errors: list[str] = []
    all_ids: set[str] = set()
    metadata_path = data_dir / "dataset_metadata.json"
    if not metadata_path.is_file():
        errors.append(f"Missing dataset metadata: {metadata_path}")
        metadata = {}
    else:
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"Dataset metadata is not valid JSON: {exc}")
            metadata = {}

    if metadata.get("project") != "The Witness Ledger":
        errors.append("Dataset metadata does not identify The Witness Ledger.")

    split_ids: dict[str, set[str]] = {}
    for split, per_category in EXPECTED.items():
        path = data_dir / f"{split}.jsonl"
        if not path.is_file():
            errors.append(f"Missing dataset split: {path}")
            continue
        try:
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        except Exception as exc:
            errors.append(f"{split}: invalid JSONL: {exc}")
            continue
        counts = Counter(row.get("category") for row in rows)
        expected_counts = {category: per_category for category in CATEGORIES}
        if len(rows) != sum(expected_counts.values()):
            errors.append(f"{split}: expected {sum(expected_counts.values())} rows, got {len(rows)}")
        if dict(counts) != expected_counts:
            errors.append(f"{split}: category counts {dict(counts)} != {expected_counts}")

        expected_db = {
            "train": "databases/train_commerce.sqlite",
            "validation": "databases/validation_retail.sqlite",
            "test": "databases/test_marketplace.sqlite",
        }[split]
        expected_schema = {"train": "commerce", "validation": "retail", "test": "marketplace"}[split]
        current_ids: set[str] = set()
        for row in rows:
            task_id = row.get("task_id")
            if not task_id or task_id in all_ids or task_id in current_ids:
                errors.append(f"{split}: missing or duplicate task_id across splits: {task_id}")
            if task_id:
                current_ids.add(task_id)
                all_ids.add(task_id)
            if row.get("db_path") != expected_db:
                errors.append(f"{split}: unexpected database path for {task_id}: {row.get('db_path')}")
            if row.get("schema_name") != expected_schema:
                errors.append(f"{split}: unexpected schema family for {task_id}: {row.get('schema_name')}")
            relative_db = row.get("db_path") or ""
            db_path = (data_dir / relative_db).resolve()
            if not db_path.is_relative_to(data_dir.resolve()):
                errors.append(f"{split}/{task_id}: database path escapes dataset directory: {relative_db}")
                continue
            if not db_path.is_file():
                errors.append(f"{split}/{task_id}: database missing: {db_path}")
            else:
                try:
                    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as conn:
                        conn.execute("SELECT 1").fetchone()
                except Exception as exc:
                    errors.append(f"{split}/{task_id}: database cannot be opened read-only: {exc}")
        split_ids[split] = current_ids

    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        overlap = split_ids.get(left, set()) & split_ids.get(right, set())
        if overlap:
            errors.append(f"Task ID overlap between {left} and {right}: {sorted(overlap)[:5]}")

    for relative, expected_hash in (metadata.get("accelerated_file_sha256") or {}).items():
        file_path = (data_dir / relative).resolve()
        if not file_path.is_relative_to(data_dir.resolve()):
            errors.append(f"Dataset metadata contains unsafe file path: {relative}")
        elif not file_path.is_file():
            errors.append(f"Dataset metadata lists a missing file: {relative}")
        elif hashlib.sha256(file_path.read_bytes()).hexdigest() != expected_hash:
            errors.append(f"Dataset file hash mismatch: {relative}")

    for split, expected_hash in (metadata.get("source_manifest_sha256") or {}).items():
        source_path = ROOT / "data/generated" / f"{split}.jsonl"
        if source_path.is_file() and hashlib.sha256(source_path.read_bytes()).hexdigest() != expected_hash:
            errors.append(f"Original source split hash mismatch: {source_path.relative_to(ROOT)}")

    if metadata.get("split_sizes"):
        actual_sizes = {split: len(split_ids.get(split, set())) for split in EXPECTED}
        if metadata["split_sizes"] != actual_sizes:
            errors.append(f"Metadata split sizes {metadata['split_sizes']} do not match actual task IDs {actual_sizes}.")
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/accelerated_v3", help="Dataset directory relative to the project root or an absolute path.")
    args = parser.parse_args()
    data_dir = Path(args.data_dir)
    if not data_dir.is_absolute():
        data_dir = ROOT / data_dir
    data_dir = data_dir.resolve()
    errors = validate(data_dir)
    if errors:
        print("THE WITNESS LEDGER DATA VALIDATION FAILED")
        print("\n".join(f"- {error}" for error in errors))
        raise SystemExit(1)
    print("THE WITNESS LEDGER DATA VALIDATION PASSED")
    print(f"Dataset: {data_dir}")
    print("Train: 72 (24 per category)")
    print("Validation: 18 (6 per category)")
    print("Test: 30 (10 per category; held-out Marketplace schema)")
    print("Task IDs are unique across splits; SQLite databases open read-only; file hashes match metadata.")


if __name__ == "__main__":
    main()
