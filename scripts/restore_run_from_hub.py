#!/usr/bin/env python3
"""Restore a previously backed-up The Witness Ledger run from private HF Hub storage."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--repo-path", default="experiments/the_witness_ledger_run_03")
    parser.add_argument("--destination", default="results/accelerated_run_03")
    args = parser.parse_args()
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN is not set.")
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise SystemExit("Install huggingface_hub first.") from exc

    temp = Path("/content/witness-ledger-hub-restore")
    shutil.rmtree(temp, ignore_errors=True)
    snapshot_download(
        repo_id=args.repo_id,
        repo_type="model",
        token=token,
        local_dir=str(temp),
        allow_patterns=[f"{args.repo_path}/**"],
    )
    source = temp / args.repo_path
    if not source.is_dir():
        raise SystemExit(f"No backed-up run was found at repository path: {args.repo_path}")
    destination = Path(args.destination)
    if destination.exists():
        shutil.rmtree(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, destination)
    print(f"Restored {destination}")
    print("Next: rerun scripts/run_with_hub_backup.py with the same run parameters and add --resume to the experiment arguments.")


if __name__ == "__main__":
    main()
