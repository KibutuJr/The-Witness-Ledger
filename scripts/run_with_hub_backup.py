#!/usr/bin/env python3
"""Run The Witness Ledger experiment and sync changed outputs to a private HF repo."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def file_fingerprint(root: Path) -> str:
    digest = hashlib.sha256()
    if not root.exists():
        return ""
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        if path.name.endswith(".tmp"):
            continue
        stat = path.stat()
        digest.update(str(path.relative_to(root)).encode())
        digest.update(str(stat.st_size).encode())
        digest.update(str(stat.st_mtime_ns).encode())
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backup-repo-id", required=True)
    parser.add_argument("--backup-path", default="experiments/the_witness_ledger_run_03")
    parser.add_argument("--backup-interval-seconds", type=int, default=30)
    args, runner_args = parser.parse_known_args()
    if not runner_args:
        parser.error("Pass run_hf_experiment.py arguments after the backup options.")
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN is not set. Load it from Colab Secrets before launching.")
    if args.backup_interval_seconds < 10:
        raise SystemExit("Use a backup interval of at least 10 seconds to avoid excessive Hub commits.")
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise SystemExit("Install huggingface_hub before using remote backups.") from exc

    output_value = "results/accelerated_run_03"
    for index, value in enumerate(runner_args):
        if value == "--output-dir" and index + 1 < len(runner_args):
            output_value = runner_args[index + 1]
    output_dir = Path(output_value)
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir

    api = HfApi(token=token)
    repo_info = api.repo_info(repo_id=args.backup_repo_id, repo_type="model")
    if getattr(repo_info, "private", None) is False:
        raise SystemExit("The Hugging Face destination repository is public. Make it private before uploading experiment artifacts.")
    print(f"[BACKUP] Connected to {args.backup_repo_id}; private visibility verified when available.", flush=True)
    print(f"[BACKUP] Destination: {args.backup_path}; interval: {args.backup_interval_seconds}s", flush=True)

    command = [sys.executable, str(ROOT / "scripts/run_hf_experiment.py"), *runner_args]
    process = subprocess.Popen(command, cwd=ROOT)
    last_fingerprint = None
    first_due = time.monotonic() + min(8, args.backup_interval_seconds)
    next_backup = first_due

    def upload(label: str) -> None:
        nonlocal last_fingerprint
        current = file_fingerprint(output_dir)
        if not current:
            print(f"[BACKUP] No experiment files are available for {label} yet.", flush=True)
            return
        if current == last_fingerprint:
            print("[BACKUP] No changed files; skipped an empty Hub commit.", flush=True)
            return
        try:
            result = api.upload_folder(
                repo_id=args.backup_repo_id,
                repo_type="model",
                folder_path=str(output_dir),
                path_in_repo=args.backup_path,
                ignore_patterns=["*.tmp", "**/*.tmp", "**/__pycache__/**", "**/*.pyc"],
                commit_message=f"The Witness Ledger {label} backup",
            )
            last_fingerprint = current
            oid = getattr(result, "oid", None)
            print(f"[BACKUP] {label} uploaded successfully. Commit: {oid or 'recorded by Hub'}", flush=True)
        except Exception as exc:
            print(f"[BACKUP WARNING] {label} upload failed: {type(exc).__name__}: {exc}", flush=True)

    try:
        while process.poll() is None:
            if time.monotonic() >= next_backup:
                upload("progress")
                next_backup = time.monotonic() + args.backup_interval_seconds
            time.sleep(2)
        return_code = process.returncode
    except KeyboardInterrupt:
        print("[BACKUP] Interrupt received; requesting a graceful stop.", flush=True)
        process.terminate()
        try:
            process.wait(timeout=45)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        return_code = process.returncode or 130
    finally:
        upload("final-state")

    if return_code == 0:
        print("[RUN] Process exited successfully. Run the independent result validator before reporting findings.", flush=True)
    else:
        print(f"[RUN] Process exited with code {return_code}. Partial files were uploaded where possible; inspect run_state.json.", flush=True)
    return return_code


if __name__ == "__main__":
    raise SystemExit(main())
