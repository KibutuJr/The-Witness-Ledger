#!/usr/bin/env python3
"""Run G2 continuation with periodic private Hugging Face backups.

During training, unstable Trainer checkpoint directories are excluded from
periodic folder sync to avoid racing Trainer's checkpoint cleanup. The final
upload runs after the training process exits and includes all checkpoints.
"""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def fingerprint(root: Path, include_checkpoints: bool = False) -> str:
    digest = hashlib.sha256()
    if not root.exists():
        return ""
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        relative = path.relative_to(root)
        if path.name.endswith(".tmp") or "__pycache__" in relative.parts or path.suffix == ".pyc":
            continue
        if not include_checkpoints and "trainer_tmp" in relative.parts:
            continue
        stat = path.stat()
        digest.update(str(relative).encode())
        digest.update(str(stat.st_size).encode())
        digest.update(str(stat.st_mtime_ns).encode())
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backup-repo-id", required=True)
    parser.add_argument("--backup-path", default="experiments/the_witness_ledger_g2_continuation_01")
    parser.add_argument("--backup-interval-seconds", type=int, default=30)
    args, runner_args = parser.parse_known_args()
    if not runner_args:
        parser.error("Pass run_g2_continuation.py arguments after the backup options.")
    if args.backup_interval_seconds < 15:
        parser.error("Use a backup interval of at least 15 seconds.")
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN is not set. Load it from Colab Secrets before launching.")
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise SystemExit("Install huggingface_hub before using remote backups.") from exc

    output_value = "results/g2_continuation_01"
    for index, value in enumerate(runner_args):
        if value == "--output-dir" and index + 1 < len(runner_args):
            output_value = runner_args[index + 1]
    output_dir = Path(output_value)
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir

    api = HfApi(token=token)
    info = api.repo_info(repo_id=args.backup_repo_id, repo_type="model")
    if getattr(info, "private", None) is False:
        raise SystemExit("The Hugging Face destination must be private.")
    print(f"[G2 BACKUP] Connected to private repository {args.backup_repo_id}.", flush=True)
    print(f"[G2 BACKUP] Destination: {args.backup_path}; interval: {args.backup_interval_seconds}s", flush=True)

    command = [sys.executable, str(ROOT / "scripts/run_g2_continuation.py"), *runner_args]
    process = subprocess.Popen(command, cwd=ROOT)
    last_periodic = None
    next_backup = time.monotonic() + min(8, args.backup_interval_seconds)

    def upload(label: str, final: bool = False) -> None:
        nonlocal last_periodic
        current = fingerprint(output_dir, include_checkpoints=final)
        if not current:
            print(f"[G2 BACKUP] No files available for {label} yet.", flush=True)
            return
        if not final and current == last_periodic:
            print("[G2 BACKUP] No changed stable files; skipped empty commit.", flush=True)
            return
        ignore = ["*.tmp", "**/*.tmp", "**/__pycache__/**", "**/*.pyc"]
        if not final:
            ignore.append("**/trainer_tmp/**")
        try:
            result = api.upload_folder(
                repo_id=args.backup_repo_id,
                repo_type="model",
                folder_path=str(output_dir),
                path_in_repo=args.backup_path,
                ignore_patterns=ignore,
                commit_message=f"The Witness Ledger G2 {label} backup",
            )
            last_periodic = fingerprint(output_dir, include_checkpoints=False)
            print(f"[G2 BACKUP] {label} uploaded. Commit: {getattr(result, 'oid', None) or 'recorded by Hub'}", flush=True)
        except Exception as exc:
            print(f"[G2 BACKUP WARNING] {type(exc).__name__}: {exc}", flush=True)

    try:
        while process.poll() is None:
            if time.monotonic() >= next_backup:
                upload("progress")
                next_backup = time.monotonic() + args.backup_interval_seconds
            time.sleep(2)
        return_code = process.returncode
    except KeyboardInterrupt:
        print("[G2 BACKUP] Interrupt received; stopping the child process gracefully.", flush=True)
        process.terminate()
        try:
            process.wait(timeout=45)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        return_code = process.returncode or 130
    finally:
        upload("final-state", final=True)

    if return_code == 0:
        print("[G2 RUN] Completed. Run scripts/validate_g2_continuation.py before interpreting results.", flush=True)
    else:
        print(f"[G2 RUN] Exited with code {return_code}; partial artifacts were backed up where possible.", flush=True)
    return return_code


if __name__ == "__main__":
    raise SystemExit(main())
