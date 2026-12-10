#!/usr/bin/env python3
"""Validate the static presentation bundle without running or training a model."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

REQUIRED = [
    "index.html",
    "dashboard/index.html",
    "dashboard/legacy/index.html",
    "deliverables/final/dashboard/index.html",
    "deliverables/final/report/The_Witness_Ledger_Two_Page_Research_Report.pdf",
    "deliverables/final/report/The_Witness_Ledger_Two_Page_Research_Report.docx",
    "deliverables/final/research/FINAL_RESEARCH_FINDINGS_AND_ROADMAP.md",
    "deliverables/final/data/generation_metrics.csv",
    "deliverables/final/data/generation_metrics.json",
    "deliverables/final/data/dashboard_data.json",
    "deliverables/final/validation/VALIDATION_LOG.txt",
    "PACKAGE_SCOPE.md",
]
METRIC_KEYS = (
    "decision_accuracy", "execution_accuracy", "correct_abstention_rate",
    "false_answer_rate", "over_abstention_rate", "brier_score", "ece",
)


def fail(message: str) -> None:
    raise SystemExit(f"FAIL: {message}")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    root = args.project_root.resolve()

    missing = [item for item in REQUIRED if not (root / item).is_file()]
    if missing:
        fail("missing required files: " + ", ".join(missing))

    dashboard = (root / "dashboard/index.html").read_text(encoding="utf-8")
    embedded = re.search(r"const DATA = (\{.*?\});\nconst ARM_LABELS=", dashboard, re.S)
    if not embedded:
        fail("dashboard embedded data block was not found")
    try:
        dashboard_data = json.loads(embedded.group(1))
        metrics_json = json.loads((root / "deliverables/final/data/generation_metrics.json").read_text(encoding="utf-8"))
        sidecar = json.loads((root / "deliverables/final/data/dashboard_data.json").read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        fail(f"invalid JSON data: {exc}")

    with (root / "deliverables/final/data/generation_metrics.csv").open(encoding="utf-8", newline="") as stream:
        metrics_csv = list(csv.DictReader(stream))

    for label, payload in (("embedded dashboard", dashboard_data), ("dashboard sidecar", sidecar)):
        rows = payload.get("metrics", [])
        if len(rows) != 7:
            fail(f"{label} must contain exactly seven metric conditions")
        if rows != metrics_json.get("metrics"):
            fail(f"{label} metrics do not match generation_metrics.json")

    if len(metrics_csv) != 7:
        fail("generation_metrics.csv must contain seven conditions")
    for csv_row, json_row in zip(metrics_csv, metrics_json["metrics"]):
        if csv_row["condition"] != json_row["condition"]:
            fail("CSV/JSON condition order mismatch")
        for key in METRIC_KEYS:
            if abs(float(csv_row[key]) - float(json_row[key])) > 1e-12:
                fail(f"CSV/JSON mismatch for {csv_row['condition']} / {key}")

    ids = re.findall(r'\bid="([^"]+)"', dashboard)
    if len(ids) != len(set(ids)):
        fail("dashboard contains duplicate HTML IDs")
    if "<script src=" in dashboard or '<link rel="stylesheet" href=' in dashboard:
        fail("dashboard unexpectedly references external scripts or stylesheets")

    print(f"PASS: {len(REQUIRED)} required presentation files are present.")
    print("PASS: all seven dashboard conditions match the JSON and CSV metric exports.")
    print(f"PASS: {len(ids)} unique HTML IDs; no external script or stylesheet dependencies.")
    print("NOTE: this checks the presentation package only; it does not rerun or revalidate model training artifacts.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
