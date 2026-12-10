#!/usr/bin/env python3
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from witness_ledger.dataset import generate_dataset

parser = argparse.ArgumentParser(description="Generate deterministic synthetic SQL research tasks.")
parser.add_argument("--output", default="data/generated")
parser.add_argument("--seed", type=int, default=41)
parser.add_argument("--train", type=int, default=240)
parser.add_argument("--validation", type=int, default=60)
parser.add_argument("--test", type=int, default=120)
args = parser.parse_args()
print(json.dumps(generate_dataset(args.output, args.seed, args.train, args.validation, args.test), indent=2))
