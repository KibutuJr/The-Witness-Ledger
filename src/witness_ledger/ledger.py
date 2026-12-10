from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

ZERO_HASH = "0" * 64


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


class WitnessLedger:
    """Append-only JSONL ledger with a verifiable SHA-256 hash chain.

    Hash chaining makes record alteration detectable; it does not make a local file
    physically immutable or prove who authored a record.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self.path.touch()

    def _last_hash(self) -> str:
        records = self.read_all()
        return records[-1]["record_hash"] if records else ZERO_HASH

    def append(self, record: dict[str, Any]) -> dict[str, Any]:
        payload = dict(record)
        payload.pop("record_hash", None)
        payload["prev_hash"] = self._last_hash()
        digest = hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()
        payload["record_hash"] = digest
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(canonical_json(payload) + "\n")
        return payload

    def read_all(self) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        if not self.path.exists():
            return records
        for line_number, line in enumerate(self.path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL record at line {line_number}") from exc
        return records

    def verify_chain(self) -> tuple[bool, str]:
        previous = ZERO_HASH
        for index, record in enumerate(self.read_all(), start=1):
            actual_hash = record.get("record_hash")
            payload = dict(record)
            payload.pop("record_hash", None)
            expected_hash = hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()
            if record.get("prev_hash") != previous:
                return False, f"Previous-hash mismatch at record {index}."
            if actual_hash != expected_hash:
                return False, f"Record hash mismatch at record {index}."
            previous = actual_hash
        return True, f"Verified {len(self.read_all())} chained records."
