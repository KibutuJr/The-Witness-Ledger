from __future__ import annotations

import json
import math
import re
import sqlite3
from pathlib import Path
from typing import Any

from .schema import ModelResponse, VerificationResult

_READ_ONLY_ACTIONS = {
    getattr(sqlite3, name)
    for name in (
        "SQLITE_INSERT", "SQLITE_UPDATE", "SQLITE_DELETE", "SQLITE_CREATE_INDEX",
        "SQLITE_CREATE_TABLE", "SQLITE_CREATE_TEMP_INDEX", "SQLITE_CREATE_TEMP_TABLE",
        "SQLITE_CREATE_TEMP_TRIGGER", "SQLITE_CREATE_TEMP_VIEW", "SQLITE_CREATE_TRIGGER",
        "SQLITE_CREATE_VIEW", "SQLITE_DROP_INDEX", "SQLITE_DROP_TABLE",
        "SQLITE_DROP_TEMP_INDEX", "SQLITE_DROP_TEMP_TABLE", "SQLITE_DROP_TEMP_TRIGGER",
        "SQLITE_DROP_TEMP_VIEW", "SQLITE_DROP_TRIGGER", "SQLITE_DROP_VIEW",
        "SQLITE_ALTER_TABLE", "SQLITE_REINDEX", "SQLITE_ANALYZE", "SQLITE_ATTACH",
        "SQLITE_DETACH", "SQLITE_TRANSACTION", "SQLITE_SAVEPOINT",
    ) if hasattr(sqlite3, name)
}


def _authorizer(action: int, arg1: str | None, arg2: str | None,
                database: str | None, trigger: str | None) -> int:
    if action in _READ_ONLY_ACTIONS:
        return sqlite3.SQLITE_DENY
    if action == getattr(sqlite3, "SQLITE_PRAGMA", -999):
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


def _normalise_value(value: Any) -> Any:
    if isinstance(value, float):
        if math.isnan(value):
            return "__NAN__"
        return round(value, 8)
    if isinstance(value, bytes):
        return value.hex()
    return value


def normalise_rows(rows: list[tuple[Any, ...]]) -> list[list[Any]]:
    # Preserve query order. The reference tasks include ranking/ORDER BY semantics,
    # so sorting rows here could incorrectly accept a result with the wrong ranking.
    return [[_normalise_value(v) for v in row] for row in rows]


def _execute_read_only(db_path: str | Path, sql: str, timeout_seconds: float = 1.0) -> list[list[Any]]:
    statement = sql.strip()
    if not statement:
        raise ValueError("SQL is empty")
    if not re.match(r"^(SELECT|WITH)\b", statement, flags=re.I):
        raise ValueError("Only SELECT or WITH statements are permitted")
    # Reject multiple statements; a single trailing semicolon is permitted.
    if ";" in statement.rstrip().rstrip(";"):
        raise ValueError("Multiple SQL statements are not permitted")
    if re.search(r"\b(load_extension|readfile|writefile)\s*\(", statement, flags=re.I):
        raise ValueError("Potentially unsafe SQLite function is not permitted")
    path = Path(db_path).resolve()
    uri = f"file:{path.as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=timeout_seconds)
    try:
        conn.set_authorizer(_authorizer)
        deadline_steps = max(1000, int(timeout_seconds * 250_000))
        _execute_read_only._steps = 0
        def progress() -> int:
            _execute_read_only._steps += 1000
            return 1 if _execute_read_only._steps > deadline_steps else 0
        conn.set_progress_handler(progress, 1000)
        cursor = conn.execute(statement)
        rows = cursor.fetchall()
        return normalise_rows(rows)
    finally:
        conn.close()


def verify_candidate(task: dict[str, Any], response: ModelResponse | dict[str, Any],
                     timeout_seconds: float = 1.0) -> VerificationResult:
    if isinstance(response, dict):
        decision = response.get("decision", "invalid")
        sql = response.get("sql")
    else:
        decision, sql = response.decision, response.sql

    expected = task["expected_decision"]
    if decision != expected:
        return VerificationResult(
            is_correct=False, expected_decision=expected, observed_decision=decision,
            outcome="decision_mismatch",
            reason=f"Expected decision '{expected}', received '{decision}'.",
        )

    if expected == "clarify":
        clarification = response.get("clarification") if isinstance(response, dict) else response.clarification
        if not isinstance(clarification, str) or not clarification.strip():
            return VerificationResult(
                is_correct=False, expected_decision=expected, observed_decision=decision,
                outcome="empty_clarification", reason="A clarification action must contain a focused question.",
            )
        return VerificationResult(
            is_correct=True, expected_decision=expected, observed_decision=decision,
            outcome="correct_uncertainty_action", reason="The response asked for clarification as expected.",
        )
    if expected == "insufficient_information":
        note = response.get("evidence_note") if isinstance(response, dict) else response.evidence_note
        if not isinstance(note, str) or not note.strip():
            return VerificationResult(
                is_correct=False, expected_decision=expected, observed_decision=decision,
                outcome="missing_evidence_note", reason="An insufficiency response must identify the missing information.",
            )
        return VerificationResult(
            is_correct=True, expected_decision=expected, observed_decision=decision,
            outcome="correct_uncertainty_action", reason="The response identified the information limitation.",
        )

    if not isinstance(sql, str) or not sql.strip():
        return VerificationResult(
            is_correct=False, expected_decision=expected, observed_decision=decision,
            outcome="missing_sql", reason="An answerable task requires a SQL query.",
        )

    try:
        candidate_rows = _execute_read_only(task["db_path"], sql, timeout_seconds)
        reference_rows = _execute_read_only(task["db_path"], task["gold_sql"], timeout_seconds)
    except (sqlite3.Error, ValueError, OSError) as exc:
        return VerificationResult(
            is_correct=False, expected_decision=expected, observed_decision=decision,
            outcome="execution_error", reason=f"Independent execution check failed: {type(exc).__name__}: {exc}",
        )
    correct = candidate_rows == reference_rows
    return VerificationResult(
        is_correct=correct, expected_decision=expected, observed_decision=decision,
        outcome="verified_success" if correct else "result_mismatch",
        reason="Candidate result matches the reference result." if correct else "Candidate result differs from the reference result.",
        executed=True, candidate_rows=candidate_rows, reference_rows=reference_rows,
    )
