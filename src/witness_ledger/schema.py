from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

Decision = Literal["answer", "clarify", "insufficient_information", "invalid"]


@dataclass(slots=True)
class ModelResponse:
    decision: Decision
    sql: str | None = None
    clarification: str | None = None
    evidence_note: str | None = None
    confidence: float = 0.0
    raw_text: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class VerificationResult:
    is_correct: bool
    expected_decision: str
    observed_decision: str
    outcome: str
    reason: str
    executed: bool = False
    candidate_rows: list[list[Any]] | None = None
    reference_rows: list[list[Any]] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
