from __future__ import annotations

import json
import re
from typing import Any

from .schema import ModelResponse


def parse_response(text: str) -> ModelResponse:
    """Parse one JSON object from model output; malformed output remains a failure."""
    candidate = text.strip()
    if "```" in candidate:
        candidate = re.sub(r"^```(?:json)?\s*|\s*```$", "", candidate, flags=re.I | re.S).strip()
    start, end = candidate.find("{"), candidate.rfind("}")
    if start < 0 or end <= start:
        return ModelResponse("invalid", confidence=0.0, raw_text=text)
    try:
        payload: dict[str, Any] = json.loads(candidate[start:end + 1])
    except (json.JSONDecodeError, TypeError):
        return ModelResponse("invalid", confidence=0.0, raw_text=text)

    decision = payload.get("decision")
    if decision not in {"answer", "clarify", "insufficient_information"}:
        return ModelResponse("invalid", confidence=0.0, raw_text=text)
    confidence = payload.get("confidence", 0.0)
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        return ModelResponse("invalid", confidence=0.0, raw_text=text)
    confidence = float(confidence)
    if not 0.0 <= confidence <= 1.0:
        return ModelResponse("invalid", confidence=0.0, raw_text=text)
    sql = payload.get("sql")
    clarification = payload.get("clarification")
    evidence_note = payload.get("evidence_note")
    if sql is not None and not isinstance(sql, str):
        return ModelResponse("invalid", confidence=0.0, raw_text=text)
    if clarification is not None and not isinstance(clarification, str):
        return ModelResponse("invalid", confidence=0.0, raw_text=text)
    return ModelResponse(
        decision=decision,
        sql=sql,
        clarification=clarification,
        evidence_note=evidence_note if isinstance(evidence_note, str) else None,
        confidence=confidence,
        raw_text=text,
    )


def extract_decision_prefix(text: str) -> str | None:
    """Extract a fully emitted decision label for diagnostics only.

    This deliberately does not validate or repair the response. Callers must not
    use this value for training selection or mark a truncated response as correct.
    """
    match = re.search(
        r'"decision"\s*:\s*"(answer|clarify|insufficient_information)"',
        text or "",
    )
    return match.group(1) if match else None
