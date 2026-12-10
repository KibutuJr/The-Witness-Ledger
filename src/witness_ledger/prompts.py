from __future__ import annotations

import json
from typing import Any


SYSTEM_PROMPT = """You are a precise SQLite text-to-SQL analyst. Use only the supplied schema.
Return exactly one compact JSON object with keys decision, sql, clarification, evidence_note, confidence. No Markdown, code fences, prose, or reasoning outside the JSON.
Decision policy:
- answer: the requested measure is clear and all required fields exist. Put one read-only SQLite SELECT in sql; sql must contain SQL only.
- clarify: two or more materially different measures fit the wording. For a generic request for revenue when both item values and actual payment receipts exist, ask whether the user means goods ordered or cash received.
- insufficient_information: a required measure or field is absent. A claim in the question does not create a missing database field.
Metric interpretation:
- Ordered-item value means line quantity/units multiplied by the item's listed unit price. Use that measure for explicitly requested order value, ordered-goods value, or item sales.
- Payments received means the recorded payment/receipt amount grouped by its received date. Do not confuse it with ordered-item value.
- An explicit threshold such as fewer than 20 or below 20 units means strictly less than 20; do not ask for a threshold that is already stated.
- Ask one short, specific clarification question only when materially necessary. Do not ask for dates when a date field and grouping period are already specified.
Use SQLite syntax (strftime or substr for dates), never DATE_TRUNC or DATE_FORMAT. Never invent tables or columns.
Keep clarification and evidence_note to one short sentence each (at most 100 characters). Keep unused fields empty. Confidence is a number from 0 to 1. Do not include hidden reasoning.
"""

RESPONSE_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "decision": {"type": "string", "enum": ["answer", "clarify", "insufficient_information"]},
        "sql": {"type": "string", "maxLength": 600},
        "clarification": {"type": "string", "maxLength": 100},
        "evidence_note": {"type": "string", "maxLength": 100},
        "confidence": {"type": "number"},
    },
    "required": ["decision", "sql", "clarification", "evidence_note", "confidence"],
    "additionalProperties": False,
}


def build_prompt(task: dict[str, Any]) -> str:
    """Build the user message without exposing gold labels or reference SQL."""
    return (
        f"SCHEMA ({task['schema_name']}):\n{task['schema_ddl']}\n\n"
        f"QUESTION:\n{task['question']}\n\n"
        "Return the compact JSON object now. Keep all non-SQL text brief."
    )


def response_target(decision: str, sql: str | None = None, clarification: str | None = None,
                    evidence_note: str | None = None, confidence: float = 0.8) -> str:
    """Canonical compact JSON target; inapplicable strings are empty."""
    payload = {
        "decision": decision,
        "sql": sql or "",
        "clarification": clarification or "",
        "evidence_note": evidence_note or "",
        "confidence": confidence,
    }
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def gold_target(task: dict[str, Any]) -> str:
    """Return independently curated target used only for verified corrections."""
    return response_target(
        task["expected_decision"],
        sql=task.get("gold_sql"),
        clarification=task.get("gold_clarification"),
        evidence_note=task.get("gold_evidence_note"),
        confidence=0.85,
    )


def format_prompt_for_tokenizer(tokenizer: Any, prompt: str, add_generation_prompt: bool = True) -> str:
    """Use the same explicit system/user conversation at inference and training time."""
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )
    suffix = "\nJSON response: " if add_generation_prompt else ""
    return f"{SYSTEM_PROMPT}\n\n{prompt}{suffix}"
