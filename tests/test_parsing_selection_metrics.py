import json
from witness_ledger.metrics import calculate_metrics
from witness_ledger.parsing import parse_response
from witness_ledger.prompts import gold_target
from witness_ledger.selection import select_naive_confidence, select_verified_success, select_witness_preserving


def test_response_parser_validates_confidence():
    good = parse_response('{"decision":"answer","sql":"SELECT 1","confidence":0.8}')
    bad = parse_response('{"decision":"answer","sql":"SELECT 1","confidence":1.8}')
    assert good.decision == "answer"
    assert good.confidence == 0.8
    assert bad.decision == "invalid"


def test_witness_uses_corrected_target_not_failed_candidate():
    task = {"task_id": "t1", "expected_decision": "answer", "gold_sql": "SELECT 2",
            "gold_clarification": None, "gold_evidence_note": "verified"}
    record = {"task_id": "t1", "category": "answerable", "candidate_target": '{"sql":"SELECT 1"}',
              "verification": {"is_correct": False}, "confidence": 0.99}
    selected = select_witness_preserving([record], {"t1": task})
    assert selected[0]["source"] == "verified_correction"
    assert '"sql":"SELECT 2"' in selected[0]["target"]
    assert '"sql":"SELECT 1"' not in selected[0]["target"]


def test_metrics_include_over_abstention_and_false_answer():
    rows = [
        {"category": "answerable", "is_correct": True, "observed_decision": "answer", "sql_correct": True, "confidence": .8},
        {"category": "answerable", "is_correct": False, "observed_decision": "clarify", "sql_correct": False, "confidence": .6},
        {"category": "ambiguous", "is_correct": False, "observed_decision": "answer", "sql_correct": None, "confidence": .95},
        {"category": "insufficient_information", "is_correct": True, "observed_decision": "insufficient_information", "sql_correct": None, "confidence": .7},
    ]
    metrics = calculate_metrics(rows)
    assert metrics["n"] == 4
    assert metrics["over_abstention_rate"] == .5
    assert metrics["false_answer_rate"] == .5


def test_risk_coverage_metric_is_bounded():
    rows = [
        {"category": "answerable", "is_correct": True, "observed_decision": "answer", "sql_correct": True, "confidence": .95},
        {"category": "answerable", "is_correct": False, "observed_decision": "answer", "sql_correct": False, "confidence": .40},
    ]
    value = calculate_metrics(rows)["risk_coverage_auc"]
    assert 0.0 <= value <= 1.0


def test_selection_arms_match_overall_quota_when_category_has_no_successes():
    tasks = {}
    records = []
    for category in ("answerable", "ambiguous", "insufficient_information"):
        for index in range(4):
            task_id = f"{category}-{index}"
            tasks[task_id] = {
                "task_id": task_id,
                "expected_decision": "answer" if category == "answerable" else ("clarify" if category == "ambiguous" else "insufficient_information"),
                "gold_sql": "SELECT 2" if category == "answerable" else None,
                "gold_clarification": "Which measure?" if category == "ambiguous" else None,
                "gold_evidence_note": "Missing field." if category == "insufficient_information" else None,
            }
            # Answerable: 2 successes; ambiguous: zero; insufficient: 4 successes.
            passed = (category == "answerable" and index < 2) or category == "insufficient_information"
            records.append({
                "task_id": task_id,
                "category": category,
                "candidate_target": '{"decision":"answer","sql":"SELECT 1"}',
                "confidence": 0.9 - index * 0.01,
                "verification": {"is_correct": passed},
                "record_hash": f"hash-{task_id}",
            })

    naive = select_naive_confidence(records, fraction=0.5, seed=7)
    verified = select_verified_success(records, fraction=0.5, seed=7)
    witness = select_witness_preserving(records, tasks, fraction=0.5, failure_fraction=0.5, seed=7)

    assert len(naive) == len(verified) == len(witness) == 6
    assert all(row["source"] == "verified_success" for row in verified)
    assert {row["category"] for row in verified} == {"answerable", "insufficient_information"}
    assert sum(row["source"] == "verified_correction" for row in witness) == 3
    assert any(row["category"] == "ambiguous" and row["source"] == "verified_correction" for row in witness)
    assert all('"sql":"SELECT 1"' not in row["target"] for row in witness if row["source"] == "verified_correction")


def test_chat_template_format_is_used_consistently():
    from witness_ledger.prompts import format_prompt_for_tokenizer

    class DummyTokenizer:
        chat_template = "enabled"

        def apply_chat_template(self, messages, tokenize, add_generation_prompt):
            assert tokenize is False
            assert messages[0]["role"] == "system"
            assert messages[1] == {"role": "user", "content": "example"}
            return "CHAT:" + messages[0]["content"] + "\n" + messages[1]["content"] + ("\nASSISTANT:" if add_generation_prompt else "")

    formatted = format_prompt_for_tokenizer(DummyTokenizer(), "example")
    assert formatted.startswith("CHAT:")
    assert "example" in formatted
    assert "Return exactly one compact JSON object" in formatted


def test_gold_targets_use_schema_compatible_string_fields():
    from witness_ledger.prompts import gold_target, RESPONSE_JSON_SCHEMA
    target = json.loads(gold_target({
        "expected_decision": "clarify", "gold_sql": None,
        "gold_clarification": "Which revenue measure?", "gold_evidence_note": None,
    }))
    assert target["sql"] == ""
    assert target["clarification"] == "Which revenue measure?"
    assert target["evidence_note"] == ""
    assert set(RESPONSE_JSON_SCHEMA["required"]) == {
        "decision", "sql", "clarification", "evidence_note", "confidence"
    }


def test_prompt_contains_decision_policy_without_gold_task_labels():
    from witness_ledger.prompts import build_prompt, SYSTEM_PROMPT
    task = {"schema_name": "demo", "schema_ddl": "CREATE TABLE payments(amount REAL);", "question": "Show revenue."}
    prompt = build_prompt(task)
    assert "SCHEMA (demo)" in prompt
    assert "Show revenue." in prompt
    assert "gold_sql" not in prompt
    assert "two or more materially different measures" in SYSTEM_PROMPT
    assert "required measure or field is absent" in SYSTEM_PROMPT


def test_truncated_output_decision_prefix_is_diagnostic_only():
    from witness_ledger.parsing import extract_decision_prefix, parse_response
    raw = '{"decision":"clarify","sql":"","clarification":"This output was truncated'
    assert extract_decision_prefix(raw) == "clarify"
    assert parse_response(raw).decision == "invalid"


def test_response_schema_bounds_free_text_and_rejects_extra_fields():
    from witness_ledger.prompts import RESPONSE_JSON_SCHEMA
    props = RESPONSE_JSON_SCHEMA["properties"]
    assert props["sql"]["maxLength"] <= 600
    assert props["clarification"]["maxLength"] <= 100
    assert props["evidence_note"]["maxLength"] <= 100
    assert RESPONSE_JSON_SCHEMA["additionalProperties"] is False


def test_accelerated_question_canonicalisation_preserves_original_wording():
    import runpy
    canonical_question = runpy.run_path("scripts/create_accelerated_dataset.py")["canonical_question"]
    row = {"task_id": "TRN-0107", "task_kind": "top_customers", "question": "Which buyers have generated the largest order value?"}
    revised = canonical_question(row)
    assert "units" in revised or "quantity" in revised
    assert "unit price" in revised
