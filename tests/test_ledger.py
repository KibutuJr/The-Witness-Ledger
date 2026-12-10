import json
from witness_ledger.ledger import WitnessLedger


def test_hash_chain_valid_and_tamper_evident(tmp_path):
    path = tmp_path / "ledger.jsonl"
    ledger = WitnessLedger(path)
    ledger.append({"sample_id": "a", "decision": "answer"})
    ledger.append({"sample_id": "b", "decision": "clarify"})
    assert ledger.verify_chain()[0] is True
    rows = ledger.read_all()
    rows[0]["decision"] = "insufficient_information"
    path.write_text("\n".join(json.dumps(x) for x in rows) + "\n", encoding="utf-8")
    assert ledger.verify_chain()[0] is False
