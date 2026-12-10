# G0 preflight diagnostics — Revision 2

## Observed outputs

The participant supplied the 12 raw smoke-test outputs. All 12 were reported by the strict parser as `invalid`; the raw JSON strings were cut off before their closing object, with long free-text in `clarification` or `evidence_note` consuming the 160-token generation budget.

The complete emitted `decision` field was still visible at the beginning of each raw string. Counting that field **for diagnostic purposes only** gives:

| Category | Sample | Prefix decision matched expected action |
|---|---:|---:|
| answerable | 4 | 0/4 |
| ambiguous | 4 | 2/4 |
| insufficient information | 4 | 4/4 |
| Total | 12 | 6/12 |

These are not verified task successes. None of the 12 outputs is a complete JSON response, and no answerable SQL result was successfully executed and checked. Prefix decisions must not be used by any training-selection arm.

## Interpretation

The sample shows a likely over-abstention / metric-interpretation problem on the answerable items, while the model often chose the expected action on ambiguous and missing-information items. The schema-constrained generator did constrain the field names and JSON prefix, but the absence of string-length bounds allowed long explanatory strings; the 160-token generation cap then truncated the objects.

The answerable data wording also included variants such as "order value" without explicitly defining it as ordered units multiplied by item price. Because the schema contains both order lines and payment receipts, the wording could reasonably cause the model to conflate ordered-item value and cash received. Revision 3 makes answerable metric definitions explicit while retaining generic "revenue" prompts as intentionally ambiguous.

## Protocol rule

A complete, independently verifiable response remains necessary for verified-success selection. A recovered prefix decision is a separate diagnostic metric only. The original run is preserved unchanged.
