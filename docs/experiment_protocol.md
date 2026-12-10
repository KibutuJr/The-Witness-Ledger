# Experiment protocol — historical revisions and current authority

> **Superseded document.** The per-category sampling rules described in earlier revisions do not define the validated G0/G1 run. Do not use this file to configure or interpret the current experiment.

The authoritative G0/G1 selection specification is [`selection_protocol_revision4.md`](selection_protocol_revision4.md), together with [`accelerated_run_protocol.md`](accelerated_run_protocol.md). The G2 continuation specification is [`g2_continuation_protocol.md`](g2_continuation_protocol.md).

Revision 4 matches the overall selected row count across the three arms. The verified-success arm selects only independently verified positive candidates from the shared pool. The witness-preserving arm includes verified failures with reference-derived corrections, while retaining the failed candidate in the ledger. Category composition, unique task counts, replacement counts and target-token totals must be reported; they are not assumed to be equal across arms.

The failed candidate itself is never used as a ground-truth supervised target. A successful answer may be used as its verified target; a failed candidate in the Witness Ledger arm may be paired with a reference-derived correction.

See [`g0_g1_validated_findings_and_g2_completion_plan.md`](g0_g1_validated_findings_and_g2_completion_plan.md) for the actual G0/G1 results, limitations and pending G2 acceptance gate.
