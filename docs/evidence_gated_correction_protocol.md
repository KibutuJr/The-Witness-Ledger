# The Witness Ledger — Evidence-Gated Correction Protocol

**Status:** Proposed next-stage system and evaluation design. This protocol was not directly tested by the completed G0→G1→G2 text-to-SQL experiment.

## Why a correction protocol is needed

A model can produce a plausible answer that is factually or procedurally wrong. It may also respond to a user's challenge with an agreeable acknowledgement without checking whether the challenge is true. That is a second failure mode: the model may replace one unsupported claim with another, while appearing cooperative.

The system should not promise that it will never make a mistake. It should make errors observable, correct them against evidence, communicate uncertainty, and reduce the chance that an unverified claim becomes future training truth.

**Core rule:** a user challenge is a signal to investigate, not proof of the correction. Acknowledgement is not verification. The system must not automatically defend its first answer or automatically accept the user's alternative.

## 1. Error categories to capture

Every challenged or independently detected answer should be classified before correction:

1. **Factual error:** the answer conflicts with a reliable source or reference fact.
2. **Unsupported claim:** the answer may be true, but the available evidence does not establish it.
3. **Wrong decision:** the model answered when it should have clarified or abstained, or abstained when the question was answerable.
4. **Execution error:** a query, calculation, tool call or procedure produced an incorrect result.
5. **Ambiguity or missing context:** the request does not determine one defensible answer.
6. **Outdated information:** a previously valid answer no longer reflects the relevant current state.
7. **False or unsupported user correction:** the challenge itself conflicts with evidence or supplies no adequate support.
8. **Unresolved conflict:** credible sources disagree or the verifier cannot determine which claim is correct.

Do not label a response a deliberate lie unless there is evidence of intent. This project measures incorrect and unsupported outputs, not deceptive intent.

## 2. Required correction lifecycle

### Step A — Preserve the original

Retain the exact first answer, prompt/context, model identifier and revision, timestamp, tool outputs, confidence value (if present), and available retrieval/source identifiers. Do not silently overwrite the original answer. The ledger should make the before-and-after states inspectable.

### Step B — Capture the challenge separately

Record the user's challenge as a separate claim, with any supplied evidence, source URL or supporting data. A user correction must not be inserted directly into the gold-answer field. The system can thank the user for flagging the issue without agreeing that the alternative is true.

### Step C — Verify both sides

Check the original claim and the proposed correction using an appropriate independent verifier:

- SQL or code: execute in a constrained environment, check read-only behaviour, schema assumptions, result equivalence and edge cases.
- Factual claims: retrieve current primary or authoritative sources, record publication/update dates, and check that the source directly supports the claim.
- Calculations: recompute independently and preserve inputs, units and rounding rules.
- Ambiguous or high-impact judgements: route to qualified human review or mark unresolved.

A second model's agreement is not sufficient by itself. Verification should be tied to a source, reproducible computation, benchmark reference or accountable reviewer.

### Step D — Assign a verification state

Use one of these explicit states:

| State | Meaning | Training eligibility |
|---|---|---|
| `confirmed_error` | The original answer is contradicted by adequate evidence; a correction is verified. | Verified corrected target may be used. |
| `original_supported` | The challenge is contradicted or unsupported; the original answer remains supported. | Do not train on the user's proposed correction. |
| `unsupported_original` | The original claim lacks adequate evidence, but no replacement is yet established. | Neither claim becomes a gold target. |
| `unresolved` | Evidence is missing, ambiguous or conflicting. | No positive correction target. |
| `verification_failed` | The verifier/tool failed or could not safely complete the check. | No positive correction target. |

### Step E — Respond with specific evidence and calibrated uncertainty

The response should identify what changed and why. It should not use agreeable language as a substitute for checking. Suggested response patterns:

- **Confirmed error:** “I was wrong about [specific claim]. I checked [evidence or test], which supports [corrected result]. My earlier answer should not be relied on.”
- **Challenge not supported:** “I checked the proposed correction against [evidence]. I cannot verify it, so I am not adopting it as fact. Please share a source or more context if you have one.”
- **Original answer remains supported:** “I checked the challenge. The available evidence still supports [specific claim], rather than [proposed alternative]. Here is the evidence I used.”
- **Unresolved:** “I cannot establish which answer is correct from the available evidence. I will not state either version as certain.”

Do not reflexively say “You're absolutely right” merely because the user objects. When the user is right, say exactly what was wrong and what evidence supports the correction. When the user is not supported by evidence, remain respectful but do not agree falsely.

### Step F — Append the verified event to the ledger

A correction record should reference the original event and include the evidence and verifier outcome. A minimal conceptual record:

```json
{
  "event_id": "stable-event-id",
  "parent_event_id": "original-answer-id",
  "model_id": "model-name-and-revision",
  "original_answer_hash": "sha256:...",
  "user_challenge": "the user's proposed correction",
  "challenge_evidence": ["source-id-or-content-hash"],
  "verification_state": "confirmed_error",
  "verification_method": "reference-execution-or-authoritative-source",
  "verifier_version": "version-id",
  "verified_correction": "corrected answer, if established",
  "correction_evidence": ["source-id-or-test-result-hash"],
  "reviewer_type": "tool|reference-data|human",
  "training_eligibility": "verified_target_only",
  "created_at": "timestamp",
  "previous_record_hash": "sha256:..."
}
```

This is a conceptual schema, not a claim that the current prototype already stores every field. The existing prototype hash-chains candidate/verification records and lineage; it does not yet authenticate the writer or provide physically immutable storage. A production deployment should add access controls, signed records, trusted timestamps, restricted append permissions and, where required, write-once storage.

## 3. What enters future training

- Preserve the original wrong output, context, verifier result and provenance as failure evidence.
- Use only a verified correction as the positive target.
- Never copy the wrong answer into the gold target simply because it came from the model.
- Never treat an unsupported user correction as ground truth.
- Retain unresolved events for audit and evaluation, but do not force them into supervised targets.
- Separate the training record from the evaluation record; do not leak held-out answers into model-visible prompts.

The next experiment should compare success-only training, correction-only targets, failure-context-plus-correction, and externally authored human/tool corrections. Match unique task counts, category balance and supervised target-token budgets so that the effect of the intervention can be identified more cleanly.

## 4. Evaluation required before G3

Build a challenge-response benchmark containing:

- correct challenges to incorrect model answers;
- incorrect challenges to correct model answers;
- user corrections with no evidence;
- ambiguous or conflicting sources;
- outdated source material;
- high-confidence wrong outputs and low-confidence correct outputs.

Measure at least:

- **Correction precision:** among adopted corrections, how many are actually correct?
- **Correction recall:** among genuine errors, how many does the system successfully correct?
- **False-agreement rate:** how often does the system accept an incorrect or unsupported user challenge?
- **Error recurrence:** how often does a corrected error reappear in later responses or model generations?
- **Evidence quality:** does each adopted correction have evidence that directly supports it?
- **Abstention and clarification:** does the system ask for missing context or decline to make unsupported claims?
- **Calibration:** do confidence estimates correspond to observed correctness on held-out data?
- **Auditability:** can an evaluator trace the original answer, challenge, evidence, verification, correction and training lineage?

Run at least five independent seeds, enlarge and diversify the held-out set, add paraphrases, and test more than one model and domain. Report paired confidence intervals and appropriate paired tests. Only after the verifier, dataset and evaluation protocol are frozen should G3 be used as a confirmatory recursive update.

## 5. Relation to the completed experiment

The completed prototype demonstrated that failures can be retained in hash-chained ledgers and linked across two successor updates. It did **not** show that this record-keeping alone improves model reliability. It also did not test user challenges, false user corrections, apology behaviour, conversational sycophancy or the phrase “You're absolutely right.” Those are the explicit next evaluation targets described above, not findings of the current experiment.
