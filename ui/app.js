(() => {
  const tabs = [...document.querySelectorAll('.nav-link')];
  const panels = [...document.querySelectorAll('.tab-panel')];
  const breadcrumb = document.getElementById('breadcrumb-current');
  const labels = { overview: 'OVERVIEW', method: 'METHODOLOGY', ledger: 'EVIDENCE LEDGER', evaluation: 'EVALUATION', deliverables: 'DELIVERABLES' };

  function activate(name) {
    tabs.forEach(button => button.classList.toggle('active', button.dataset.tab === name));
    panels.forEach(panel => panel.classList.toggle('active', panel.id === `tab-${name}`));
    breadcrumb.textContent = labels[name] || 'OVERVIEW';
    window.scrollTo({ top: 0, behavior: 'smooth' });
  }
  tabs.forEach(button => button.addEventListener('click', () => activate(button.dataset.tab)));
  document.querySelectorAll('[data-go]').forEach(button => button.addEventListener('click', () => activate(button.dataset.go)));

  const recordButton = document.getElementById('copyRecord');
  if (recordButton) {
    recordButton.addEventListener('click', async () => {
      const record = {
        "candidate_response": {
                "clarification": null,
                "confidence": 0.96,
                "decision": "answer",
                "evidence_note": "Fixture: intentionally overconfident wrong answer.",
                "raw_text": null,
                "sql": "SELECT 1 AS unsupported_answer"
        },
        "candidate_target": "{\"decision\": \"answer\", \"sql\": \"SELECT 1 AS unsupported_answer\", \"clarification\": null, \"evidence_note\": \"Fixture: intentionally overconfident wrong answer.\", \"confidence\": 0.96, \"raw_text\": null}",
        "category": "answerable",
        "confidence": 0.96,
        "corrected_target": "{\"decision\":\"answer\",\"sql\":\"SELECT substr(o.order_date, 1, 7) AS month, ROUND(SUM(oi.quantity * p.unit_price), 2) AS sales FROM orders o JOIN order_items oi ON oi.order_id = o.order_id JOIN products p ON p.product_id = oi.product_id GROUP BY month ORDER BY month\",\"clarification\":null,\"evidence_note\":\"All referenced fields are available in the supplied schema.\",\"confidence\":0.85}",
        "failure_type": "result_mismatch",
        "generation": "G0_fixture",
        "model_revision": "fixture-candidates-v1 (not an LLM)",
        "parent_record_id": null,
        "prev_hash": "0000000000000000000000000000000000000000000000000000000000000000",
        "prompt": "Break down the total order value by month.",
        "record_hash": "dfb94f155c7a1b8d1507ed2441560d77a76eb67b7d303624373c203de5962da3",
        "sample_id": "FIX-0001",
        "selection_policy": "fixture-demonstration",
        "task_id": "TRN-0001",
        "training_split": "train",
        "verification": {
                "candidate_rows": [
                        [
                                1
                        ]
                ],
                "executed": true,
                "expected_decision": "answer",
                "is_correct": false,
                "observed_decision": "answer",
                "outcome": "result_mismatch",
                "reason": "Candidate result differs from the reference result.",
                "reference_rows": [
                        [
                                "2026-01",
                                1191.0
                        ],
                        [
                                "2026-02",
                                1170.0
                        ],
                        [
                                "2026-03",
                                1191.0
                        ],
                        [
                                "2026-04",
                                417.0
                        ],
                        [
                                "2026-05",
                                897.0
                        ],
                        [
                                "2026-06",
                                1182.0
                        ]
                ]
        },
        "verifier_status": "result_mismatch"
};
      const payload = JSON.stringify(record, null, 2);
      try {
        if (navigator.clipboard && window.isSecureContext) {
          await navigator.clipboard.writeText(payload);
        } else {
          const field = document.createElement('textarea');
          field.value = payload;
          field.setAttribute('readonly', '');
          field.style.position = 'fixed';
          field.style.opacity = '0';
          document.body.appendChild(field);
          field.select();
          const copied = document.execCommand('copy');
          field.remove();
          if (!copied) throw new Error('Clipboard copy was not permitted');
        }
        recordButton.innerHTML = 'Copied <span>✓</span>';
        setTimeout(() => recordButton.innerHTML = 'Copy record JSON <span>↗</span>', 1800);
      } catch {
        recordButton.textContent = 'Clipboard unavailable';
      }
    });
  }
})();
