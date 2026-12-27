# Structured experiment contract

The planner adds a `needs_plan` object to the existing selector response; existing source judgments and quotas remain present. The task adapter supplies concrete source names, visible evidence IDs, numeric budget and response validation. This contract is for machine-readable experiments, not mandatory formatting for ordinary conversation.

```json
{
  "answer_type": "requested entity or value type",
  "abstract_steps": ["reasoning steps expressed with entity types or variables"],
  "requirements": [
    {
      "id": "N1",
      "question_span": "exact nonempty substring of the question",
      "kind": "explicit_constraint",
      "relation": "condition or relation to establish without assuming an answer",
      "sources": ["text", "image"],
      "status": "open",
      "evidence_ids": []
    }
  ],
  "bindings": [
    {
      "requirement_id": "N1",
      "candidate": "candidate identified in visible material",
      "status": "tentative",
      "evidence_ids": ["I01"]
    }
  ],
  "alternatives": [],
  "optional_checks": [],
  "reader_contract_risks": [],
  "source_need_ids": {"text": ["N1"], "image": ["N1"]}
}
```

The example illustrates field types; do not copy its strings or force its source assignment. `bindings` may be empty when no candidate is supported by visible material. Every supplied binding must cite at least one visible record; a citation's semantic adequacy still requires review.

Allowed requirement kinds: `explicit_constraint`, `given_scope`. Statuses: `open`, `supported`, `conflicted`, `given`. Reserve `given` for question-given scope and `supported` for a relation with visible evidence. `conflicted` also requires a visible citation.

Bindings use `tentative`, `supported`, or `conflicted`. Alternatives are objects with `reading`, `requirement_ids`, and `evidence_ids`; they are interpretations, not invented evidence. Optional checks use `check` and `why_optional`. Reader contract risks are short strings. `source_need_ids` refers only to listed requirements relevant to retaining or extending that source's prefix.

Do not include answers, official support labels, gold ranks, or audit comments. The planner must not fill unknown evidence from an unseen tail. Reader inputs contain only the selected original records and any predefined shared context, unless a separate experiment explicitly tests forwarding plans.

Structural validation cannot determine whether a quoted question span genuinely entails a requirement, whether a semantic bridge is valid, or whether a cited record supports a candidate. Report these limitations and inspect them separately.
