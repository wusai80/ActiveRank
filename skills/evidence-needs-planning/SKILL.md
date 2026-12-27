---
name: evidence-needs-planning
description: Plan the minimum evidence needed to answer a question before retrieval or ranked-source budget allocation. Separate explicit constraints, question-given scope, tentative entity bindings, and optional verification; use when premature assumptions or over-demanding evidence distort retrieval needs.
---

# Evidence Needs Planning

Produce an evidence plan grounded in the question and the currently visible material. Preserve the downstream task: generating needs does not authorize changing a reader prompt, query, ranking, budget, or evaluation rule.

Read [the planning guide](references/planning-guide.md) when generating or reviewing a plan. For structured experiment integration, also read [the output contract](references/output-contract.md).

The essential distinction is between a condition the question asks you to resolve and a fact that frames the question. Attach unresolved needs to the former. A missing explicit proof for the latter is not automatically a new retrieval objective. If visible material contradicts the framing, expose that conflict. If the downstream reader imposes a stricter proof requirement, report the contract risk instead of quietly redefining the task.

Keep unresolved entities and ambiguous predicates open until the supplied evidence distinguishes them. A plausible first match is a candidate, not an instruction to search only for facts about that candidate.

For ranked queues, pass the resulting missing relations and their supporting record IDs to the existing allocator. Separate the importance of a missing relation from the likelihood that the unseen tail contains it. Keep evidence the final reader needs in its selected prefix; the reader does not inherit the planner's observations or notes unless the task explicitly forwards them.

Validation has two levels: schema checks can reject nonexistent evidence IDs and unanchored requirements; semantic review must still check scope preservation, entity commitments, and question interpretation. Successful schema validation does not establish that a plan is correct or improves answers.

This skill adapts planning and sufficiency ideas from [STRIDE](https://arxiv.org/abs/2604.17405), [AmbigQA](https://aclanthology.org/2020.emnlp-main.466/), and [Sufficient Context](https://github.com/hljoren/sufficientcontext). It is an experimental adaptation for evidence needs and source budgets, not an implementation or validated extension of those complete methods.
