# Planning guide

First describe the reasoning operation over entity types or unresolved variables: identify, retrieve an attribute, compare, intersect, compose, or count. Establish the requested answer type. Do not fill an unresolved variable with a familiar answer before considering the question's constraints.

Ground each requirement in a verbatim span of the question. Preserve qualifiers, quantifiers, and the modality of the requested observation. Distinguish:

- **Explicit constraint:** something the answer must satisfy or an attribute needed for the requested operation.
- **Given scope:** the population or relation presented as the question's setup. Retain this scope; do not create a separate verification task merely because a source repeats it incompletely.
- **Interpretation:** a reading of an ambiguous predicate or a tentative entity assignment. Label it and preserve a materially different reading when it could change the needed source.
- **Optional check:** an additional fact the planner would like to verify, with a reason why it is not required by the question as written.

Inspect the available material against these requirements. Cite the visible record IDs for supported or conflicting claims. A blank field means the field supplies no value; it is neither a negative fact nor a license to fill in a value. A record title identifies a record but does not prove every relationship involving that title.

Keep the granularity of an observation aligned with the question. A visual feature, a formal symbol, a plot description, and an entity's affiliation are different predicates. Do not silently strengthen or weaken one into another. Identify a semantic bridge when using it, and check whether the downstream task allows that bridge.

When one interpretation fits a preview item but conflicts with another condition, revisit the binding or predicate. Do not automatically transform the task into finding a missing fact about the first matched entity. Preserve relevant alternatives without inventing unseen documents or candidate names.

For each source, name the remaining relation it could contribute and which requirement it serves. A source can already contain sufficient evidence for one condition while another condition remains unresolved. Pure comparison or intersection of established facts does not itself require new retrieval.

Distinguish evidence demand from recoverability. An essential missing fact may be absent from the ranked horizon; weak head results do not prove either that deeper results are useless or that they will resolve the gap. Use supplied statistical priors as advisory estimates, not observations of the tail.

Respect the actual reader contract. Do not pass planner assumptions off as evidence. If question-given scope, semantic bridging, or ambiguous wording may cause a strict reader to abstain, record that risk without pretending a different budget has repaired it. Keep optional checks out of mandatory needs unless a question constraint or an observed contradiction justifies promotion.

Keep the plan minimal. Every mandatory requirement must contribute to answering the original question. Use an empty alternatives/checks list when no material issue exists; do not manufacture ambiguity or audit work for every query.

For budget allocation, make the plan and quota decision in the same model call when the existing workflow permits it. Do not add an iterative search or a second model call merely to apply this skill.
