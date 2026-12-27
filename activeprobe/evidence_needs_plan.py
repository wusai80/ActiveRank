"""Structural checks for evidence plans; not a semantic correctness judge."""


def validate_needs_plan(plan, question, evidence_ids, sources=("text", "image"), context_sources=("text", "image", "table")):
    def check(ok, message):
        if not ok:
            raise ValueError(message)

    def string(value):
        return isinstance(value, str) and bool(value.strip())

    def strings(value):
        return isinstance(value, list) and all(string(x) for x in value)

    visible = set(evidence_ids)

    def citations(value, required=False):
        check(strings(value), "Evidence IDs must be strings")
        check(len(value) == len(set(value)) and set(value) <= visible, "Unknown or duplicate evidence ID")
        check(not required or bool(value), "Observed support/conflict requires evidence")

    check(isinstance(plan, dict), "Plan must be an object")
    check(set(plan) == {"answer_type", "abstract_steps", "requirements", "bindings", "alternatives", "optional_checks", "reader_contract_risks", "source_need_ids"}, "Unexpected plan fields")
    check(string(plan["answer_type"]), "Missing answer type")
    check(strings(plan["abstract_steps"]) and bool(plan["abstract_steps"]), "Missing abstract steps")
    requirements = plan["requirements"]
    check(isinstance(requirements, list) and bool(requirements), "Missing requirements")
    ids = set()
    for r in requirements:
        check(isinstance(r, dict) and set(r) == {"id", "question_span", "kind", "relation", "sources", "status", "evidence_ids"}, "Invalid requirement fields")
        check(string(r["id"]) and r["id"] not in ids, "Requirement ID must be unique")
        ids.add(r["id"])
        check(string(r["question_span"]) and r["question_span"] in question, "Requirement is not anchored to an exact question span")
        check(r["kind"] in ("explicit_constraint", "given_scope"), "Invalid requirement kind")
        check(string(r["relation"]), "Missing relation")
        check(strings(r["sources"]) and bool(r["sources"]) and set(r["sources"]) <= set(context_sources), "Invalid requirement sources")
        check(r["status"] in ("open", "supported", "conflicted", "given"), "Invalid requirement status")
        check(r["status"] != "given" or r["kind"] == "given_scope", "An unresolved answer condition cannot simply be given")
        citations(r["evidence_ids"], r["status"] in ("supported", "conflicted"))
    check(isinstance(plan["bindings"], list), "Bindings must be a list")
    for b in plan["bindings"]:
        check(isinstance(b, dict) and set(b) == {"requirement_id", "candidate", "status", "evidence_ids"}, "Invalid binding fields")
        check(b["requirement_id"] in ids and string(b["candidate"]), "Invalid candidate binding")
        check(b["status"] in ("tentative", "supported", "conflicted"), "Invalid binding status")
        citations(b["evidence_ids"], True)
    check(isinstance(plan["alternatives"], list), "Alternatives must be a list")
    for alt in plan["alternatives"]:
        check(isinstance(alt, dict) and set(alt) == {"reading", "requirement_ids", "evidence_ids"}, "Invalid alternative fields")
        check(string(alt["reading"]) and strings(alt["requirement_ids"]) and bool(alt["requirement_ids"]) and set(alt["requirement_ids"]) <= ids, "Invalid alternative requirements")
        citations(alt["evidence_ids"])
    check(isinstance(plan["optional_checks"], list), "Optional checks must be a list")
    for item in plan["optional_checks"]:
        check(isinstance(item, dict) and set(item) == {"check", "why_optional"} and all(string(v) for v in item.values()), "Invalid optional check")
    check(strings(plan["reader_contract_risks"]), "Invalid reader contract risks")
    mapping = plan["source_need_ids"]
    check(isinstance(mapping, dict) and set(mapping) == set(sources), "Invalid source mapping")
    byid = {r["id"]: r for r in requirements}
    for source, needs in mapping.items():
        check(strings(needs) and len(needs) == len(set(needs)) and set(needs) <= ids, "Source points to unknown or duplicate requirement")
        check(all(source in byid[n]["sources"] for n in needs), "Source mapping contradicts requirement sources")
    return {"requirements": len(requirements), "bindings": len(plan["bindings"]), "alternatives": len(plan["alternatives"]), "semantic_correctness_verified": False}
