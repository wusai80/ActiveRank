"""Validate external calibration reviews and expose disagreement without inventing truth."""
from .utility_measurement import DIMENSIONS, exact_keys, nonempty, quality


def review_template(case_ids, packet_hash):
    return {"reviewer_identity": None, "independent_from_predictor": None,
            "reference_first_attested": None, "completed": False,
            "source_packet_sha256": packet_hash,
            "cases": [{"case_id": cid, "reference_status": "pending", "answer_status": "pending",
                       "dimensions": None, "reason": None} for cid in case_ids]}


def identity_key(identity):
    if not isinstance(identity, dict):
        raise ValueError("reviewer identity is required")
    if identity.get("kind") == "human":
        exact_keys(identity, ("kind", "id"))
        nonempty(identity["id"])
        return ("human", identity["id"].strip().casefold())
    if identity.get("kind") == "model":
        exact_keys(identity, ("kind", "id", "service", "model"))
        for value in identity.values(): nonempty(value)
        return ("model", identity["model"].strip().casefold())
    raise ValueError("unknown reviewer kind")


def validate_review(review, case_ids, packet_hash, predictor_model):
    exact_keys(review, ("reviewer_identity", "independent_from_predictor", "reference_first_attested",
                        "completed", "source_packet_sha256", "cases"))
    key = identity_key(review["reviewer_identity"])
    if key == ("model", predictor_model.strip().casefold()):
        raise ValueError("same-model self-evaluation is not an independent review")
    if (review["completed"] is not True or review["independent_from_predictor"] is not True
            or review["reference_first_attested"] is not True):
        raise ValueError("review is pending or required attestations are missing")
    if review["source_packet_sha256"] != packet_hash:
        raise ValueError("review belongs to a different packet")
    if not isinstance(review["cases"], list):
        raise ValueError("case list required")
    ids = [c.get("case_id") for c in review["cases"]]
    if len(ids) != len(set(ids)) or set(ids) != set(case_ids):
        raise ValueError("every case must be reviewed exactly once")
    grades = {}
    for case in review["cases"]:
        exact_keys(case, ("case_id", "reference_status", "answer_status", "dimensions", "reason"))
        if case["reference_status"] not in ("scorable", "reference_uncertain"):
            raise ValueError("invalid reference status")
        if case["reference_status"] == "reference_uncertain" and case["answer_status"] != "reference_uncertain":
            raise ValueError("uncertain reference cannot receive an answer score")
        grades[case["case_id"]] = quality({"item_id": case["case_id"], "status": case["answer_status"],
                                           "dimensions": case["dimensions"], "reason": case["reason"]})
    return key, grades


def compare_reviews(first, second, case_ids, packet_hash, predictor_model="deepseek-flash"):
    if len(case_ids) != len(set(case_ids)):
        raise ValueError("duplicate expected case ID")
    key_a, grades_a = validate_review(first, case_ids, packet_hash, predictor_model)
    key_b, grades_b = validate_review(second, case_ids, packet_hash, predictor_model)
    if key_a == key_b:
        raise ValueError("two runs of the same model or the same human do not count as two independent reviewers")
    cases_a = {c["case_id"]: c for c in first["cases"]}
    cases_b = {c["case_id"]: c for c in second["cases"]}
    rows, differences, exact_dimensions = [], [], 0
    for cid in case_ids:
        a, b = cases_a[cid], cases_b[cid]
        qa, qb = grades_a[cid], grades_b[cid]
        same_status = (a["reference_status"], a["answer_status"]) == (b["reference_status"], b["answer_status"])
        same_dimensions = a["dimensions"] == b["dimensions"]
        if qa is not None and qb is not None:
            differences.append(abs(qa - qb))
            exact_dimensions += same_dimensions
        rows.append({"case_id": cid, "q_a": qa, "q_b": qb,
                     "reference_status_disagreement": a["reference_status"] != b["reference_status"],
                     "requires_adjudication": not same_status or not same_dimensions,
                     "consensus_quality": qa if same_status and same_dimensions else None,
                     "final_quality": None})
    return {"case_count": len(case_ids), "mutually_scorable_count": len(differences),
            "score_mean_absolute_difference": sum(differences) / len(differences) if differences else None,
            "dimension_exact_agreement_count": exact_dimensions,
            "reference_status_disagreements": sum(r["reference_status_disagreement"] for r in rows),
            "adjudication_count": sum(r["requires_adjudication"] for r in rows),
            "identity_and_independence": "reviewer-supplied metadata, not independently authenticated",
            "truth_validated": False, "ready_for_H1": False, "cases": rows}
