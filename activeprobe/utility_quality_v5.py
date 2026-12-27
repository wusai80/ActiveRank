"""Candidate quality rule with explicit defects, not a replacement for v3/v4.

This module validates annotations and computes scores; it cannot establish that
an evaluator's source interpretation or defect allocation is semantically true.
"""
from .utility_measurement import exact_keys, nonempty
from .utility_atomic_review import TAGS

SCHEMA = "quality-v5-candidate"
EXTRA_FIDELITY = 0.5  # Prespecified design choice, not an empirically fitted weight.


def _ids(values, *, allow_empty=False):
    if not isinstance(values, list) or (not values and not allow_empty):
        raise ValueError("expected a list of IDs")
    for value in values:
        nonempty(value)
    if len(values) != len(set(values)):
        raise ValueError("duplicate IDs")
    return set(values)


def score_item(item, unit_ids, source_ids, answer_text):
    """Require explicit extra-claim disposition, source basis and no duplicate charge.

    Unit defects may affect multiple units. The same defect ID must never be
    charged again as an extra error. Different IDs for the same semantic defect
    still require human/model review; this check is deliberately not advertised
    as a semantic double-count detector.
    """
    exact_keys(item, ("item_id", "reference_status", "units", "extra_claims", "reason"))
    nonempty(item["item_id"]); nonempty(item["reason"]); nonempty(answer_text)
    required = _ids(unit_ids)
    sources = _ids(source_ids)
    if item["reference_status"] == "reference_uncertain":
        if item["units"] is not None or item["extra_claims"] is not None:
            raise ValueError("uncertain reference cannot receive scores or error dispositions")
        return {"schema": SCHEMA, "reference_status": "reference_uncertain", "base": None,
                "fidelity": None, "Q": None, "unit_credits": None,
                "extra_materiality": None, "requires_adjudication": True}
    if item["reference_status"] != "scorable" or not isinstance(item["units"], list):
        raise ValueError("invalid reference status or units")
    credits = {}; charged = set()
    for unit in item["units"]:
        exact_keys(unit, ("unit_id", "credit", "error_tags", "defect_ids", "reason"))
        uid = unit["unit_id"]
        if not isinstance(uid, str) or uid not in required or uid in credits:
            raise ValueError("unknown or duplicate unit")
        value = unit["credit"]
        if type(value) not in (int, float) or value not in (0, .5, 1):
            raise ValueError("credit must be numeric 0, 0.5 or 1")
        tags = _ids(unit["error_tags"], allow_empty=True)
        defects = _ids(unit["defect_ids"], allow_empty=True)
        if not tags <= TAGS or (value == 1 and (tags or defects)) or (value < 1 and (not tags or not defects)):
            raise ValueError("unit credit must agree with error tags and defect allocation")
        nonempty(unit["reason"])
        credits[uid] = value
        charged.update(defects)
    if set(credits) != required:
        raise ValueError("missing required units")
    if not isinstance(item["extra_claims"], list):
        raise ValueError("extra claims must be a list, including an explicit empty list")
    seen = set(); dispositions = []
    for claim in item["extra_claims"]:
        exact_keys(claim, ("defect_id", "answer_excerpt", "source_ids", "source_basis", "materiality", "reason"))
        did = claim["defect_id"]
        nonempty(did); nonempty(claim["answer_excerpt"])
        nonempty(claim["source_basis"]); nonempty(claim["reason"])
        if did in seen or did in charged:
            raise ValueError("duplicate extra defect or double charge across unit and extra error")
        if claim["answer_excerpt"] not in answer_text:
            raise ValueError("extra claim must quote an actual answer span")
        if not _ids(claim["source_ids"]) <= sources:
            raise ValueError("extra claim cites an unavailable reference source")
        status = claim["materiality"]
        if status not in ("material", "immaterial", "unresolved"):
            raise ValueError("invalid materiality")
        seen.add(did)
        # Semantic IDs need not match between independent reviewers. Compare
        # actual answer spans and dispositions, preserving unresolved records.
        dispositions.append((claim["answer_excerpt"], status))
    unresolved = any(s == "unresolved" for _, s in dispositions)
    base = sum(credits.values()) / len(credits)
    fidelity = None if unresolved else EXTRA_FIDELITY if any(s == "material" for _, s in dispositions) else 1.0
    return {"schema": SCHEMA, "reference_status": "scorable", "base": base,
            "fidelity": fidelity, "Q": None if fidelity is None else base * fidelity,
            "unit_credits": [(u, credits[u]) for u in unit_ids],
            "extra_materiality": sorted(dispositions), "requires_adjudication": unresolved}


def compare_profiles(first, second):
    """Numeric equality alone never resolves a materiality/status disagreement.

    This is a local consistency check, not reviewer authentication or a complete
    independent-evaluation gate. Exact span differences conservatively escalate.
    """
    for result in (first, second):
        if result.get("schema") != SCHEMA:
            raise ValueError("wrong score version")
    agreement = all(first[k] == second[k] for k in ("reference_status", "unit_credits", "extra_materiality"))
    return {"numeric_agreement": first["Q"] is not None and first["Q"] == second["Q"],
            "profile_agreement": agreement,
            "requires_adjudication": not agreement or first["requires_adjudication"] or second["requires_adjudication"]}
