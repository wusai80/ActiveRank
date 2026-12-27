"""Label-first reader policy candidate; leaves frozen readers unchanged."""
from copy import deepcopy


CONSTRAINTS = {
    "version": "label-first-v5-candidate",
    "target_characters": 1200,
    "hard_max_characters": 2000,
    "priority": "Preserve question-relevant entities, requested years, numbers, units, labels, qualifiers and limitations.",
    "numeric_provenance": (
        "For the SAME quantity, readable printed numbers and table cells take precedence over visual estimates from bar heights, areas or axes. "
        "Transcribe printed values and their associated series/category/year/unit exactly. A bracket value belongs to the full span it marks; "
        "do not assign a combined value to one subsegment. Do not replace printed values with approximate geometry or derive an alternative "
        "difference from geometry when the corresponding printed operands exist. If printed labels appear inconsistent with geometry, "
        "report the printed facts and the conflict without silently correcting them."
    ),
    "calculation": (
        "Keep observed, computed and estimated facts distinct. If arithmetic helps the question, label it computed and state its operands, "
        "unit and scope. A difference of percentages is in percentage points. Estimate an unlabeled quantity only when relevant to the question; "
        "mark it approximate, and avoid unsupported precision. Do not treat a labeled combined quantity as the requested narrower quantity."
    ),
    "scope": (
        "Preserve distinctions such as driving versus stops, period-end versus average, market, population and upper bounds. "
        "Do not invent absent headings, legends, series mappings or dates from prior knowledge. Missing labels in this image do not prove "
        "that other evidence cannot answer."
    ),
    "compression": (
        "Use concise semicolon-separated facts. Omit unrelated rows and years; retain relevant qualifications. For irrelevant evidence, "
        "identify its actual subject and missing requested information in 1-2 sentences. Distinguish unreadable from readable but irrelevant or unlabeled."
    ),
}


def reader_payload(payload):
    if not isinstance(payload, dict) or set(payload) != {"question", "evidence"}:
        raise ValueError("unexpected reader payload; only question and evidence allowed")
    return {**deepcopy(payload), "reading_constraints": deepcopy(CONSTRAINTS)}
