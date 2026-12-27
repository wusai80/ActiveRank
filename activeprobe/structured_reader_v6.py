"""Structured reader candidate with deterministic consistency checks/rendering.

Internal consistency is not visual truth. No reference answers are accepted.
"""
import math
from decimal import Decimal
from .utility_measurement import exact_keys, nonempty

SCHEMA = "structured-reader-v6"
PROMPT = '''Read the single image for the question, using only visible evidence. Return exactly this JSON structure:
{"schema":"structured-reader-v6","quote_id":"image1","status":"readable","subject":"brief subject only","facts":[],"differences":[],"limitations":[]}
status is readable or unreadable. A readable but irrelevant or unlabeled image is readable. Subject is a short identification, NOT a numerical explanation. Do not guess objects or headings. For an irrelevant photo return no facts or differences and a local limitation.
Each fact has exactly: {"id":"f1","value":12,"unit":"%","qualifier":"exact","series":"series name","period":null,"scope":"quantity and population definition","components":["bottom segment label","top segment label"],"basis":"printed","locator":{"kind":"bracket","start":"baseline","end":"top segment label","covers":["bottom segment label","top segment label"]}}.
This is a schema example, NOT evidence: never copy example numbers or labels into readings. Use at most 16 concise question-relevant facts. value is a JSON number or nonempty string for names/dates/statements. Unit is a printed unit string or null if absent. Preserve scale such as thousands and millions. qualifier is exact, approximately, over, under, at_most, at_least, or unspecified; preserve printed qualifiers. period is visible year/date or null, never infer from question. scope describes the measured quantity, including adjusted/unadjusted, average/period-end or market ONLY when visible. Do not invent missing headings or causal drivers. Components are visible segment labels for aggregates, ordered bottom-to-top; [] for nonsegmented values. Unlabeled chart categories remain unnamed or described by color, not inferred OS names.
basis must be printed in this diagnostic. Prefer printed numbers/table cells for the SAME quantity. Do not estimate unlabeled quantities in this diagnostic: keep that limitation explicit. For a bracket, first trace the bracket's baseline and top endpoint in the image, then list every covered colored segment using the exact legend strings. locator.kind=bracket, start=baseline, end=the LAST covered segment label; locator.covers and components must be IDENTICAL ordered lists. Do not say a combined bracket stops at an earlier segment. If association is ambiguous, omit that fact and state the ambiguity; do not force a mapping.
For other facts locator.kind is cell, label, or prose; start and end are null; covers=[]. Keep one canonical scope string for the same quantity across years/series. Put numbers only in facts, not in subject or limitations. Limitations are at most 4 short statements of missing information or source ambiguity, local to this image. Do not produce a freeform answer, derived values, or geometry narrative.
Optional differences contain exactly {"id":"d1","minuend":"f2","subtrahend":"f1"}; choose only useful comparisons between two exact printed numeric facts with identical unit/scope/components, and different periods OR different series but not both. Supply no calculation result: the program computes it. No differences for approximate/bounded numbers or unrelated quantities. Different source scope must stay separate. If a printed growth annotation disagrees with arithmetic from rounded bar labels, preserve both printed facts without silently correcting the annotation. Keep text fields concise; the deterministic rendered observation must fit 2000 characters. JSON structure may be longer. Output only the schema above.'''


def _text(value, limit=240):
    nonempty(value)
    if len(value) > limit or "\n" in value or "\r" in value:
        raise ValueError("text field too long or multiline")


def _strings(values, maximum=16):
    if not isinstance(values, list) or len(values) > maximum:
        raise ValueError("invalid string list")
    for value in values:
        _text(value)
    if len(values) != len(set(values)):
        raise ValueError("duplicate list entries")


def _fmt(value):
    if isinstance(value, str):
        return value
    return format(Decimal(str(value)).normalize(), "f")


def validate_and_render(result, quote_id):
    exact_keys(result, ("schema", "quote_id", "status", "subject", "facts", "differences", "limitations"))
    if result["schema"] != SCHEMA or result["quote_id"] != quote_id:
        raise ValueError("wrong schema or evidence ID")
    if result["status"] not in ("readable", "unreadable"):
        raise ValueError("invalid readability")
    _text(result["subject"], 120)
    _strings(result["limitations"], 4)
    facts = result["facts"]
    if not isinstance(facts, list) or len(facts) > 16:
        raise ValueError("invalid fact count")
    if result["status"] == "unreadable" and facts:
        raise ValueError("unreadable evidence cannot contain certified facts")
    if not facts and not result["limitations"]:
        raise ValueError("missing local limitation for empty reading")
    by_id = {}; quantities = {}; lines = [f"{result['status']}: {result['subject']}."]
    for f in facts:
        exact_keys(f, ("id", "value", "unit", "qualifier", "series", "period", "scope", "components", "basis", "locator"))
        _text(f["id"], 30)
        if f["id"] in by_id:
            raise ValueError("duplicate fact ID")
        value = f["value"]
        if type(value) in (float, int):
            if not math.isfinite(value):
                raise ValueError("nonfinite number")
        elif isinstance(value, str):
            _text(value)
        else:
            raise ValueError("value must be number or text")
        for key in ("series", "scope"):
            _text(f[key], 140)
        for key in ("unit", "period"):
            if f[key] is not None:
                _text(f[key], 80)
        if f["qualifier"] not in ("exact", "approximately", "over", "under", "at_most", "at_least", "unspecified"):
            raise ValueError("unknown qualifier")
        if f["basis"] != "printed":
            raise ValueError("v6 diagnostic excludes estimates; preserve missing-value limitation")
        _strings(f["components"])
        loc = f["locator"]
        exact_keys(loc, ("kind", "start", "end", "covers"))
        _strings(loc["covers"])
        if loc["kind"] == "bracket":
            if not f["components"] or loc["covers"] != f["components"]:
                raise ValueError("bracket components/coverage conflict")
            if loc["start"] != "baseline" or loc["end"] != loc["covers"][-1]:
                raise ValueError("bracket endpoint conflicts with covered segment order")
        elif loc["kind"] in ("cell", "label", "prose"):
            if loc["start"] is not None or loc["end"] is not None or loc["covers"]:
                raise ValueError("non-bracket has spurious boundaries")
        else:
            raise ValueError("unknown locator kind")
        quantity = (f["series"], f["period"], f["scope"], f["unit"], tuple(f["components"]))
        if quantity in quantities:
            raise ValueError("duplicate or conflicting canonical quantity; preserve source conflict as limitation")
        quantities[quantity] = f["id"]
        by_id[f["id"]] = f
        period = f" @{f['period']}" if f["period"] is not None else ""
        unit = f["unit"] if f["unit"] is not None else "unit not printed"
        component = f"; covers {' + '.join(f['components'])}" if f["components"] else ""
        location = f"; bracket baseline→{loc['end']}" if loc["kind"] == "bracket" else ""
        lines.append(f"{f['id']}: {f['series']}{period}; {f['scope']} = {_fmt(value)} [{unit}; {f['qualifier']}; printed{component}{location}].")
    differences = result["differences"]
    if not isinstance(differences, list) or len(differences) > 4:
        raise ValueError("invalid difference count")
    difference_ids = set(); computations = []
    for d in differences:
        exact_keys(d, ("id", "minuend", "subtrahend"))
        _text(d["id"], 30)
        if d["id"] in by_id or d["id"] in difference_ids:
            raise ValueError("duplicate calculation ID")
        difference_ids.add(d["id"])
        for key in ("minuend", "subtrahend"):
            if not isinstance(d[key], str) or d[key] not in by_id:
                raise ValueError("unknown calculation operand")
        a, b = by_id[d["minuend"]], by_id[d["subtrahend"]]
        if a["id"] == b["id"] or any(type(f["value"]) not in (int, float) or f["qualifier"] != "exact" for f in (a, b)):
            raise ValueError("difference needs distinct exact numeric operands")
        if any(a[k] != b[k] for k in ("unit", "scope", "components")):
            raise ValueError("difference mixes units or quantity scope")
        if (a["series"] != b["series"]) == (a["period"] != b["period"]):
            raise ValueError("difference must vary series OR period, not both/neither")
        delta = Decimal(str(a["value"])) - Decimal(str(b["value"]))
        if not math.isfinite(float(delta)):
            raise ValueError("computed difference is nonfinite")
        unit = "percentage points" if a["unit"] == "%" else a["unit"]
        computation = {"id": d["id"], "minuend": a["id"], "subtrahend": b["id"], "value": float(delta),
                       "unit": unit, "scope": a["scope"]}
        computations.append(computation)
        lines.append(f"{d['id']}: computed {a['id']} − {b['id']} = {_fmt(delta)} [{unit or 'unit not printed'}]; scope unchanged.")
    lines.extend("Limitation (this image): " + x for x in result["limitations"])
    content = "\n".join(lines)
    if len(content) > 2000:
        raise ValueError("rendered observation exceeds 2000 characters; no truncation allowed")
    return {"observation": {"quote_id": quote_id, "content": content}, "computations": computations,
            "internal_consistency_pass": True, "visual_truth_verified": False}
