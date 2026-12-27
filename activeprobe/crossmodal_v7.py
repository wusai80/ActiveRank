"""Small exposed-data cross-modal allocation experiment; no reader changes."""
from collections import Counter
from copy import deepcopy
import math
import re
from .utility_measurement import exact_keys, nonempty
from .utility_atomic_review import validate as validate_atomic

ACTIONS = ("TT", "TI", "II")
STOP = set("a an the of for to from in on and or is are was were what how did does as at by with which it its this that between".split())
UTILITY_PROMPT = ('Predict the actual improvement in YOUR revised answer from adding each evidence set, relative to reconsidering the same initial answer without new evidence. '
    'All methods share fixed within-modality ranks; you may only score the supplied action sets, never reorder or replace IDs. '
    'Consider what the current answer lacks, complementary evidence, duplicate facts, inconsistent scopes, and unsupported claims. '
    'A modality label alone is not evidence of usefulness. Candidate image observations are verified transcriptions, not raw pixels. '
    'Return only JSON {"scores":{"TT":0.0,"TI":0.0,"II":0.0,"T1":0.0,"I1":0.0,"ALT":0.0}}. '
    'Each finite score is predicted quality gain in [-1,1]; exactly these six action IDs. ALT is a diagnostic alternative, not an allowed primary allocation. Do not answer the question.')
RELEVANCE_PROMPT = ('Score the overall relevance of each supplied evidence set to the question. '
    'All methods share fixed within-modality ranks; score the supplied action sets without replacing or reordering IDs. '
    'The current observations and initial answer are provided as context. Evaluate topical and factual relevance, '
    'not expected change in the quality of a revised answer. Candidate image observations are verified transcriptions, not raw pixels. '
    'Return only JSON {"scores":{"TT":0.0,"TI":0.0,"II":0.0,"T1":0.0,"I1":0.0,"ALT":0.0}}. '
    'Each finite relevance score is in [0,1]; exactly these six action IDs. ALT is diagnostic only. Do not answer the question.')


def tokens(s):
    return [t for t in re.findall(r"[a-z0-9]+", s.lower()) if t not in STOP]


def bm25(question, candidates):
    docs = [Counter(tokens(c["content"])) for c in candidates]
    n = len(docs); avg = sum(sum(d.values()) for d in docs) / n
    df = Counter(t for d in docs for t in d)
    scores = {}
    for c, d in zip(candidates, docs):
        length = sum(d.values())
        scores[c["quote_id"]] = sum(math.log(1 + (n - df[t] + .5) / (df[t] + .5)) *
            (d[t] * 2.2) / (d[t] + 1.2 * (.25 + .75 * length / max(avg, 1)))
            for t in set(tokens(question)) if d[t])
    return scores


def cosine(a, b):
    a, b = Counter(tokens(a)), Counter(tokens(b))
    denominator = math.sqrt(sum(v*v for v in a.values()) * sum(v*v for v in b.values()))
    return sum(v * b[t] for t, v in a.items()) / denominator if denominator else 0.


def choose(scores):
    return min(ACTIONS, key=lambda a: (-scores[a], a))


def prepare_choices(state):
    """Rank each modality once, then permit only three budget-two prefixes."""
    candidates = state["candidates"]
    if len(candidates) != 4 or len({c["quote_id"] for c in candidates}) != 4:
        raise ValueError("fixed diagnostic pool needs four distinct candidates")
    scores = bm25(state["question"], candidates)
    ranked = {}
    for modality in ("text", "image"):
        ranked[modality] = sorted((c["quote_id"] for c in candidates if c["modality"] == modality), key=lambda i: (-scores[i], i))
        if len(ranked[modality]) != 2:
            raise ValueError("need exactly two items per modality")
    t, i = ranked["text"], ranked["image"]
    actions = {"TT": t, "TI": [t[0], i[0]], "II": i, "T1": [t[0]], "I1": [i[0]], "ALT": [t[1], i[0]]}
    return {"within_modality_ranks": ranked, "bm25_scores": scores, "actions": actions}


def ordinary_choices(state, prepared):
    by_id = {c["quote_id"]: c["content"] for c in state["candidates"]}
    scores = prepared["bm25_scores"]
    scale = max(scores.values()) or 1.
    prior = " ".join(o["content"] for o in state["observations"]) + " " + state["initial_answer"]["answer"]
    fusion = {}; diversity = {}
    for a in ACTIONS:
        x, y = prepared["actions"][a]
        fusion[a] = (scores[x] + scores[y]) / (2 * scale)
        diversity[a] = fusion[a] - .25 * cosine(by_id[x], by_id[y]) - .25 * (cosine(by_id[x], prior) + cosine(by_id[y], prior)) / 2
    return {"bm25_fusion": {"choice": choose(fusion), "scores": fusion},
            "fixed_quota": {"choice": "TI", "scores": None},
            "state_diversity": {"choice": choose(diversity), "scores": diversity}}


def predictor_payload(state, prepared):
    exact_keys(state, ("q_id", "question", "observations", "candidates", "initial_answer"))
    return {"question": state["question"], "observations": deepcopy(state["observations"]),
            "initial_answer": deepcopy(state["initial_answer"]), "candidates": deepcopy(state["candidates"]),
            "actions": deepcopy(prepared["actions"]), "primary_budget": 2,
            "singleton_and_ALT_actions_are_diagnostic_only": True}


def validate_scores(result, method):
    exact_keys(result, ("scores",)); exact_keys(result["scores"], (*ACTIONS, "T1", "I1", "ALT"))
    low = -1 if method == "utility" else 0
    if method not in ("utility", "relevance"):
        raise ValueError("unknown predictor")
    if any(type(v) not in (int, float) or not math.isfinite(v) or not low <= v <= 1 for v in result["scores"].values()):
        raise ValueError("invalid prediction score")
    return deepcopy(result["scores"])


def validate_review(review, answers, references, packet_hash):
    if review.get("schema") != "crossmodal-v7-quality":
        raise ValueError("wrong review schema")
    adapted = deepcopy(review); adapted["schema"] = "atomic-v3-candidate"
    key, _, profiles = validate_atomic(adapted, answers, references, packet_hash)
    if key == ("model", "deepseek-flash"):
        raise ValueError("answerer cannot be independent judge")
    # Reuse the sealed schema validator only, not its capped quality formula.
    scores = {}; bases = {}
    for item in review["items"]:
        base = None if item["reference_status"] == "reference_uncertain" else sum(u["credit"] for u in item["units"]) / len(item["units"])
        bases[item["item_id"]] = base
        scores[item["item_id"]] = None if base is None else base * (.5 if item["extraneous_material_error"] else 1)
        nonempty(item["reason"])
    return key, scores, bases, profiles
