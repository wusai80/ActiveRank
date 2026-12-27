"""Replay frozen native scores on two exposed queries; never generate answers."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs/lancer-self-pilot-20261115"
OUT = ROOT / "outputs/lancer-mechanism-audit-20261115"
EVAL = ROOT / "outputs/lancer-confirmation-evaluation-20261115"


def read(path):
    return json.loads(path.read_text())


def verify(directory):
    for name, digest in read(directory / "manifest.json").items():
        assert hashlib.sha256((directory / name).read_bytes()).hexdigest() == digest, name


def marginal_selection(scores, rank):
    remaining = set(scores)
    best = [0, 0]
    trace = []
    for step in range(10):
        def gain(d):
            return sum(max(0, scores[d][f"subquestion_{j+1}"] - best[j]) for j in range(2))
        chosen = min(remaining, key=lambda d: (-gain(d), -scores[d]["pointwise"], rank[d]))
        increment = gain(chosen)
        best = [max(best[j], scores[chosen][f"subquestion_{j+1}"]) for j in range(2)]
        trace.append({"step": step + 1, "id": chosen, "marginal_gain": increment,
                      "objective": sum(best), "aspect_maxima": best[:]})
        remaining.remove(chosen)
    return [s["id"] for s in trace], trace


def coverage(selected, mapping, judges):
    width = len(next(iter(judges.values())))
    answerable = [j for j in range(width) if max(v[j] for v in judges.values()) >= 3]
    vectors = [judges.get(mapping[d], [0] * width) for d in selected]
    covered = [j for j in answerable if max(v[j] for v in vectors) >= 3]
    return {"Cov@10": len(covered) / len(answerable), "covered_aspects_0based": covered,
            "judged_documents": sum(mapping[d] in judges for d in selected)}


def main():
    verify(SOURCE)
    protocol = read(OUT / "protocol.json")
    originals = read(SOURCE / "selections.json")
    result = {"status": "posthoc_cached_score_diagnostic", "new_model_calls": 0,
              "new_answers": 0, "independent_test": False, "queries": {}}
    for q in protocol["queries"]:
        inputs = read(SOURCE / q / "inputs.json")
        scores = read(SOURCE / q / "ratings.json")
        rank = {d["id"]: d["source_ranks"]["qwen3"] for d in inputs["candidates"]}
        assert set(rank) == set(scores) and len(scores) == 100
        ordered = sorted(rank, key=rank.get)
        eligible = [d for d in ordered if scores[d]["pointwise"] >= 4]
        filtered = (eligible + [d for d in ordered if d not in eligible])[:10]
        marginal, trace = marginal_selection(scores, rank)
        new = {"qwen_with_cached_relevance_filter": filtered, "cached_marginal_coverage": marginal}
        assert all(len(v) == len(set(v)) == 10 for v in new.values())
        assert all(t["marginal_gain"] >= 0 for t in trace)
        assert sum(t["marginal_gain"] for t in trace) == trace[-1]["objective"]
        ceiling = sum(max(v[f"subquestion_{j}"] for v in scores.values()) for j in [1, 2])
        result["queries"][q] = {
            "new_selections": new, "eligible_score_ge4_count": len(eligible),
            "fallback_documents_needed": max(0, 10-len(eligible)),
            "marginal_trace": trace, "pool_objective_ceiling": ceiling,
            "saturation_step": next((t["step"] for t in trace if t["objective"] == ceiling), None),
            "zero_gain_slots": sum(t["marginal_gain"] == 0 for t in trace),
            "pointwise_set_overlap": {a: len(set(ids) & set(originals[q]["assistant_pointwise"])) for a, ids in new.items()},
        }
    # Persist new choices before computing their official coverage. Labels were
    # already exposed historically; this ordering does not make the test blind.
    selection_path = OUT / "diagnostic-selections.json"
    selection_path.write_text(json.dumps({q: v["new_selections"] for q, v in result["queries"].items()}, indent=2)+"\n")
    verify(EVAL)
    judges = {q: {} for q in result["queries"]}
    with (EVAL / "ratings.Llama-3.1-70B-Instruct.0-1.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["id"] in judges:
                judges[row["id"]][row["docid"]] = row["rating"]
    previous = read(SOURCE / "retrieval-results.json")
    for q, info in result["queries"].items():
        mapping = read(SOURCE / q / "id-map.json")
        arms = {**originals[q], **info["new_selections"]}
        info["official_coverage_diagnostic"] = {a: coverage(ids, mapping, judges[q]) for a, ids in arms.items()}
        for a in originals[q]:
            assert abs(info["official_coverage_diagnostic"][a]["Cov@10"] - previous["arms"][a]["per_query"][q]["Cov@10"]) < 1e-12
    result["interpretation"] = [
        "Summing per-document subquestion scores is a modular objective: the marginal utility of a document is independent of the existing set.",
        "The max-coverage replay adds set dependence but its two coarse aspect scores may saturate before the ten-document budget is used.",
        "The relevance-filter control uses prior LLM scores. It is not evidence that a cheap model achieves the same result.",
        "Coverage is sparse-label retrieval coverage, not measured answer quality; no answers were regenerated.",
        "This is posthoc diagnosis on two exposed queries; no generalization or cost-effectiveness claim."
    ]
    (OUT / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n")
    verify(SOURCE)
    print(json.dumps({q: {"saturation_step": v["saturation_step"], "zero_gain_slots": v["zero_gain_slots"], "pointwise_set_overlap": v["pointwise_set_overlap"], "coverage": {a:r["Cov@10"] for a,r in v["official_coverage_diagnostic"].items()}} for q,v in result["queries"].items()}, indent=2))


if __name__ == "__main__":
    main()
