"""Offline annotation and intervention audit. No model calls or gate training."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


RETRIEVERS = ["bm25", "lsr", "qwen3-embed-8b"]
METRICS = ["alpha_nDCG@10", "nDCG@10", "P@10"]


def load_rows(path):
    result = defaultdict(list)
    for line in path.read_text().splitlines():
        q, _, d, rank, score, _ = line.split()
        result[q].append((d, int(rank), float(score)))
    for q, rows in result.items():
        assert [r[1] for r in rows] == list(range(1, 101))
        assert len({r[0] for r in rows}) == 100
    return dict(result)


def metric_run(rows):
    # Preserve original scores, including pointwise ties handled by the provider.
    return {q: {r[0]: r[2] for r in rs[:10]} for q, rs in rows.items()}


def wl(values):
    return {"wins": sum(v > 1e-12 for v in values),
            "ties": sum(abs(v) <= 1e-12 for v in values),
            "losses": sum(v < -1e-12 for v in values)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifacts", type=Path, required=True)
    p.add_argument("--reproduction", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    sys.path.insert(0, str(args.artifacts / "crux"))
    from crux.tools import load_diversity_qrel, load_run_or_qrel
    import ir_measures
    from ir_measures import alpha_nDCG, nDCG, P

    source = json.loads(args.reproduction.read_text())
    # Verify all inputs used here still match the already audited reproduction.
    for artifact in source["artifacts"]:
        path = Path(artifact["path"])
        assert hashlib.sha256(path.read_bytes()).hexdigest() == artifact["sha256"], path
    reproduction = {r["run"]: r for r in source["runs"]}
    root = args.artifacts / "LANCER"
    qrelpath = args.artifacts / "labels/div_qrels-tau3.txt"
    diversity = load_diversity_qrel(str(qrelpath))
    collapsed = load_run_or_qrel(str(qrelpath))
    positive = defaultdict(lambda: defaultdict(set))
    judged = defaultdict(set)
    for row in diversity.itertuples(index=False):
        judged[row.query_id].add(row.doc_id)
        if row.relevance > 0:
            positive[row.query_id][row.doc_id].add(int(row.iteration))
    topics = {x["id"]: x["request"] for x in map(json.loads, (root / "data/crux-mds-duc04.request.jsonl").read_text().splitlines())}
    qids = sorted(topics)
    assert len(qids) == 50

    def evaluate(run):
        values = {q: {} for q in qids}
        for metrics, qrels in [([alpha_nDCG@10], diversity), ([nDCG@10, P@10], collapsed)]:
            for m in ir_measures.iter_calc(metrics, qrels, run):
                values[m.query_id][m.measure.NAME + "@10"] = float(m.value)
        return values

    def facets(q, docs):
        return set().union(*(positive[q].get(d, set()) for d in docs))

    def doc_info(q, d):
        return {"docid": d, "annotated_positive_aspects": sorted(positive[q].get(d, set())),
                "present_in_qrels": d in judged[q]}

    allrows, paths = {}, {}
    for retriever in RETRIEVERS:
        stem = f"{retriever}-crux-mds-duc04"
        paths[retriever] = {
            "first_stage": f"data/crux-mds-duc04-runs/{stem}.run",
            "pointwise": f"results/crux-mds-duc04-runs/{stem}:autorerank:point:meta-llama.Llama-3.3-70B-Instruct.run",
            "lancer": f"results/crux-mds-duc04-runs/{stem}:lancer:agg_sum:nq_2.run",
        }
        allrows[retriever] = {k: load_rows(root / v) for k, v in paths[retriever].items()}
        for name, rows in allrows[retriever].items():
            assert set(rows) == set(qids)
            if name == "first_stage":
                assert all(abs(score - 1/rank) < 1e-12 for rs in rows.values() for _, rank, score in rs)
    # Freeze label-free selections before computing any outcome comparisons.
    gate = {}
    for retriever in RETRIEVERS:
        feature = {}
        for q in qids:
            own = {r[0] for r in allrows[retriever]["first_stage"][q][:10]}
            other_sets = [{r[0] for r in allrows[other]["first_stage"][q][:10]} for other in RETRIEVERS if other != retriever]
            feature[q] = float(np.mean([1 - len(own & other)/len(own | other) for other in other_sets]))
        selected = sorted(qids, key=lambda q: (-feature[q], hashlib.sha256(q.encode()).hexdigest()))[:10]
        gate[retriever] = {"features": feature, "selected_qids": selected}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "gate-selections.json").write_text(json.dumps(gate, indent=2) + "\n")

    details, summaries, gating, controls = [], {}, {}, {}
    for retriever in RETRIEVERS:
        runs = {k: metric_run(v) for k, v in allrows[retriever].items()}
        values = {k: evaluate(v) for k, v in runs.items()}
        for name in values:
            for q in qids:
                for m in METRICS:
                    assert abs(values[name][q][m] - reproduction[paths[retriever][name]]["per_query"][q][m]) < 1e-12
        # Standard RRF control: same existing retrieval inputs, unchanged candidate pool.
        rrf = {}
        for q in qids:
            rank_maps = [{d: rank for d, rank, _ in allrows[other]["first_stage"][q]} for other in RETRIEVERS]
            candidates = [d for d, _, _ in allrows[retriever]["first_stage"][q]]
            fused = {d: sum(1/(60+rankmap[d]) for rankmap in rank_maps if d in rankmap) for d in candidates}
            ordered = sorted(candidates, key=lambda d: -fused[d])  # stable first-stage rank ties
            assert set(ordered) == set(candidates)
            rrf[q] = {d: 1/(i+1) for i, d in enumerate(ordered[:10])}
        rrf_values = evaluate(rrf)
        controls[retriever] = {}
        controls[retriever]["rrf_default"] = {}
        for target in ["pointwise", "lancer"]:
            controls[retriever]["rrf_default"][target] = {}
            for m in METRICS:
                base = np.array([rrf_values[q][m] for q in qids])
                delta = np.array([values[target][q][m]-rrf_values[q][m] for q in qids])
                picked = np.array([q in gate[retriever]["selected_qids"] for q in qids])
                controls[retriever]["rrf_default"][target][m] = {
                    "rrf_all": float(base.mean()),
                    "same_disagreement_gate20": float(base.mean()+delta[picked].sum()/50),
                    "random20_expected": float(base.mean()+0.2*delta.mean()),
                    "selected_outcomes": wl(delta[picked].tolist()),
                }
        for method, result in [("pointwise", values["pointwise"]), ("rrf_k60", rrf_values)]:
            controls[retriever][method] = {}
            for m in METRICS:
                base = np.array([values["first_stage"][q][m] for q in qids])
                delta = np.array([result[q][m]-values["first_stage"][q][m] for q in qids])
                picked = np.array([q in gate[retriever]["selected_qids"] for q in qids])
                controls[retriever][method][m] = {
                    "all_queries": float((base+delta).mean()),
                    "same_disagreement_gate20": float(base.mean()+delta[picked].sum()/50),
                    "random20_expected": float(base.mean()+0.2*delta.mean()),
                    "selected_outcomes": wl(delta[picked].tolist()),
                }
        hybrid = {}
        for q in qids:
            chosen = set(runs["lancer"][q])
            ordered = [(d, score) for d, _, score in allrows[retriever]["pointwise"][q] if d in chosen]
            assert len(ordered) == 10
            hybrid[q] = dict(ordered)
        mid = evaluate(hybrid)
        subset = []
        for q in qids:
            lp, pp = list(runs["lancer"][q]), list(runs["pointwise"][q])
            new, lost = set(lp)-set(pp), set(pp)-set(lp)
            lf, pf = facets(q, lp), facets(q, pp)
            net = len(lf)-len(pf)
            metric_delta = {m: values["lancer"][q][m]-values["pointwise"][q][m] for m in METRICS}
            set_delta = mid[q]["alpha_nDCG@10"]-values["pointwise"][q]["alpha_nDCG@10"]
            order_delta = values["lancer"][q]["alpha_nDCG@10"]-mid[q]["alpha_nDCG@10"]
            assert abs(set_delta + order_delta - metric_delta["alpha_nDCG@10"]) < 1e-12
            row = {
                "retriever": retriever, "query_id": q, "request": topics[q],
                "delta_lancer_minus_pointwise": metric_delta,
                "alpha_set_contribution_given_pointwise_order": set_delta,
                "alpha_order_contribution_given_lancer_set": order_delta,
                "first_stage_disagreement": gate[retriever]["features"][q],
                "gate_selected": q in gate[retriever]["selected_qids"],
                "pointwise_positive_aspects": sorted(pf), "lancer_positive_aspects": sorted(lf),
                "added_aspects": sorted(lf-pf), "lost_aspects": sorted(pf-lf), "net_aspect_count_change": net,
                "top10_document_overlap": len(set(lp)&set(pp)),
                "entering_documents": [doc_info(q, d) for d in lp if d in new],
                "leaving_documents": [doc_info(q, d) for d in pp if d in lost],
                "pointwise_top10": pp, "lancer_top10": lp,
            }
            details.append(row); subset.append(row)
        wins = [r for r in subset if r["delta_lancer_minus_pointwise"]["alpha_nDCG@10"] > 1e-12]
        losses = [r for r in subset if r["delta_lancer_minus_pointwise"]["alpha_nDCG@10"] < -1e-12]
        summaries[retriever] = {
            "alpha_outcomes": wl([r["delta_lancer_minus_pointwise"]["alpha_nDCG@10"] for r in subset]),
            "alpha_wins_with_net_aspect_gain": sum(r["net_aspect_count_change"] > 0 for r in wins),
            "alpha_wins_without_net_aspect_gain": sum(r["net_aspect_count_change"] <= 0 for r in wins),
            "alpha_losses_with_net_aspect_loss": sum(r["net_aspect_count_change"] < 0 for r in losses),
            "alpha_losses_despite_net_aspect_gain": sum(r["net_aspect_count_change"] > 0 for r in losses),
            "aspect_count_outcomes": wl([r["net_aspect_count_change"] for r in subset]),
            "mean_added_aspects": float(np.mean([len(r["added_aspects"]) for r in subset])),
            "mean_lost_aspects": float(np.mean([len(r["lost_aspects"]) for r in subset])),
            "mean_alpha_set_contribution": float(np.mean([r["alpha_set_contribution_given_pointwise_order"] for r in subset])),
            "mean_alpha_order_contribution": float(np.mean([r["alpha_order_contribution_given_lancer_set"] for r in subset])),
        }
        gating[retriever] = {}
        for fallback in ["first_stage", "pointwise"]:
            selected = set(gate[retriever]["selected_qids"])
            res = {"selected_queries": 10, "total_queries": 50, "fallback": fallback, "metrics": {}}
            for m in METRICS:
                base = np.array([values[fallback][q][m] for q in qids])
                delta = np.array([values["lancer"][q][m] - values[fallback][q][m] for q in qids])
                picked = np.array([q in selected for q in qids])
                rng = np.random.default_rng(20261114)
                random_gains = np.array([delta[rng.choice(50, 10, replace=False)].sum()/50 for _ in range(5000)])
                gate_gain = float(delta[picked].sum()/50)
                res["metrics"][m] = {
                    "no_intervention": float(base.mean()), "all_lancer": float((base+delta).mean()),
                    "gated": float(base.mean()+gate_gain),
                    "gated_delta": gate_gain,
                    "random20_expected": float(base.mean()+0.2*delta.mean()),
                    "gated_minus_random_expectation": float(gate_gain-0.2*delta.mean()),
                    "random20_gain_95pct_reference_interval": np.quantile(random_gains,[0.025,0.975]).tolist(),
                    "oracle_best_exactly10": float(base.mean()+np.sort(delta)[-10:].sum()/50),
                    "selected_outcomes": wl(delta[picked].tolist()),
                }
            gating[retriever][fallback] = res
    examples_pool = [r for r in details if r["retriever"] == "qwen3-embed-8b"]
    delta = lambda r: r["delta_lancer_minus_pointwise"]["alpha_nDCG@10"]
    examples = {
        "largest_gain": max(examples_pool, key=delta), "largest_loss": min(examples_pool, key=delta),
        "largest_gain_without_net_aspect_gain": max([r for r in examples_pool if delta(r)>1e-12 and r["net_aspect_count_change"]<=0], key=delta, default=None),
    }
    report = {"unique_queries": 50, "correlated_conditions": 150, "new_model_calls": 0,
              "summary": summaries, "gating": gating, "exploratory_controls": controls,
              "score_feature_audit": {"rows":15000,"all_scores_are_reciprocal_rank":True,"score_gap_gates":"unavailable"},
              "limitations": json.loads((args.output/"protocol.json").read_text())["limits"],
              "protocol_sha256": hashlib.sha256((args.output/"protocol.json").read_bytes()).hexdigest(),
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "source_report_sha256": hashlib.sha256(args.reproduction.read_bytes()).hexdigest()}
    for name, value in [("report",report),("per-condition",details),("examples",examples)]:
        (args.output/f"{name}.json").write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({"summary": summaries,"gating": gating}, indent=2))


if __name__ == "__main__":
    main()
