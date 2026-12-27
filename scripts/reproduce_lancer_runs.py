"""Audit published LANCER runs and evaluate with the pinned CRUX implementation.

No retrieval, model inference, or changes to published rankings. Paths point to
locally downloaded public artifacts; source hashes are recorded in the report.
"""
import argparse
from collections import defaultdict
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import sys


def fingerprint(path):
    data = path.read_bytes()
    return {"path": str(path), "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest()}


def audit_run(path, expected_queries):
    rows = defaultdict(list)
    for line in path.read_text().splitlines():
        qid, _, docid, rank, score, _ = line.split()
        rows[qid].append((docid, int(rank), float(score)))
    assert set(rows) == expected_queries, (path, "query mismatch")
    for qid, docs in rows.items():
        assert len(docs) == 100, (path, qid, "not top 100")
        assert len({d[0] for d in docs}) == 100, (path, qid, "duplicate docs")
        assert [d[1] for d in docs] == list(range(1, 101)), (path, qid, "rank order")
        assert all(math.isfinite(d[2]) for d in docs), (path, qid, "nonfinite")
        assert all(a[2] >= b[2] for a, b in zip(docs, docs[1:])), (path, qid, "score order")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.artifacts / "crux"))
    from crux.tools import load_run_or_qrel, load_diversity_qrel, load_ratings
    from crux.evaluation.rac_eval import rac_eval
    import ir_measures
    from ir_measures import P, nDCG, alpha_nDCG
    import numpy as np

    reference = {}
    upstream = args.artifacts / "LANCER"
    for path in (upstream / "reproduce-logs").glob("*.md"):
        for line in path.read_text().splitlines():
            parts = [s.strip() for s in line.split("|")]
            if len(parts) >= 10:
                reference[parts[1]] = {parts[i]: float(parts[i + 1]) for i in range(2, 10, 2)}

    report = {
        "status": "pending", "model_calls": 0,
        "revisions": {name: (args.artifacts / f"{name}-revision.txt").read_text().strip()
                      for name in ["LANCER", "crux"]},
        "packages": {name: importlib.metadata.version(name)
                     for name in ["ir_measures", "pyndeval", "pytrec-eval-terrier", "numpy"]},
        "method": "Pinned CRUX loaders and its ir_measures calls; full rac_eval additionally runs when original judge files are available; no changes to rankings",
        "artifacts": [], "runs": [],
        "limitations": ["Published-run metric reproduction, not independent model regeneration",
                        "Oracle runs use gold subquestions and are not deployable baselines",
                        "Text nugget coverage is not a multimodal or joint-reasoning test",
                        "qrel_derived_Cov@10 is diagnostic only; it is not official Cov@10"],
    }
    for dataset, topicfile, qrelname, judgename, querykey in [
        ("crux-mds-duc04", "crux-mds-duc04.request.jsonl", "div_qrels-tau3.txt",
         "ratings.Llama-3.1-70B-Instruct.0-1.jsonl", "id"),
        ("neuclir", "neuclir24-test-request.jsonl", "neuclir24-test-request.qrel",
         "ratings.human.jsonl", "request_id"),
    ]:
        topicpath = upstream / "data" / topicfile
        expected = {str(json.loads(line)[querykey]) for line in topicpath.read_text().splitlines()}
        qrelpath = args.labels / qrelname
        judgepath = args.labels / judgename
        pinned_hashes = {
            "div_qrels-tau3.txt": "92c4f866c2a75879339492a9a36c6543bcf6b7e1d7dec9a884a51e0c16120468",
            "neuclir24-test-request.qrel": "6f8a8ddd1bafa8d451ee9b97fd15487906dc17f074bc0621c55fb7f3b4db27d8",
            "ratings.Llama-3.1-70B-Instruct.0-1.jsonl": "d43a46aabcadc5717cf6745c4f4f92293851ec5a3d938f5e618ec5d398ee62e4",
            "ratings.human.jsonl": "8ef1a2754f9b90cf24ecf36c91021ceaac45eb5d120cd2f2e4ea757c3533c447",
        }
        for labelpath in [qrelpath, judgepath]:
            if labelpath.exists():
                assert fingerprint(labelpath)["sha256"] == pinned_hashes[labelpath.name], (labelpath, "label hash mismatch")
        qrel = load_run_or_qrel(str(qrelpath), threshold=1)
        diversity = load_diversity_qrel(str(qrelpath))
        assert set(qrel) == expected, (dataset, "qrel/query mismatch")
        report[dataset] = {"query_count": len(expected), "qrel_rows": len(diversity),
                           "judge_available": judgepath.exists()}
        report["artifacts"].extend([fingerprint(topicpath), fingerprint(qrelpath)])
        judge = load_ratings(str(judgepath)) if judgepath.exists() else None
        if judge is not None:
            assert expected <= set(judge), (dataset, "missing judge queries")
            report[dataset]["judge_topics_outside_run"] = sorted(set(judge) - expected)
            judge = {q: judge[q] for q in expected}
            report["artifacts"].append(fingerprint(judgepath))
        positives = defaultdict(lambda: defaultdict(set))
        aspects = defaultdict(set)
        for row in diversity.itertuples(index=False):
            aspects[row.query_id].add(row.iteration)
            if row.relevance > 0:
                positives[row.query_id][row.doc_id].add(row.iteration)
        if dataset == "crux-mds-duc04":
            aspects = {q: set().union(*positives[q].values()) for q in expected}

        for path in sorted(upstream.glob(f"*/{dataset}-runs/*.run")):
            rows = audit_run(path, expected)
            if path.parent.parent.name == "results":
                base = upstream / "data" / f"{dataset}-runs" / (path.name.split(":")[0] + ".run")
                base_rows = audit_run(base, expected)
                assert all({r[0] for r in rows[q]} == {r[0] for r in base_rows[q]} for q in expected), (
                    path, "candidate pool changed")
            run = load_run_or_qrel(str(path), topk=10)
            per_query = {q: {} for q in sorted(expected)}
            for metric in ir_measures.iter_calc([alpha_nDCG@10], diversity, run):
                # P/nDCG below use the official collapsed qrel, not diversity rows.
                if metric.measure.NAME == "alpha_nDCG":
                    per_query[metric.query_id]["alpha_nDCG@10"] = float(metric.value)
            for metric in ir_measures.iter_calc([P@10, nDCG@10], qrel, run):
                per_query[metric.query_id][metric.measure.NAME + "@10"] = float(metric.value)
            for q in expected:
                covered = set().union(*(positives[q].get(d, set()) for d in run[q]))
                per_query[q]["qrel_derived_Cov@10"] = len(covered) / len(aspects[q])
            metrics = {key: float(np.mean([v[key] for v in per_query.values()]))
                       for key in next(iter(per_query.values()))}
            if judge is not None:
                exact = rac_eval(run, qrel, diversity, judge, filter_by_oracle=dataset == "crux-mds-duc04")
                exact = {k: float(np.mean(v)) for k, v in exact.items()}
                for key in ["P@10", "nDCG@10", "alpha_nDCG@10"]:
                    assert abs(metrics[key] - exact[key]) < 1e-12
                metrics.update(exact)
                # Coverage by query is independently derived from the same official judge.
                for q in expected:
                    vectors = np.asarray(list(judge[q].values()))
                    denominator = np.max(vectors, axis=0) >= 3 if dataset == "crux-mds-duc04" else np.ones(vectors.shape[1], dtype=bool)
                    chosen = np.asarray([judge[q].get(d) if judge[q].get(d) is not None else [0]*vectors.shape[1] for d in run[q]])
                    per_query[q]["Cov@10"] = float(np.mean((chosen.max(axis=0) >= 3)[denominator]))
                assert abs(np.mean([v["Cov@10"] for v in per_query.values()]) - metrics["Cov@10"]) < 1e-12
            expected_metrics = reference.get(path.name)
            report["runs"].append({
                "run": str(path.relative_to(upstream)), "dataset": dataset,
                "is_oracle": ":oracle:" in path.name,
                "query_count": len(run), "candidate_audit": "passed",
                "metrics": metrics, "per_query": per_query,
                "author_log": expected_metrics,
                "matches_author_log_4dp": {k: f"{metrics[k]:.4f}" == f"{v:.4f}"
                                           for k, v in (expected_metrics or {}).items() if k in metrics},
                "unavailable_author_log_metrics": [k for k in (expected_metrics or {}) if k not in metrics],
            })
            report["artifacts"].append(fingerprint(path))
            print(path.name, json.dumps(metrics), flush=True)
    full = all("Cov@10" in r["metrics"] for r in report["runs"])
    report["status"] = "published_run_metrics_recomputed" if full else "three_metrics_recomputed_coverage_pending"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
