"""Offline evidence metrics, descriptive answer EM, and paired bootstrap."""
import random
import re
import statistics


def quote_scores(predicted, gold):
    p, g = set(predicted), set(gold)
    tp = len(p & g)
    precision = tp / len(p) if p else 0.0
    recall = tp / len(g) if g else 0.0
    return {"precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0}


def score(row, target):
    def normalized(text):
        text = re.sub(r"\[\d+\]|\(image\d+\)", "", text)
        return " ".join(re.findall(r"\w+", text.lower()))
    return {"opened_evidence": quote_scores(row["opened_ids"], target.gold_quotes),
            "selected_evidence": quote_scores(row["selected_ids"], target.gold_quotes),
            "citation": quote_scores(row["citations"], target.gold_quotes),
            "answer_exact_match_proxy": float(bool(row["answer"]) and normalized(row["answer"]) == normalized(target.answer_short))}


def percentile(values, p):
    values = sorted(values)
    if not values:
        raise ValueError("empty distribution")
    position = (len(values) - 1) * p
    lo = int(position)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (position - lo)


def summarize(rows):
    groups = {}
    for row in rows:
        if row.get("not_a_selector_benchmark") or row.get("kind") == "gold_evidence_reader_diagnostic":
            raise ValueError("oracle diagnostics cannot enter selector summaries")
        key = (row["method"], row["open_budget"], row.get("index_mode", "lexical"))
        groups.setdefault(key, []).append(row)
    result = []
    for (method, k, mode), group in sorted(groups.items()):
        successes = [r for r in group if r["status"] == "ok"]
        result.append({"method": method, "open_budget": k, "index_mode": mode, "n": len(group), "n_ok": len(successes),
                       "success_rate": len(successes) / len(group),
                       "mean_opened_f1_all_attempts": statistics.mean(r["metrics"]["opened_evidence"]["f1"] for r in group),
                       "mean_citation_f1_all_attempts": statistics.mean(r["metrics"]["citation"]["f1"] for r in group),
                       "mean_cost_usd_upper": statistics.mean(r["cost_usd_upper"] for r in group),
                       "p50_latency_ms": percentile([r["latency_ms"] for r in group], .5),
                       "p95_latency_ms": percentile([r["latency_ms"] for r in group], .95),
                       "mean_opened": statistics.mean(len(r["opened_ids"]) for r in group),
                       "llm_calls": sum(e.get("llm_calls", 0) for r in group for e in r["trace"])})
    return result


def paired_bootstrap(left, right, metric="opened_evidence", samples=2000, seed=42):
    def keyed(rows):
        result = {}
        for row in rows:
            if row.get("not_a_selector_benchmark"):
                raise ValueError("oracle diagnostics cannot enter selector comparisons")
            if row["q_id"] in result:
                raise ValueError("duplicate q_id in paired arm")
            if row["status"] != "ok":
                raise ValueError("paired quality comparison requires successful runs; report failure rates separately")
            result[row["q_id"]] = row
        return result
    a, b = keyed(left), keyed(right)
    if a.keys() != b.keys() or len(a) < 2 or samples < 1:
        raise ValueError("paired bootstrap needs identical question sets, at least two pairs, and positive samples")
    deltas = []
    for qid in a:
        x, y = a[qid], b[qid]
        for field in ("open_budget", "seed", "clue_chars", "index_mode", "backend", "dataset_sha256", "config_sha256", "source_sha256"):
            if x.get(field) != y.get(field):
                raise ValueError(f"unmatched experiment field: {field}")
        if len(x["opened_ids"]) != len(y["opened_ids"]):
            raise ValueError("paired feedback ablation requires equal actual OPEN counts")
        deltas.append(x["metrics"][metric]["f1"] - y["metrics"][metric]["f1"])
    rng = random.Random(seed)
    means = [statistics.mean(rng.choices(deltas, k=len(deltas))) for _ in range(samples)]
    return {"n": len(deltas), "mean_delta": statistics.mean(deltas),
            "ci95": [percentile(means, .025), percentile(means, .975)], "samples": samples, "seed": seed}
