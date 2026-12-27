#!/usr/bin/env python3
"""Pair offline reader diagnostics; never infer quality from execution success."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from activeprobe.config import role_config
from activeprobe.diagnostic import KIND


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_run(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    rows = [json.loads(line) for line in (directory / "diagnostic.jsonl").read_text().splitlines()]
    reviews = json.loads((directory / "review.json").read_text())
    if manifest.get("kind") != KIND:
        raise ValueError("only offline reader diagnostic runs may be compared")
    expected = {item["q_id"]: item for item in manifest["sample"]["items"]}
    if len(expected) != len(manifest["sample"]["items"]):
        raise ValueError("duplicate IDs in sample definition")
    if not rows or len(rows) != len({r["q_id"] for r in rows}):
        raise ValueError("empty run or duplicate diagnostic question IDs")
    if {r["q_id"] for r in rows} != set(expected):
        raise ValueError("incomplete diagnostic run; preserve and resolve missing attempts before comparison")
    keyed_reviews = {r["q_id"]: r for r in reviews}
    if len(keyed_reviews) != len(reviews) or set(keyed_reviews) != set(expected):
        raise ValueError("review rows do not match the registered sample")
    config_hash = hashlib.sha256(json.dumps(manifest["config"], sort_keys=True).encode()).hexdigest()
    if config_hash != manifest["config_sha256"]:
        raise ValueError("model configuration fingerprint mismatch")
    for row in rows:
        if row.get("kind") != KIND or row.get("not_a_selector_benchmark") is not True:
            raise ValueError("selector or untagged row in diagnostic file")
        for field, value in [("config_sha256", manifest["config_sha256"]),
                             ("sample_sha256", manifest["sample"]["sample_sha256"]),
                             ("source_sha256", manifest["source_sha256"])]:
            if row.get(field) != value:
                raise ValueError(f"row {row['q_id']} has incompatible {field}")
        if row["group"] != expected[row["q_id"]]["group"]:
            raise ValueError("modality group changed")
        if any(event["stage"] in ("plan", "select", "update", "find") for event in row["trace"]):
            raise ValueError("online selection occurred inside an oracle diagnostic")
        review = keyed_reviews[row["q_id"]]
        if row["answer"] != review["model_answer"]:
            raise ValueError("review answer does not match raw diagnostic")
        if row["status"] == "ok" and (set(row["opened_ids"]) != set(review["gold_quotes"])
                                      or len(row["opened_ids"]) != expected[row["q_id"]]["gold_count"]):
            raise ValueError("successful diagnostic did not inspect exactly the gold evidence")
    return manifest, {r["q_id"]: r for r in rows}, keyed_reviews


def identity(config):
    return {role: {k: role_config(config, role)[k] for k in ("model", "base_url")}
            for role in ("reader", "answer")}


def operating_conditions(config):
    fields = ("max_input_tokens", "max_output_tokens", "image_token_bound", "image_detail",
              "temperature", "output_token_parameter", "request_options")
    return {role: {k: role_config(config, role).get(k) for k in fields} for role in ("reader", "answer")}


def generate(baseline, out, candidate=None):
    if out.exists() and any(out.iterdir()):
        raise ValueError("comparison output directory must be empty")
    left_manifest, left_rows, left_review = load_run(baseline)
    if left_manifest["config"] is None:
        raise ValueError("mock runs are not model capability comparisons")
    right_manifest, right_rows, right_review = None, {}, {}
    if candidate:
        if baseline.resolve() == candidate.resolve():
            raise ValueError("baseline and candidate must be different runs")
        right_manifest, right_rows, right_review = load_run(candidate)
        if right_manifest["config"] is None:
            raise ValueError("mock runs are not model capability comparisons")
        for key in ("source_sha256", "sample_manifest_sha256", "disabled_stages"):
            if left_manifest[key] != right_manifest[key]:
                raise ValueError(f"paired runs differ in {key}; do not silently compare different protocols")
        if left_manifest["sample"] != right_manifest["sample"]:
            raise ValueError("paired runs used different samples")
        for qid in left_rows:
            for field in ("question", "reference_answer", "gold_quotes"):
                if left_review[qid][field] != right_review[qid][field]:
                    raise ValueError(f"review evidence or question changed for q_id={qid}")
    left_id = identity(left_manifest["config"])
    right_id = identity(right_manifest["config"]) if right_manifest else None
    status = "awaiting_candidate" if candidate is None else "paired_for_review"
    result = {"kind": "reader_diagnostic_comparison", "status": status,
              "comparison_type": "pending" if not candidate else "cross_model" if left_id != right_id else "repeatability",
              "quality_status": "not_scored; requires per-question evidence review",
              "baseline": {"directory": str(baseline), "identity": left_id,
                           "manifest_sha256": fingerprint(baseline / "manifest.json"),
                           "diagnostic_sha256": fingerprint(baseline / "diagnostic.jsonl")},
              "candidate": None if not candidate else {"directory": str(candidate), "identity": right_id,
                           "manifest_sha256": fingerprint(candidate / "manifest.json"),
                           "diagnostic_sha256": fingerprint(candidate / "diagnostic.jsonl")},
              "condition_differences": [], "pairs": []}
    if right_manifest:
        a, b = operating_conditions(left_manifest["config"]), operating_conditions(right_manifest["config"])
        for role in a:
            for field in a[role]:
                if a[role][field] != b[role][field]:
                    result["condition_differences"].append({"role": role, "field": field,
                                                            "baseline": a[role][field], "candidate": b[role][field]})
    def fields(row):
        return {k: row[k] for k in ("status", "error", "answer", "observations", "opened_ids",
                                    "cost_usd_upper", "latency_ms")}
    for item in left_manifest["sample"]["items"]:
        qid = item["q_id"]
        result["pairs"].append({"q_id": qid, "group": item["group"], "question": left_review[qid]["question"],
                                "reference_answer": left_review[qid]["reference_answer"],
                                "gold_quotes": left_review[qid]["gold_quotes"], "baseline": fields(left_rows[qid]),
                                "candidate": fields(right_rows[qid]) if candidate else None,
                                "review_verdict": "unreviewed", "review_notes": ""})
    def totals(rows):
        return {"n": len(rows), "n_ok": sum(r["status"] == "ok" for r in rows.values()),
                "cost_usd_upper": sum(r["cost_usd_upper"] for r in rows.values()),
                "mean_latency_ms": statistics.mean(r["latency_ms"] for r in rows.values())}
    result["execution_summary"] = {"baseline": totals(left_rows), "candidate": totals(right_rows) if candidate else None,
                                   "note": "all attempts included; execution success is not answer accuracy"}
    lines = ["# Reader diagnostic comparison", "", f"Status: **{status}**.", "",
             "This is an offline capability diagnostic, not a selector result. No quality ranking is assigned.",
             "Reference answers are for offline review only. Keep failures and evidence-limitations visible.", ""]
    if result["condition_differences"]:
        lines.extend(["Provider settings differ; inspect comparison.json before attributing a change to model capability.", ""])
    for pair in result["pairs"]:
        lines.extend([f"## q_id={pair['q_id']} — {pair['group']}", "", pair["question"], "",
                      "Reference: " + pair["reference_answer"], "", "### Baseline", "", pair["baseline"]["answer"], "",
                      "### Candidate", "", pair["candidate"]["answer"] if pair["candidate"] else "Pending — no second-model result exists.",
                      "", "### Review", "", "Unreviewed. Check values/headers, missing observations, reasoning and evidence sufficiency.", ""])
    out.mkdir(parents=True, exist_ok=True)
    (out / "comparison.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    (out / "review.md").write_text("\n".join(lines))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = generate(args.baseline, args.out, args.candidate)
    print(json.dumps({"status": result["status"], "comparison_type": result["comparison_type"],
                      "n_pairs": len(result["pairs"]), "quality_status": result["quality_status"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
