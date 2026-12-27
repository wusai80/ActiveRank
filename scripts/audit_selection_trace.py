#!/usr/bin/env python3
"""Offline evidence funnel audit; never feeds gold information back into a policy."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from activeprobe.data import load_dataset, sha256


def audit(dataset, trace, out):
    if out.exists() and any(out.iterdir()):
        raise ValueError("audit output directory must be empty")
    pairs = {e.q_id: (e, target) for e, target in load_dataset(dataset)}
    digest = sha256(dataset)
    rows = [json.loads(line) for line in trace.read_text().splitlines()]
    result = []
    for row in rows:
        if row.get("not_a_selector_benchmark") or row["method"] not in (
                "active", "one_shot", "blind_fixed", "feedback_fixed", "feedback_stop",
                "one_shot_fixed", "legacy_active", "slot_retrieve_fixed", "gap_retrieve_fixed"):
            raise ValueError("funnel audit expects a supported handle-based selector run")
        if row["dataset_sha256"] != digest:
            raise ValueError("trace and dataset fingerprint mismatch")
        example, target = pairs[row["q_id"]]
        pool = {q.quote_id: q for q in example.candidates}
        rounds = [{h["quote_id"] for h in d["handles"]} for d in row["decisions"]]
        offered = set().union(*rounds)
        if row.get('protocol') == 'frozen_handles_probe_v1' and any(not h <= rounds[0] for h in rounds[1:]):
            raise ValueError('frozen-handle policy expanded its candidate exposure')
        opened, cited, gold = set(row["opened_ids"]), set(row["citations"]), set(target.gold_quotes)
        if not offered <= pool.keys() or not opened <= offered or not cited <= opened:
            raise ValueError("invalid handle/OPEN/citation access chain")
        stages = []
        for qid in target.gold_quotes:
            state = ("never_offered" if qid not in offered else "offered_not_opened" if qid not in opened
                     else "opened_not_cited" if qid not in cited else "cited")
            stages.append({"quote_id": qid, "modality": pool[qid].modality, "state": state})
        result.append({"q_id": row["q_id"], "index_mode": row.get("index_mode", "lexical"),
                       "method": row["method"], "status": row["status"], "question": example.question,
                       "gold": stages, "stage_counts": dict(Counter(s["state"] for s in stages)),
                       "initial_handle_gold_recall": len((rounds[0] if rounds else set()) & gold) / len(gold) if gold else None,
                       "offered_union_gold_recall": len(offered & gold) / len(gold) if gold else None,
                       "opened_gold_recall": len(opened & gold) / len(gold) if gold else None,
                       "opened_ids": row["opened_ids"], "answer": row["answer"]})
    out.mkdir(parents=True, exist_ok=True)
    report = {"kind": "offline_selector_funnel_audit", "dataset_sha256": digest,
              "trace_sha256": sha256(trace), "rows": result,
              "limitations": "Gold-based attribution after inference; cited does not imply correct reading or answering."}
    (out / "funnel.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.dataset, args.trace, args.out)
    print(f"Audited {len(result['rows'])} selector attempts.")
