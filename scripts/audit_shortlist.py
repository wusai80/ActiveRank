#!/usr/bin/env python3
"""Offline initial FIND coverage only; gold is used after each retrieval."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from activeprobe.data import parse_record, sha256
from activeprobe.index import CheapIndex


def audit(dataset, out):
    if out.exists() and any(out.iterdir()):
        raise ValueError("audit output directory must be empty")
    out.mkdir(parents=True, exist_ok=True)
    groups, invalid = defaultdict(list), []
    with Path(dataset).open() as source, (out / "coverage.jsonl").open("w") as stream:
        for line_no, line in enumerate(source, 1):
            raw = json.loads(line)
            try:
                example, target = parse_record(raw)
            except ValueError as exc:
                invalid.append({"line": line_no, "q_id": raw.get("q_id"), "error": str(exc)})
                continue
            for mode in CheapIndex.MODES:
                handles = CheapIndex(example, seed=42, mode=mode).find([example.question], top_r=6)
                ids = {h["quote_id"] for h in handles}
                # Evaluation boundary: no target is used by CheapIndex/FIND above.
                gold = set(target.gold_quotes)
                image_ids = {c.quote_id for c in example.candidates if c.modality == "image"}
                gold_images = gold & image_ids
                row = {"q_id": example.q_id, "index_mode": mode,
                       "handle_ids": [h["quote_id"] for h in handles], "image_handles": len(ids & image_ids),
                       "gold_recall_at6": len(ids & gold) / len(gold) if gold else None,
                       "gold_image_recall_at6": len(ids & gold_images) / len(gold_images) if gold_images else None}
                groups[mode].append(row)
                stream.write(json.dumps(row) + "\n")
    summary = {"kind": "offline_initial_shortlist_audit", "dataset_sha256": sha256(dataset),
               "query": "question only; not the planner-generated slots", "seed": 42,
               "top_r": 6, "invalid_records": invalid, "groups": {},
               "limitations": "Exploratory dev audit; not answer quality, actual OPEN quality, or an active-feedback result."}
    for mode, rows in groups.items():
        image_rows = [r for r in rows if r["gold_image_recall_at6"] is not None]
        summary["groups"][mode] = {"n": len(rows), "n_with_gold_images": len(image_rows),
                                 "n_without_image_handle": sum(r["image_handles"] == 0 for r in rows),
                                 "mean_gold_recall_at6": statistics.mean(r["gold_recall_at6"] for r in rows if r["gold_recall_at6"] is not None),
                                 "mean_gold_image_recall_at6": statistics.mean(r["gold_image_recall_at6"] for r in image_rows)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.dataset, args.out), indent=2))
