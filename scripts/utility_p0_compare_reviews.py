#!/usr/bin/env python3
"""Compare two completed external P0 reviews; refuse pending/self/duplicate reviews."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from activeprobe.data import sha256
from activeprobe.utility_measurement import write_new
from activeprobe.utility_review import compare_reviews
from scripts.utility_p0_run_readouts import verify_lock


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet", type=Path, default=ROOT / "outputs/utility-p0-quality-review-v1")
    parser.add_argument("--first", type=Path, required=True)
    parser.add_argument("--second", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    verify_lock(args.packet, "packet-lock.json")
    cases = [r["case_id"] for r in json.loads((args.packet / "answer-packet.json").read_text())]
    result = compare_reviews(json.loads(args.first.read_text()), json.loads(args.second.read_text()),
                             cases, sha256(args.packet / "packet-lock.json"))
    result["review_file_sha256"] = {"first": sha256(args.first), "second": sha256(args.second)}
    write_new(args.out, result)
    print(json.dumps(result, indent=2))
