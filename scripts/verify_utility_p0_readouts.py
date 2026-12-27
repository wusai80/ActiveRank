#!/usr/bin/env python3
"""Offline verification of P0 readouts, visibility, accounting and sealed sources."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from activeprobe.config import role_config
from activeprobe.data import sha256
from activeprobe.utility_measurement import check_state, write_new
from scripts.utility_p0_run_readouts import verify_lock


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "outputs/utility-p0-readouts-run-v1")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run = args.run
    verify_lock(run, "run-lock.json")
    bundle = ROOT / "outputs/utility-p0-calibration-v1"
    prepared = ROOT / "outputs/utility-p0-readouts-prepared-v1"
    verify_lock(bundle, "preparation-lock.json")
    verify_lock(prepared, "readout-lock.json")
    manifest = json.loads((run / "manifest.json").read_text())
    config = manifest["config"]
    for relative, expected in manifest["source_hashes"].items():
        assert sha256(ROOT / relative) == sha256(run / "snapshot" / relative) == expected
    old = json.loads((ROOT / "outputs/validation-locked-v1/seal.json").read_text())
    assert all(sha256(ROOT / p) == h for p, h in old["files"].items())
    examples = {r["q_id"]: r for r in json.loads((bundle / "online-examples.json").read_text())}
    initial = {r["q_id"]: r["initial_id"] for r in json.loads((bundle / "evidence-inventory.json").read_text())}
    readouts = json.loads((run / "readouts.json").read_text())
    lookup = {(r["q_id"], r["quote_id"]): r for r in readouts}
    assert len(lookup) == len(readouts) == 240
    for qid, example in examples.items():
        for c in example["candidates"]:
            row = lookup[(qid, c["quote_id"])]
            if c["modality"] == "text" and c["text"].strip():
                assert row["observation"]["content"] == c["text"]
            elif c["modality"] == "text":
                assert row["status"] == "ready_empty_text" and row["source_text_chars"] == 0
    forbidden = {"gold_quotes", "answer_short", "answer_interleaved", "img_description", "authorization", "api_key"}
    def no_labels(value):
        if isinstance(value, dict):
            assert not {str(k).lower() for k in value} & forbidden
            for child in value.values(): no_labels(child)
        elif isinstance(value, list):
            for child in value: no_labels(child)
    requests = [json.loads(s) for s in (run / "requests.jsonl").read_text().splitlines()]
    for request in requests:
        no_labels(request)
        qid, payload = request["q_id"], request["payload"]
        assert payload["question"] == examples[qid]["question"]
        if request["stage"] == "inspect":
            assert set(payload) == {"question", "evidence"}
            assert payload["evidence"] == [{"quote_id": request["quote_id"], "image_number": 1}]
            candidate = next(c for c in examples[qid]["candidates"] if c["quote_id"] == request["quote_id"])
            data = (ROOT / "data/mmdocrag" / candidate["img_path"]).read_bytes()
            uri = "data:image/jpeg;base64," + base64.b64encode(data).decode()
            assert request["media"][1]["data_url_sha256"] == hashlib.sha256(uri.encode()).hexdigest()
        else:
            assert request["stage"] == "answer" and set(payload) == {"question", "observations"}
            assert payload["observations"] == [lookup[(qid, initial[qid])]["observation"]]
    events = [e for s in (run / "events.jsonl").read_text().splitlines() for e in json.loads(s)["trace"] if e.get("llm_calls")]
    request_ids = [r["request_id"] for r in requests]
    event_ids = [e["request_id"] for e in events]
    assert len(set(request_ids)) == len(request_ids) == len(events) == 108
    assert set(request_ids) == set(event_ids) and len(set(event_ids)) == len(events)
    total = 0.0
    for event in events:
        entry = role_config(config, event["role"])
        expected = ((event["input_tokens"] - event["cached_input_tokens"]) * entry["input_usd_per_million"]
                    + event["cached_input_tokens"] * entry["cached_input_usd_per_million"]
                    + event["output_tokens"] * entry["output_usd_per_million"]) / 1e6
        assert abs(event["cost_usd_upper"] - expected) < 1e-12
        total += expected
    summary = json.loads((run / "summary.json").read_text())
    assert abs(summary["cost_usd_upper"] - total) < 1e-12
    assert total <= summary["max_run_usd"]
    states = json.loads((run / "states.json").read_text())
    assert len(states) == summary["complete_states"] == 11
    assert len({s["q_id"] for s in states}) == len(states)
    assert 953 not in {s["q_id"] for s in states}
    for state in states:
        check_state(state)
        assert {r["quote_id"] for r in state["observations"] + state["candidates"]} == {c["quote_id"] for c in examples[state["q_id"]]["candidates"]}
    for path in run.rglob("*"):
        if path.is_file():
            assert not re.search(rb"sk-[A-Za-z0-9]{20,}", path.read_bytes()), "credential-like token found; value withheld"
    result = {"requests": len(requests), "physical_request_ids_unique": True,
              "request_visibility_and_image_bytes_verified": True, "text_preserved": True,
              "complete_states": len(states), "cost_usd_upper_recomputed": total,
              "budget_usd": summary["max_run_usd"], "original_sealed_files_unchanged": len(old["files"]),
              "run_hashes_and_source_snapshots_verified": True, "credential_like_tokens_found": False,
              "independent_judge_completed": False, "counterfactual_answers_generated": False}
    write_new(args.out, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
