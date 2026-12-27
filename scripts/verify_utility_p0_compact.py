#!/usr/bin/env python3
"""Recompute the completed compact-reader calibration without model calls."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from activeprobe.config import role_config
from activeprobe.data import sha256
from activeprobe.utility_measurement import check_state, write_new
from scripts.utility_p0_compact_reader import CONSTRAINTS
from scripts.utility_p0_run_readouts import verify_lock


def read(path):
    return json.loads(path.read_text())


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def verify():
    parent = ROOT / "outputs/utility-p0-compact-reader-v1"
    final = ROOT / "outputs/utility-p0-compact-reader-completed-v1"
    original = ROOT / "outputs/utility-p0-readouts-run-v1"
    prepared = ROOT / "outputs/utility-p0-readouts-prepared-v1"
    bundle = ROOT / "outputs/utility-p0-calibration-v1"
    for folder in (parent, final, original):
        verify_lock(folder, "run-lock.json")
    verify_lock(prepared, "readout-lock.json")
    verify_lock(bundle, "preparation-lock.json")
    manifest, continuation = read(parent / "manifest.json"), read(final / "manifest.json")
    assert manifest["source_run_lock_sha256"] == sha256(original / "run-lock.json")
    assert manifest["prepared_lock_sha256"] == sha256(prepared / "readout-lock.json")
    assert continuation["parent_run_lock_sha256"] == sha256(parent / "run-lock.json")
    assert continuation["source_sha256"] == sha256(ROOT / "scripts/utility_p0_complete_compact.py")
    assert manifest["constraints"] == continuation["constraints"] == CONSTRAINTS
    for name, digest in manifest["source_hashes"].items():
        assert sha256(ROOT / name) == sha256(parent / "snapshot" / name) == digest
    seal = read(ROOT / "outputs/validation-locked-v1/seal.json")
    assert all(sha256(ROOT / name) == digest for name, digest in seal["files"].items())
    examples = {r["q_id"]: r for r in read(bundle / "online-examples.json")}
    rows = read(final / "readouts.json")
    lookup = {(r["q_id"], r["quote_id"]): r for r in rows}
    assert len(rows) == len(lookup) == 240
    images = {(q, c["quote_id"]): c for q, e in examples.items()
              for c in e["candidates"] if c["modality"] == "image"}
    for qid, example in examples.items():
        for c in example["candidates"]:
            row = lookup[(qid, c["quote_id"])]
            if c["modality"] == "text" and c["text"].strip():
                assert row["observation"]["content"] == c["text"]
            elif c["modality"] == "text":
                assert row["status"] == "ready_empty_text" and row["source_text_chars"] == 0
            else:
                assert row["status"] == "ready_model_image" and row["model_calls"] == 1
                assert 0 < len(row["observation"]["content"]) <= 2000
    request_jobs, request_ids, event_ids, costs = [], [], [], []
    for folder, expected_calls in ((parent, 92), (final, 4)):
        requests = lines(folder / "requests.jsonl")
        attempts = lines(folder / "events.jsonl")
        events = [e for r in attempts for e in r["trace"] if e.get("llm_calls")]
        # The parent records a preflight failure, without a request or a billed event.
        billed_ids = {e["request_id"] for e in events}
        billed = [r for r in requests if r["request_id"] in billed_ids]
        assert len(billed) == len(events) == expected_calls
        assert len(requests) == len(billed)
        assert sum(not r["trace"] for r in attempts) == (1 if folder == parent else 0)
        subtotal = 0.0
        for r in requests:
            qid, quote, payload = r["q_id"], r["quote_id"], r["payload"]
            assert r["stage"] == "inspect"
            assert set(payload) == {"question", "evidence", "reading_constraints"}
            assert payload["question"] == examples[qid]["question"]
            assert payload["evidence"] == [{"quote_id": quote, "image_number": 1}]
            assert payload["reading_constraints"] == CONSTRAINTS
            data = (ROOT / "data/mmdocrag" / images[(qid, quote)]["img_path"]).read_bytes()
            uri = "data:image/jpeg;base64," + base64.b64encode(data).decode()
            assert r["media"][1]["data_url_sha256"] == hashlib.sha256(uri.encode()).hexdigest()
        for r in billed:
            request_jobs.append((r["q_id"], r["quote_id"]))
            request_ids.append(r["request_id"])
        for e in events:
            event_ids.append(e["request_id"])
            cfg = role_config(manifest["config"], e["role"])
            fee = ((e["input_tokens"] - e["cached_input_tokens"]) * cfg["input_usd_per_million"]
                   + e["cached_input_tokens"] * cfg["cached_input_usd_per_million"]
                   + e["output_tokens"] * cfg["output_usd_per_million"]) / 1e6
            assert abs(fee - e["cost_usd_upper"]) < 1e-12
            subtotal += fee
        costs.append(subtotal)
    assert len(set(request_ids)) == len(set(event_ids)) == len(request_ids) == 96
    assert set(request_ids) == set(event_ids)
    assert len(request_jobs) == len(set(request_jobs)) == 96 and set(request_jobs) == set(images)
    prior_rows = {(r["q_id"], r["quote_id"]): r for r in read(parent / "readouts.json")}
    for job in continuation["pending_jobs"]:
        row = prior_rows[(job["q_id"], job["quote_id"])]
        assert row["model_calls"] == 0 and row["observation"] is None
    assert (parent / "reused-initial-answers.jsonl").read_bytes() == (original / "initial-answers.jsonl").read_bytes()
    initial = {r["q_id"]: r for r in lines(original / "initial-answers.jsonl")}
    states = read(final / "states.json")
    assert len(states) == 12 and {s["q_id"] for s in states} == set(examples)
    for state in states:
        check_state(state)
        qid = state["q_id"]
        assert state["initial_answer"] == initial[qid]["answer"]
        assert state["observations"] == [lookup[(qid, initial[qid]["initial_id"])]["observation"]]
        assert {r["quote_id"] for r in state["observations"] + state["candidates"]} == {c["quote_id"] for c in examples[qid]["candidates"]}
        assert all(r == lookup[(qid, r["quote_id"])]["observation"] for r in state["candidates"])
    summary = read(final / "summary.json")
    assert abs(sum(costs) - summary["combined_compact_cost_usd_upper"]) < 1e-12
    assert costs[0] <= manifest["max_run_usd"] and costs[1] <= continuation["new_budget_usd"]
    return {"physical_calls": 96, "complete_states": 12, "unique_image_jobs": 96,
            "request_and_image_bytes_verified": True, "A0_unchanged": True,
            "preflight_stops_without_request": 1, "billed_retries_in_continuation": 0,
            "recomputed_cost_usd_upper": sum(costs), "original_sealed_files_unchanged": len(seal["files"]),
            "meaning": "engineering verification, not image accuracy or utility validation"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = verify()
    write_new(args.out, result)
    print(json.dumps(result, indent=2))
