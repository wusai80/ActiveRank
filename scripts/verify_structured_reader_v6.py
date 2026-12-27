#!/usr/bin/env python3
"""Offline verification and explicitly posthoc interface diagnosis for v6."""
from copy import deepcopy
import base64
import hashlib
import json
from math import isclose
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from activeprobe.backend import SYSTEM_PREFIX
from activeprobe.config import role_config
from activeprobe.data import sha256
from activeprobe.structured_reader_v6 import PROMPT, validate_and_render
from activeprobe.utility_measurement import write_new
from scripts.utility_p0_run_readouts import verify_lock

OUT = ROOT / "outputs/utility-p0-structured-reader-v6"


def read(path):
    return json.loads(path.read_text())


def lines(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def diagnose_ids():
    """Change only the model's echoed quote_id in a copy, never a usable readout.

    This is a posthoc way to reveal the next validator failure, not a rerun or
    approval of content. Original acceptance and logs remain unchanged.
    """
    rows = []
    for row in lines(OUT / "run/readouts.jsonl"):
        raw = row["structured"]
        result = {"q_id": row["q_id"], "quote_id": row["quote_id"], "original_status": row["status"],
                  "original_first_error": row.get("validation_error"),
                  "model_echoed_id": None if raw is None else raw.get("quote_id"),
                  "shadow_status": "no_parsed_response"}
        if raw is not None:
            shadow = deepcopy(raw); shadow["quote_id"] = row["quote_id"]
            try:
                output = validate_and_render(shadow, row["quote_id"])
                result.update(shadow_status="internally_valid", shadow_characters=len(output["observation"]["content"]))
            except ValueError as exc:
                result.update(shadow_status="still_invalid", shadow_first_error=str(exc))
        rows.append(result)
    return {"schema": "v6-posthoc-id-only-diagnostic", "posthoc": True,
            "only_changed_field_in_memory": "quote_id", "usable_observations_created": False,
            "original_gate_or_results_changed": False, "items": rows}


def verify():
    verify_lock(OUT, "preparation-lock.json"); verify_lock(OUT / "run", "run-lock.json")
    design = read(OUT / "design.json")
    assert design["prompt"] == PROMPT
    assert sha256(ROOT / "outputs/utility-p0-readouts-prepared-v1/image_jobs.json") == design["source_jobs_sha256"]
    for name, h in design["source_hashes"].items():
        assert sha256(ROOT / name) == h and sha256(OUT / "snapshot" / name) == h, name
    assert read(OUT / "run/manifest.json")["preparation_lock_sha256"] == sha256(OUT / "preparation-lock.json")
    requests, events, outputs = [lines(OUT / "run" / name) for name in ("requests.jsonl", "events.jsonl", "readouts.jsonl")]
    assert len(requests) == len(events) == len(outputs) == len(design["jobs"]) == 12
    entry = role_config(read(OUT / "config.json"), "reader")
    total = 0.; passes = 0; request_ids = []; rows = []
    for job, request, event, output in zip(design["jobs"], requests, events, outputs):
        pair = (job["q_id"], job["quote_id"])
        for record in (request, event, output):
            assert (record["q_id"], record["quote_id"]) == pair
        assert request["payload"] == job["payload"]
        assert set(request["payload"]) == {"question", "evidence"}
        assert request["system"] == SYSTEM_PREFIX + PROMPT
        assert request["stage"] == "inspect" and request["attempted_http"] is True
        image_path = ROOT / "data/mmdocrag" / job["image"]["path"]
        assert sha256(image_path) == job["image"]["sha256"]
        data_url = "data:image/jpeg;base64," + base64.b64encode(image_path.read_bytes()).decode()
        assert request["media"] == [{"type": "text", "text": f"Evidence {pair[1]}:"},
                                     {"type": "image_url", "data_url_sha256": hashlib.sha256(data_url.encode()).hexdigest()}]
        model_events = [e for e in event["trace"] if e.get("llm_calls")]
        assert len(model_events) == 1
        e = model_events[0]
        assert e["llm_calls"] == 1 and e["role"] == "reader" and e["stage"] == "inspect"
        assert e["base_url"] == entry["base_url"] and e["model"] == entry["model"]
        assert e["accounting"] == "usage_at_configured_rate_ceiling"
        assert e["request_id"] == request["request_id"]
        request_ids.append(e["request_id"])
        assert 0 <= e["cached_input_tokens"] <= e["input_tokens"] <= e["input_token_bound"]
        assert 0 <= e["output_tokens"] <= entry["max_output_tokens"]
        cost = ((e["input_tokens"] - e["cached_input_tokens"]) * entry["input_usd_per_million"]
                + e["cached_input_tokens"] * entry["cached_input_usd_per_million"]
                + e["output_tokens"] * entry["output_usd_per_million"]) / 1e6
        assert isclose(cost, e["cost_usd_upper"], abs_tol=1e-12)
        total += cost
        assert e["output"] == output["structured"]
        try:
            expected = validate_and_render(output["structured"], job["quote_id"])
        except ValueError as exc:
            assert output["status"] == "validation_failed" and output["rendered"] is None
            assert output["validation_error"] == str(exc)
        else:
            assert output["status"] == "ok" and output["rendered"] == expected
            passes += 1
        rows.append({"q_id": pair[0], "quote_id": pair[1], "group": job["group"], "status": output["status"], "cost_usd_upper": cost})
    assert len(set(request_ids)) == 12
    summary = read(OUT / "run/summary.json")
    assert summary["actual_calls"] == 12 and summary["internal_check_pass_count"] == passes
    assert isclose(total, summary["cost_usd_upper"], abs_tol=1e-12) and total <= design["max_run_usd"]
    assert summary["status"] == "complete_with_failures"
    old = {}
    for name, field in [("validation-locked-v1", "files"), ("utility-p0-source-v3", "artifact_files"),
                        ("utility-p0-atomic-source-v3", "artifact_files"), ("utility-p0-real-source-v4", "artifact_files"),
                        ("utility-p0-repair-source-v5", "artifact_files")]:
        values = read(ROOT / "outputs" / name / "seal.json")[field]
        for name_in_seal, expected_hash in values.items():
            assert sha256(ROOT / name_in_seal) == expected_hash, name_in_seal
        old[name] = len(values)
    audit = read(OUT / "semantic-audit.json")
    assert [(a["q_id"], a["quote_id"]) for a in audit["items"]] == [(j["q_id"], j["quote_id"]) for j in design["jobs"]]
    joint = []
    for row, a in zip(rows, audit["items"]):
        accepted = row["status"] == "ok" and a["criterion_pass"]
        joint.append({**row, "source_criterion_pass": a["criterion_pass"], "joint_pass": accepted})
    return {"schema": "structured-reader-v6-verification", "actual_calls": 12, "cost_usd_upper": total,
            "requests_and_raw_responses_verified": True, "internal_check_pass_count": passes,
            "raw_source_criterion_pass_count": sum(a["criterion_pass"] for a in audit["items"]),
            "joint_pass_count": sum(r["joint_pass"] for r in joint), "all_gates_pass": all(r["joint_pass"] for r in joint),
            "old_immutable_counts_verified": old, "items": joint, "verification_code_sha256": sha256(Path(__file__)),
            "independent_semantic_review": False, "ready_for_H1": False}


if __name__ == "__main__":
    result = verify()
    write_new(OUT / "verification.json", result)
    write_new(OUT / "posthoc-id-diagnostic.json", diagnose_ids())
    print(json.dumps({k: v for k, v in result.items() if k != "items"}, indent=2))
