#!/usr/bin/env python3
"""Recompute v5 reader provenance/cost and conditional old-label algebra offline."""
import base64
import hashlib
import json
from math import isclose
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from activeprobe.backend import PROMPTS, SYSTEM_PREFIX
from activeprobe.config import role_config
from activeprobe.data import sha256
from activeprobe.reader_policy_v5 import reader_payload
from activeprobe.utility_atomic_review import score_item as old_score
from activeprobe.utility_quality_v5 import EXTRA_FIDELITY
from activeprobe.utility_measurement import write_new
from scripts.utility_p0_run_readouts import verify_lock

OUT = ROOT / "outputs/utility-p0-reader-regression-v5"


def read(path):
    return json.loads(path.read_text())


def lines(path):
    return [json.loads(x) for x in path.read_text().splitlines()]


def verify():
    verify_lock(OUT, "preparation-lock.json")
    verify_lock(OUT / "run", "run-lock.json")
    design = read(OUT / "design.json")
    for name, expected in design["source_hashes"].items():
        assert sha256(ROOT / name) == expected, name
        assert sha256(OUT / "snapshot" / name) == expected, name
    assert sha256(ROOT / "outputs/utility-p0-calibration-v1/online-examples.json") == design["online_examples_sha256"]
    assert read(OUT / "run/manifest.json")["preparation_lock_sha256"] == sha256(OUT / "preparation-lock.json")
    old_jobs = {(r["q_id"], r["quote_id"]): r for r in read(ROOT / "outputs/utility-p0-readouts-prepared-v1/image_jobs.json")}
    requests, events, readouts = [lines(OUT / "run" / f) for f in ("requests.jsonl", "events.jsonl", "readouts.jsonl")]
    assert len(requests) == len(events) == len(readouts) == len(design["jobs"]) == 6
    config = read(OUT / "config.json"); rate = role_config(config, "reader")
    total = 0.; lengths = []; request_ids = []; verified = []
    for job, request, event, result in zip(design["jobs"], requests, events, readouts):
        pair = (job["q_id"], job["quote_id"])
        for record in (request, event, result):
            assert (record["q_id"], record["quote_id"]) == pair
        assert request["payload"] == reader_payload(old_jobs[pair]["payload"])
        assert request["system"] == SYSTEM_PREFIX + PROMPTS["inspect"]
        assert request["stage"] == "inspect" and request["attempted_http"] is True
        image_file = ROOT / "data/mmdocrag" / job["image"]["path"]
        assert sha256(image_file) == job["image"]["sha256"]
        data_url = "data:image/jpeg;base64," + base64.b64encode(image_file.read_bytes()).decode()
        assert request["media"] == [{"type": "text", "text": f"Evidence {pair[1]}:"},
                                    {"type": "image_url", "data_url_sha256": hashlib.sha256(data_url.encode()).hexdigest()}]
        model_events = [e for e in event["trace"] if e.get("llm_calls")]
        assert len(model_events) == 1
        e = model_events[0]
        assert e["llm_calls"] == 1 and e["role"] == "reader" and e["stage"] == "inspect"
        assert e["accounting"] == "usage_at_configured_rate_ceiling"
        assert e["base_url"] == rate["base_url"] and e["model"] == rate["model"]
        assert e["request_id"] == request["request_id"]
        request_ids.append(e["request_id"])
        assert 0 <= e["cached_input_tokens"] <= e["input_tokens"] <= e["input_token_bound"]
        assert 0 <= e["output_tokens"] <= rate["max_output_tokens"]
        cost = ((e["input_tokens"] - e["cached_input_tokens"]) * rate["input_usd_per_million"]
                + e["cached_input_tokens"] * rate["cached_input_usd_per_million"]
                + e["output_tokens"] * rate["output_usd_per_million"]) / 1e6
        assert isclose(cost, e["cost_usd_upper"], abs_tol=1e-12)
        total += cost
        assert result["status"] == "ok" and e["output"]["observations"] == [result["observation"]]
        content = result["observation"]["content"]
        assert result["observation"]["quote_id"] == pair[1] and 0 < len(content) <= 2000
        lengths.append(len(content))
        verified.append({"q_id": pair[0], "quote_id": pair[1], "characters": len(content), "cost_usd_upper": cost})
    assert len(set(request_ids)) == 6
    summary = read(OUT / "run/summary.json")
    assert summary["status"] == "complete" and summary["actual_calls"] == 6
    assert isclose(total, summary["cost_usd_upper"], abs_tol=1e-12) and total <= design["max_run_usd"]
    legacy = {}
    for name, field in [("validation-locked-v1", "files"), ("utility-p0-source-v3", "artifact_files"),
                        ("utility-p0-atomic-source-v3", "artifact_files"), ("utility-p0-real-source-v4", "artifact_files")]:
        locked = read(ROOT / "outputs" / name / "seal.json")[field]
        for path, expected in locked.items():
            assert sha256(ROOT / path) == expected, path
        legacy[name] = len(locked)
    audit = read(OUT / "semantic-audit.json")
    assert [(r["q_id"], r["quote_id"]) for r in audit["items"]] == [(j["q_id"], j["quote_id"]) for j in design["jobs"]]
    assert audit["all_criteria_pass"] == all(r["criterion_pass"] for r in audit["items"])
    return {"schema": "repairs-v5-verification", "actual_calls": 6, "retries": 0,
            "cost_usd_upper": total, "payloads_and_image_hashes_verified": True,
            "old_immutable_file_counts_verified": legacy, "items": verified,
            "semantic_pass_count": sum(r["criterion_pass"] for r in audit["items"]),
            "semantic_gate_pass": audit["all_criteria_pass"], "independent_review": False,
            "verification_code_sha256": sha256(Path(__file__)), "ready_for_H1": False}


def algebra_replay():
    answers = read(ROOT / "outputs/utility-p0-real-calibration-v4/judging/answers.json")
    references = read(ROOT / "outputs/utility-p0-real-calibration-v4/references.json")
    units = {r["reference_id"]: [u["unit_id"] for u in r["required_units"]] for r in references}
    ref_for = {a["item_id"]: a["reference_id"] for a in answers}
    rows = []; source_hashes = {}
    for reviewer in ("a", "b"):
        path = ROOT / f"outputs/utility-p0-cursor-review-{reviewer}-v1/real-v4/grades.json"
        source_hashes[str(path.relative_to(ROOT))] = sha256(path)
        for item in read(path)["items"]:
            iid = item["item_id"]
            old = old_score(item, units[ref_for[iid]])
            base = None if old is None else sum(u["credit"] for u in item["units"]) / len(item["units"])
            new = None if base is None else base * (EXTRA_FIDELITY if item["extraneous_material_error"] else 1)
            rows.append({"reviewer": reviewer, "item_id": iid, "base": base,
                         "old_extra_flag": item["extraneous_material_error"], "old_Q": old,
                         "conditional_multiplicative_Q": new, "changed": old != new})
    return {"schema": "conditional-old-label-algebra-only", "source_hashes": source_hashes,
            "not_v5_semantic_regrading": True, "new_utility_labels_created": False,
            "old_materiality_disagreements_resolved": False, "penalty_factor": EXTRA_FIDELITY,
            "changed_reviewer_item_count": sum(r["changed"] for r in rows), "items": rows}


if __name__ == "__main__":
    result = verify()
    write_new(OUT / "verification.json", result)
    write_new(OUT / "conditional-algebra-replay.json", algebra_replay())
    print(json.dumps(result, indent=2))
