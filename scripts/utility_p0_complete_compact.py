#!/usr/bin/env python3
"""Complete only unattempted jobs after a compact-reader budget preflight stop."""
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from activeprobe.budget import Ledger
from activeprobe.config import load_credentials, role_config
from activeprobe.data import Candidate, Example, sha256
from activeprobe.selector import EvidenceStore
from activeprobe.utility_measurement import check_state, write_new
from scripts.utility_p0_compact_reader import CompactBackend, CONSTRAINTS
from scripts.utility_p0_run_readouts import append, verify_lock


def main():
    parent = ROOT / "outputs/utility-p0-compact-reader-v1"
    out = ROOT / "outputs/utility-p0-compact-reader-completed-v1"
    verify_lock(parent, "run-lock.json")
    prepared = ROOT / "outputs/utility-p0-readouts-prepared-v1"
    verify_lock(prepared, "readout-lock.json")
    bundle = ROOT / "outputs/utility-p0-calibration-v1"
    verify_lock(bundle, "preparation-lock.json")
    manifest = json.loads((parent / "manifest.json").read_text())
    assert manifest["constraints"] == CONSTRAINTS
    assert all(sha256(ROOT / p) == h for p, h in manifest["source_hashes"].items())
    config = manifest["config"]
    readouts = json.loads((parent / "readouts.json").read_text())
    lookup = {(r["q_id"], r["quote_id"]): r for r in readouts}
    pending = [j for j in json.loads((prepared / "image_jobs.json").read_text()) if lookup[(j["q_id"], j["quote_id"])]["observation"] is None]
    assert len(pending) == 4 and all(lookup[(j["q_id"], j["quote_id"])]["model_calls"] == 0 for j in pending)
    rows = json.loads((bundle / "online-examples.json").read_text())
    examples = {r["q_id"]: Example(r["q_id"], r["question"], tuple(Candidate(**c) for c in r["candidates"])) for r in rows}
    assert not out.exists()
    keys = load_credentials(config, prompt=True, roles=("reader",))
    out.mkdir()
    ledger = Ledger(.10)
    backend = CompactBackend(config, keys, ledger, out)
    write_new(out / "manifest.json", {"stage": "unattempted_jobs_only_continuation", "parent_run_lock_sha256": sha256(parent / "run-lock.json"),
        "source_sha256": sha256(Path(__file__)), "constraints": CONSTRAINTS, "new_budget_usd": .10,
        "pending_jobs": [{"q_id": j["q_id"], "quote_id": j["quote_id"]} for j in pending],
        "previously_billed_requests_retried": 0})
    for job in pending:
        qid, quote = job["q_id"], job["quote_id"]
        from activeprobe.data import image_path
        assert sha256(image_path(ROOT / "data/mmdocrag", job["image"]["path"])) == job["image"]["sha256"]
        backend.context = {"q_id": qid, "quote_id": quote, "job_id": job["job_id"]}
        before = len(ledger.events)
        try:
            observation = EvidenceStore(examples[qid], ROOT / "data/mmdocrag", backend, 1).open([quote])[0]
            lookup[(qid, quote)].update(status="ready_model_image", observation=observation, model_calls=1,
                                        reader=role_config(config, "reader")["model"], reader_policy="compact_v1")
        finally:
            append(out / "events.jsonl", {**backend.context, "trace": ledger.events[before:]})
        print(f"completed q={qid} {quote}; added cost=${ledger.spent_usd_upper:.6f}", flush=True)
    answers = [json.loads(s) for s in (parent / "reused-initial-answers.jsonl").read_text().splitlines()]
    states = []
    for answer in answers:
        qid, initial = answer["q_id"], answer["initial_id"]
        all_rows = [lookup[(qid, c.quote_id)] for c in examples[qid].candidates]
        assert answer["status"] == "ok" and all(r["observation"] is not None for r in all_rows)
        state = {"q_id": qid, "question": examples[qid].question, "answerer": role_config(config, "answer")["model"],
                 "observations": [lookup[(qid, initial)]["observation"]], "initial_answer": answer["answer"],
                 "candidates": [r["observation"] for r in all_rows if r["quote_id"] != initial]}
        check_state(state); states.append(state)
    write_new(out / "readouts.json", readouts)
    write_new(out / "states.json", states)
    previous = json.loads((parent / "summary.json").read_text())
    summary = {"status": "complete", "complete_states": len(states), "image_readouts_ok": 96,
               "new_model_api_calls": 4, "new_cost_usd_upper": ledger.spent_usd_upper,
               "combined_compact_calls": previous["new_model_api_calls"] + 4,
               "combined_compact_cost_usd_upper": previous["cost_usd_upper"] + ledger.spent_usd_upper,
               "independent_quality_calibration_completed": False, "counterfactual_answers_generated": False}
    write_new(out / "summary.json", summary)
    write_new(out / "run-lock.json", {p.name: sha256(p) for p in out.iterdir() if p.is_file()})
    print(json.dumps(summary, indent=2))


if __name__ == "__main__": main()
