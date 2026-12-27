#!/usr/bin/env python3
"""Run fixed P0 image readouts and A0 only; no selection, revisions or judging."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from activeprobe.backend import APIBackend, ModelError, PROMPTS, SYSTEM_PREFIX
from activeprobe.budget import BudgetExceeded, Ledger
from activeprobe.config import load_credentials, role_config
from activeprobe.data import Candidate, Example, sha256
from activeprobe.selector import EvidenceStore
from activeprobe.utility_measurement import check_answer, check_state, digest, write_new


def append(path, value):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()


def verify_lock(folder, name):
    locked = json.loads((folder / name).read_text())
    for relative, expected in locked.items():
        path = (folder / relative).resolve()
        if not path.is_relative_to(folder.resolve()) or sha256(path) != expected:
            raise ValueError("locked input changed")


def failure_requires_abort(events, config):
    model_events = [e for e in events if e.get("llm_calls")]
    if len(model_events) != 1:
        return True
    event = model_events[0]
    if event.get("accounting") != "usage_at_configured_rate_ceiling":
        return True
    entry = role_config(config, event["role"])
    return (event.get("input_tokens", entry["max_input_tokens"] + 1) > event.get("input_token_bound", 0)
            or event.get("output_tokens", entry["max_output_tokens"] + 1) > entry["max_output_tokens"])


class LoggedBackend(APIBackend):
    def __init__(self, config, keys, ledger, out):
        super().__init__(config, keys, ledger, required_roles=("reader", "answer"))
        self.out = out
        self.context = {}

    def call(self, stage, payload, media=None):
        if stage not in ("inspect", "answer"):
            raise ValueError("P0 readout runner cannot select, revise or judge")
        before = len(self.ledger.events)
        record = {**self.context, "stage": stage, "system": SYSTEM_PREFIX + PROMPTS[stage],
                  "payload": payload, "media": []}
        for part in media or []:
            if part["type"] == "text":
                record["media"].append(part)
            else:
                record["media"].append({"type": "image_url", "data_url_sha256":
                                         hashlib.sha256(part["image_url"]["url"].encode()).hexdigest()})
        try:
            return super().call(stage, payload, media)
        finally:
            events = self.ledger.events[before:]
            record.update(request_id=next((e.get("request_id") for e in events if e.get("llm_calls")), None),
                          attempted_http=any(e.get("llm_calls") for e in events))
            append(self.out / "requests.jsonl", record)


def execute(bundle, prepared, config_path, out, max_run_usd, key_prompt):
    verify_lock(bundle, "preparation-lock.json")
    verify_lock(prepared, "readout-lock.json")
    source_manifest = json.loads((prepared / "source-manifest.json").read_text())
    if source_manifest["online_examples_sha256"] != sha256(bundle / "online-examples.json"):
        raise ValueError("readout plan belongs to a different candidate pool")
    if source_manifest["legacy_image_prompt_source_sha256"] != sha256(ROOT / "activeprobe/backend.py"):
        raise ValueError("prepared image prompt source changed")
    rows = json.loads((bundle / "online-examples.json").read_text())
    examples = {r["q_id"]: Example(r["q_id"], r["question"], tuple(Candidate(**c) for c in r["candidates"])) for r in rows}
    inventory = json.loads((bundle / "evidence-inventory.json").read_text())
    initial_ids = {r["q_id"]: r["initial_id"] for r in inventory}
    readouts = json.loads((prepared / "readouts.json").read_text())
    lookup = {(r["q_id"], r["quote_id"]): r for r in readouts}
    jobs = json.loads((prepared / "image_jobs.json").read_text())
    for job in jobs:
        if job["system"] != SYSTEM_PREFIX + PROMPTS["inspect"]:
            raise ValueError("reader prompt changed")
        from activeprobe.data import image_path
        if sha256(image_path(ROOT / "data/mmdocrag", job["image"]["path"])) != job["image"]["sha256"]:
            raise ValueError("image bytes changed")
    config = json.loads(config_path.read_text())
    ledger = Ledger(max_run_usd)
    if out.exists():
        raise FileExistsError("output directory must not exist")
    keys = load_credentials(config, prompt=key_prompt, roles=("reader", "answer"))
    out.mkdir(parents=True)
    backend = LoggedBackend(config, keys, ledger, out)
    sources = ["scripts/utility_p0_run_readouts.py", "activeprobe/backend.py", "activeprobe/budget.py",
               "activeprobe/config.py", "activeprobe/data.py", "activeprobe/selector.py",
               "activeprobe/utility_measurement.py", "activeprobe/utility_readouts.py"]
    source_hashes = {}
    for name in sources:
        target = out / "snapshot" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
        source_hashes[name] = sha256(target)
    write_new(out / "manifest.json", {"created_utc": datetime.now(timezone.utc).isoformat(),
        "stage": "P0_shared_readouts_and_initial_answers", "q_ids": list(examples),
        "source_hashes": source_hashes, "prepared_lock_sha256": sha256(prepared / "readout-lock.json"),
        "config": config, "max_run_usd": max_run_usd, "planned_image_calls": len(jobs),
        "planned_initial_answer_calls": len(examples), "retries": 0,
        "text_reader": "verbatim pass-through; explicit empty-source marker",
        "cost_scope": "actual usage at frozen configured rates, not supplier invoice",
        "independent_judge_configured": False,
        "disabled": ["selection", "counterfactual_revision", "quality_judging"]})
    write_new(out / "config.json", config)
    aborted, failures, initial_answers = False, [], []

    def check_sources():
        if any(sha256(ROOT / p) != expected for p, expected in source_hashes.items()):
            raise ValueError("source changed during run")

    for number, job in enumerate(jobs, 1):
        check_sources()
        qid, quote_id = job["q_id"], job["quote_id"]
        backend.context = {"q_id": qid, "quote_id": quote_id, "job_id": job["job_id"]}
        before = len(ledger.events)
        status = "ok"
        try:
            store = EvidenceStore(examples[qid], ROOT / "data/mmdocrag", backend, 1)
            observation = store.open([quote_id])[0]
            lookup[(qid, quote_id)].update(status="ready_model_image", observation=observation,
                                          model_calls=1, reader=role_config(config, "reader")["model"])
        except (ModelError, BudgetExceeded, OSError) as exc:
            status = "failed"
            events = ledger.events[before:]
            aborted = failure_requires_abort(events, config)
            failure = {**backend.context, "type": type(exc).__name__, "abort": aborted}
            failures.append(failure)
            lookup[(qid, quote_id)].update(status="failed_image_reader", observation=None,
                                          model_calls=sum(e.get("llm_calls", 0) for e in events))
        append(out / "events.jsonl", {**backend.context, "status": status, "trace": ledger.events[before:]})
        append(out / "readout-results.jsonl", lookup[(qid, quote_id)])
        print(f"image {number}/{len(jobs)} q={qid} {quote_id}: {status}; cost_upper=${ledger.spent_usd_upper:.6f}", flush=True)
        if aborted:
            break
    if not aborted:
        for qid, example in examples.items():
            check_sources()
            initial = lookup[(qid, initial_ids[qid])]
            if initial["observation"] is None:
                initial_answers.append({"q_id": qid, "status": "missing_initial_observation", "answer": None})
                continue
            backend.context = {"q_id": qid, "stage_id": "initial_answer"}
            before = len(ledger.events)
            item = {"q_id": qid, "initial_id": initial_ids[qid], "answer": None}
            try:
                answer = backend.call("answer", {"question": example.question, "observations": [initial["observation"]]})
                check_answer(answer, [initial_ids[qid]])
                item.update(status="ok", answer=answer)
            except (ModelError, BudgetExceeded, OSError, ValueError) as exc:
                aborted = failure_requires_abort(ledger.events[before:], config)
                failures.append({**backend.context, "type": type(exc).__name__, "abort": aborted})
                item.update(status="failed")
            initial_answers.append(item)
            append(out / "events.jsonl", {**backend.context, "status": item["status"], "trace": ledger.events[before:]})
            append(out / "initial-answers.jsonl", item)
            print(f"A0 q={qid}: {item['status']}; cost_upper=${ledger.spent_usd_upper:.6f}", flush=True)
            if aborted:
                break
    states = []
    for item in initial_answers:
        qid = item["q_id"]
        observations = [lookup[(qid, c.quote_id)] for c in examples[qid].candidates]
        if item["status"] != "ok" or any(r["observation"] is None for r in observations):
            continue
        state = {"q_id": qid, "question": examples[qid].question,
                 "answerer": role_config(config, "answer")["model"],
                 "observations": [lookup[(qid, initial_ids[qid])]["observation"]],
                 "candidates": [r["observation"] for r in observations if r["quote_id"] != initial_ids[qid]],
                 "initial_answer": item["answer"]}
        check_state(state)
        states.append(state)
    write_new(out / "readouts.json", readouts)
    write_new(out / "states.json", states)
    summary = {"status": "aborted" if aborted else "completed_with_failures" if failures else "complete",
               "image_readouts_ok": sum(r["status"] == "ready_model_image" for r in readouts),
               "initial_answers_ok": sum(r["status"] == "ok" for r in initial_answers),
               "complete_states": len(states), "failures": failures,
               "model_api_calls": sum(e.get("llm_calls", 0) for e in ledger.events),
               "cost_usd_upper": ledger.spent_usd_upper, "max_run_usd": max_run_usd,
               "independent_quality_calibration_completed": False,
               "counterfactual_answers_generated": False, "readout_quality_review": "pending"}
    write_new(out / "summary.json", summary)
    write_new(out / "run-lock.json", {p.name: sha256(p) for p in sorted(out.iterdir()) if p.is_file()})
    print(json.dumps(summary, indent=2), flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=ROOT / "outputs/utility-p0-calibration-v1")
    parser.add_argument("--prepared", type=Path, default=ROOT / "outputs/utility-p0-readouts-prepared-v1")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/deepseek-flash.json")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-run-usd", type=float, required=True)
    parser.add_argument("--key-prompt", action="store_true")
    args = parser.parse_args()
    result = execute(args.bundle, args.prepared, args.config, args.out, args.max_run_usd, args.key_prompt)
    raise SystemExit(1 if result["status"] == "aborted" else 0)
