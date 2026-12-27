#!/usr/bin/env python3
"""P0 compact-reader calibration over the entire 96-image pool, no retries."""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from activeprobe.backend import ModelError
from activeprobe.budget import BudgetExceeded, Ledger
from activeprobe.config import load_credentials, role_config
from activeprobe.data import Candidate, Example, image_path, sha256
from activeprobe.selector import EvidenceStore
from activeprobe.utility_measurement import check_state, write_new
from scripts.utility_p0_run_readouts import LoggedBackend, append, failure_requires_abort, verify_lock

CONSTRAINTS = {
    "target_characters": 1200, "hard_max_characters": 2000,
    "priority": "Preserve question-relevant entities, requested years, exact numbers, units, labels and limitations. Label computed values as computed.",
    "compression": "Use concise semicolon-separated facts. For irrelevant evidence, identify its actual subject and the missing requested information in 1-2 sentences. Omit exhaustive unrelated rows and years outside the question; do not omit relevant qualifications to meet the target.",
    "readability": "Distinguish visually unreadable evidence from readable but irrelevant or unlabeled evidence. Do not infer invisible legends or headings.",
}


def compact_payload(payload):
    if set(payload) != {"question", "evidence"}:
        raise ValueError("unexpected image reader payload")
    return {**deepcopy(payload), "reading_constraints": deepcopy(CONSTRAINTS)}


class CompactBackend(LoggedBackend):
    def call(self, stage, payload, media=None):
        if stage != "inspect":
            raise ValueError("compact calibration only reads images")
        return super().call(stage, compact_payload(payload), media)


def execute(prepared, source_run, out, cap, prompt):
    bundle = ROOT / "outputs/utility-p0-calibration-v1"
    verify_lock(bundle, "preparation-lock.json")
    verify_lock(prepared, "readout-lock.json")
    verify_lock(source_run, "run-lock.json")
    old_manifest = json.loads((source_run / "manifest.json").read_text())
    if old_manifest["prepared_lock_sha256"] != sha256(prepared / "readout-lock.json"):
        raise ValueError("old run and prepared pool differ")
    rows = json.loads((bundle / "online-examples.json").read_text())
    examples = {r["q_id"]: Example(r["q_id"], r["question"], tuple(Candidate(**c) for c in r["candidates"])) for r in rows}
    readouts = json.loads((prepared / "readouts.json").read_text())
    lookup = {(r["q_id"], r["quote_id"]): r for r in readouts}
    jobs = json.loads((prepared / "image_jobs.json").read_text())
    old_readouts = {(r["q_id"], r["quote_id"]): r for r in json.loads((source_run / "readouts.json").read_text())}
    answers = [json.loads(s) for s in (source_run / "initial-answers.jsonl").read_text().splitlines()]
    for answer in answers:
        row = lookup[(answer["q_id"], answer["initial_id"])]
        if row["status"] not in ("ready_verbatim_text", "ready_empty_text") or row["observation"] != old_readouts[(answer["q_id"], answer["initial_id"])]["observation"]:
            raise ValueError("A0 reuse requires identical initial text observations")
    for job in jobs:
        if sha256(image_path(ROOT / "data/mmdocrag", job["image"]["path"])) != job["image"]["sha256"]:
            raise ValueError("image changed")
    config = json.loads((source_run / "config.json").read_text())
    ledger = Ledger(cap)
    if out.exists():
        raise FileExistsError("output directory already exists")
    keys = load_credentials(config, prompt=prompt, roles=("reader",))
    # Same endpoint/key also satisfies the inherited transport's answer-role reserve;
    # this subclass refuses answer calls. No initial answer is regenerated.
    out.mkdir(parents=True)
    backend = CompactBackend(config, keys, ledger, out)
    source_files = ["scripts/utility_p0_compact_reader.py", "scripts/utility_p0_run_readouts.py"] + [str(p.relative_to(ROOT)) for p in sorted((ROOT / "activeprobe").glob("*.py"))]
    hashes = {}
    for name in source_files:
        dest = out / "snapshot" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, dest)
        hashes[name] = sha256(dest)
    write_new(out / "manifest.json", {"stage": "P0_compact_reader_calibration", "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_hashes": hashes, "source_run_lock_sha256": sha256(source_run / "run-lock.json"),
        "prepared_lock_sha256": sha256(prepared / "readout-lock.json"), "constraints": CONSTRAINTS,
        "config": config, "max_run_usd": cap, "planned_calls": len(jobs), "hard_observation_limit": 2000,
        "retries": 0, "scope": "all image candidates; post-v1 calibration, not confirmatory comparison",
        "A0_reused": len(answers), "A0_input_equality_checked": True, "independent_judge_configured": False})
    failures, aborted = [], False
    for number, job in enumerate(jobs, 1):
        if any(sha256(ROOT / p) != h for p, h in hashes.items()):
            raise ValueError("source changed during run")
        qid, quote = job["q_id"], job["quote_id"]
        backend.context = {"q_id": qid, "quote_id": quote, "job_id": job["job_id"]}
        before = len(ledger.events)
        status = "ok"
        try:
            observation = EvidenceStore(examples[qid], ROOT / "data/mmdocrag", backend, 1).open([quote])[0]
            lookup[(qid, quote)].update(status="ready_model_image", observation=observation, model_calls=1,
                                        reader=role_config(config, "reader")["model"], reader_policy="compact_v1")
        except (ModelError, BudgetExceeded, OSError) as exc:
            status = "failed"
            aborted = failure_requires_abort(ledger.events[before:], config)
            failures.append({**backend.context, "type": type(exc).__name__, "abort": aborted})
            lookup[(qid, quote)].update(status="failed_image_reader", observation=None, model_calls=sum(e.get("llm_calls", 0) for e in ledger.events[before:]))
        append(out / "events.jsonl", {**backend.context, "status": status, "trace": ledger.events[before:]})
        append(out / "readout-results.jsonl", lookup[(qid, quote)])
        print(f"compact {number}/{len(jobs)} q={qid} {quote}: {status}; cost=${ledger.spent_usd_upper:.6f}", flush=True)
        if aborted:
            break
    states = []
    for answer in answers:
        qid, initial_id = answer["q_id"], answer["initial_id"]
        observations = [lookup[(qid, c.quote_id)] for c in examples[qid].candidates]
        if answer["status"] != "ok" or any(r["observation"] is None for r in observations):
            continue
        state = {"q_id": qid, "question": examples[qid].question, "answerer": role_config(config, "answer")["model"],
                 "observations": [lookup[(qid, initial_id)]["observation"]],
                 "candidates": [r["observation"] for r in observations if r["quote_id"] != initial_id],
                 "initial_answer": answer["answer"]}
        check_state(state)
        states.append(state)
    write_new(out / "readouts.json", readouts)
    write_new(out / "states.json", states)
    shutil.copyfile(source_run / "initial-answers.jsonl", out / "reused-initial-answers.jsonl")
    summary = {"status": "aborted" if aborted else "completed_with_failures" if failures else "complete",
               "image_readouts_ok": sum(r["status"] == "ready_model_image" for r in readouts),
               "complete_states": len(states), "failures": failures,
               "new_model_api_calls": sum(e.get("llm_calls", 0) for e in ledger.events),
               "cost_usd_upper": ledger.spent_usd_upper, "max_run_usd": cap,
               "reused_A0_count": len(answers), "independent_quality_calibration_completed": False,
               "counterfactual_answers_generated": False, "quality_review": "pending"}
    write_new(out / "summary.json", summary)
    write_new(out / "run-lock.json", {p.name: sha256(p) for p in sorted(out.iterdir()) if p.is_file()})
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, default=ROOT / "outputs/utility-p0-readouts-prepared-v1")
    parser.add_argument("--source-run", type=Path, default=ROOT / "outputs/utility-p0-readouts-run-v1")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-run-usd", type=float, required=True)
    parser.add_argument("--key-prompt", action="store_true")
    args = parser.parse_args()
    execute(args.prepared, args.source_run, args.out, args.max_run_usd, args.key_prompt)
