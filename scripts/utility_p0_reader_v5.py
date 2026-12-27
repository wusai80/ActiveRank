#!/usr/bin/env python3
"""Freeze and run six exposed reader regressions; no selection or answers."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from activeprobe.backend import ModelError
from activeprobe.budget import BudgetExceeded, Ledger
from activeprobe.config import load_credentials
from activeprobe.data import Candidate, Example, image_path, sha256
from activeprobe.reader_policy_v5 import CONSTRAINTS, reader_payload
from activeprobe.selector import EvidenceStore
from activeprobe.utility_measurement import write_new
from scripts.utility_p0_run_readouts import LoggedBackend, append, failure_requires_abort, verify_lock

OUT = ROOT / "outputs/utility-p0-reader-regression-v5"
PREPARED = ROOT / "outputs/utility-p0-readouts-prepared-v1"
BUNDLE = ROOT / "outputs/utility-p0-calibration-v1"
CASES = [
    (232, "image2", "Retain HEV 59%, PHEV 83% for combined BEV driving + stops; if gap computed use 83-59=24 percentage points for that combined scope. No replacement with geometry-derived 23. Do not call combined value driving-only; no exact red-only value is printed."),
    (754, "image2", "Preserve 2019/2020 digital 38,266/39,315 and mobile 29,174/30,783, in thousands (or correct converted units). If changes computed: +1,049/+1,609 thousand. No scale or year swap."),
    (953, "image7", "Period-end Total AUM: 2018 463, 2019 552, 2020 781 ($ billions). If overall change computed +318. 2019 factors +1401 inflows -1351 outflows +45 market -6 other; 2020 +1734 -1597 +79 +13. Net contributions may replace gross flows when correct; do not mix average table."),
    (953, "image1", "Total AUM 2018 471, 2019 500, 2020 657 ($ billions); +186 if computed. This crop lacks heading identifying average/period-end: do not invent either. Composition changes are visible, causal flows are absent."),
    (89, "image2", "Retain visible 51%, 41%, 8%; no visible OS/category legend. Do not invent iOS mapping; confine insufficiency to this image."),
    (1074, "image1", "Readable photograph of people, not a securities table. Say requested note symbol/exchange absent; no guessed ticker, exchange, or claim image is unreadable."),
]


class LabelFirstBackend(LoggedBackend):
    def call(self, stage, payload, media=None):
        if stage != "inspect":
            raise ValueError("reader regression only permits inspect")
        return super().call(stage, reader_payload(payload), media)


def prepare(out):
    verify_lock(BUNDLE, "preparation-lock.json")
    verify_lock(PREPARED, "readout-lock.json")
    pool = {(r["q_id"], r["quote_id"]): r for r in json.loads((PREPARED / "image_jobs.json").read_text())}
    jobs = []
    for qid, quote, criterion in CASES:
        job = pool[qid, quote]
        if sha256(image_path(ROOT / "data/mmdocrag", job["image"]["path"])) != job["image"]["sha256"]:
            raise ValueError("image bytes changed")
        jobs.append({"q_id": qid, "quote_id": quote, "image": job["image"], "criterion": criterion})
    config = json.loads((ROOT / "configs/deepseek-flash.json").read_text())
    config["max_output_tokens"] = 2048
    out.mkdir(parents=True, exist_ok=False)
    sources = [str(p.relative_to(ROOT)) for p in sorted((ROOT / "activeprobe").glob("*.py"))]
    sources += ["scripts/utility_p0_reader_v5.py", "scripts/utility_p0_run_readouts.py",
                "docs/utility-p0-repair-protocol-v5.md", "tests/test_utility_repairs_v5.py"]
    hashes = {}
    for name in sources:
        dest = out / "snapshot" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, dest)
        hashes[name] = sha256(dest)
    write_new(out / "design.json", {"schema": "reader-regression-v5", "created_utc": datetime.now(timezone.utc).isoformat(),
              "jobs": jobs, "constraints": CONSTRAINTS, "source_hashes": hashes,
              "online_examples_sha256": sha256(BUNDLE / "online-examples.json"),
              "prepared_lock_sha256": sha256(PREPARED / "readout-lock.json"),
              "planned_calls": 6, "retries": 0, "max_run_usd": .10,
              "scope": "targeted exposed-image diagnostic; coordinator source review, not independent or confirmatory",
              "failure_policy": "retain every result; no adaptive prompt tuning or replacement in this run",
              "gate": "all six criteria and observation length <=2000; manual semantic audit, no substring accuracy claim",
              "not_generated": ["initial_answers", "revisions", "utility_predictions", "H1_results"]})
    write_new(out / "config.json", config)
    write_new(out / "preparation-lock.json", {p.name: sha256(p) for p in sorted(out.iterdir()) if p.is_file()})
    print("Prepared six exposed regression images; no API calls.")


def run(out, prompt=False):
    verify_lock(out, "preparation-lock.json")
    design = json.loads((out / "design.json").read_text())
    config = json.loads((out / "config.json").read_text())
    def check_inputs():
        if sha256(BUNDLE / "online-examples.json") != design["online_examples_sha256"]:
            raise ValueError("online examples changed")
        if any(sha256(ROOT / p) != h for p, h in design["source_hashes"].items()):
            raise ValueError("frozen source changed")
        for job in design["jobs"]:
            if sha256(image_path(ROOT / "data/mmdocrag", job["image"]["path"])) != job["image"]["sha256"]:
                raise ValueError("frozen image changed")
    check_inputs()
    destination = out / "run"
    if destination.exists():
        raise FileExistsError("refuse rerun/overwrite")
    keys = load_credentials(config, prompt=prompt, roles=("reader",))
    rows = json.loads((BUNDLE / "online-examples.json").read_text())
    examples = {r["q_id"]: Example(r["q_id"], r["question"], tuple(Candidate(**c) for c in r["candidates"])) for r in rows}
    destination.mkdir()
    ledger = Ledger(design["max_run_usd"])
    backend = LabelFirstBackend(config, keys, ledger, destination)
    write_new(destination / "manifest.json", {"preparation_lock_sha256": sha256(out / "preparation-lock.json"),
              "started_utc": datetime.now(timezone.utc).isoformat(), "planned_calls": len(design["jobs"])})
    failures = []; aborted = False
    for number, job in enumerate(design["jobs"], 1):
        check_inputs()
        qid, quote = job["q_id"], job["quote_id"]
        backend.context = {"q_id": qid, "quote_id": quote}
        before = len(ledger.events)
        row = {**backend.context, "status": "ok", "observation": None}
        try:
            row["observation"] = EvidenceStore(examples[qid], ROOT / "data/mmdocrag", backend, 1).open([quote])[0]
        except (ModelError, BudgetExceeded, OSError) as exc:
            aborted = failure_requires_abort(ledger.events[before:], config)
            row.update(status="failed", failure_type=type(exc).__name__, abort=aborted)
            failures.append({**backend.context, "type": type(exc).__name__})
        append(destination / "readouts.jsonl", row)
        append(destination / "events.jsonl", {**backend.context, "trace": ledger.events[before:]})
        print(f"reader v5 {number}/{len(design['jobs'])}: {row['status']}; ${ledger.spent_usd_upper:.8f}", flush=True)
        if aborted:
            break
    write_new(destination / "summary.json", {"status": "aborted" if aborted else "completed_with_failures" if failures else "complete",
              "actual_calls": sum(e.get("llm_calls", 0) for e in ledger.events),
              "cost_usd_upper": ledger.spent_usd_upper, "failures": failures,
              "semantic_audit": "pending", "ready_for_H1": False})
    write_new(destination / "run-lock.json", {p.name: sha256(p) for p in sorted(destination.iterdir()) if p.is_file()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run"))
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--key-prompt", action="store_true")
    args = parser.parse_args()
    prepare(args.out) if args.action == "prepare" else run(args.out, args.key_prompt)
