#!/usr/bin/env python3
"""Freeze/run 12 exposed images with structured reading, no semantic retries."""
import argparse
import base64
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from activeprobe.backend import PROMPTS, ModelError
from activeprobe.budget import Ledger, BudgetExceeded
from activeprobe.config import load_credentials
from activeprobe.data import sha256
from activeprobe.structured_reader_v6 import PROMPT, validate_and_render
from activeprobe.utility_measurement import write_new
from scripts.utility_p0_reader_v5 import CASES as PRIOR_CASES
from scripts.utility_p0_run_readouts import LoggedBackend, append, verify_lock, failure_requires_abort

OUT = ROOT / "outputs/utility-p0-structured-reader-v6"
PREPARED = ROOT / "outputs/utility-p0-readouts-prepared-v1"
CASES = PRIOR_CASES + [
    (654, "image1", "Chair of the Board is Mark D. McLaughlin; date November 3, 2021. Match same row; do not substitute CEO or another director."),
    (558, "image6", "Future of work FY2021: approximately 19000 completed digital/technology/leadership/problem-solving education/training; over 9750 Indigenous and 6187 female; 313 institutions aligned courses to business needs; 1559 found paid employment after training. Preserve approx/over; exclude adjacent themes; do not sum overlapping groups."),
    (522, "image2", "Printed 2013 orange=19, 2014 blue=25; arrow +30%. Unit/subject of bars absent from crop: no invented hours. Preserve printed growth annotation; 25-19=6 if computed, not substitute 31.6% for printed +30%."),
    (377, "image5", "SG&A as percent of net sales: 2019=10.04%, 2020=10.01%, 2021=9.61%; difference -0.43 percentage points if computed. Dollar scale not printed; no invented millions."),
    (1562, "image6", "Total operational GHG: 2019=15.9, 2020=15.9, 2021=16.2; adjusted discontinued-operations row is 15.5/15.9/16.2, not the same series. Total emissions scale/unit not printed in crop; do not borrow intensity unit. Energy consumption and Board actions absent locally."),
    (864, "image8", "Gross profit margin 2018=55.8%, 2019=55.7%, 2020=56.0%; computed +0.2 percentage points if included. No operating-margin substitution. Table has no causal explanation; cannot invent acquisition/mix drivers."),
]


class StructuredBackend(LoggedBackend):
    def call(self, stage, payload, media=None):
        if stage != "inspect" or set(payload) != {"question", "evidence"}:
            raise ValueError("only raw single-image inspect payload is allowed")
        if len(payload["evidence"]) != 1 or set(payload["evidence"][0]) != {"quote_id", "image_number"}:
            raise ValueError("single image metadata only; no reference fields")
        previous = PROMPTS["inspect"]
        try:
            PROMPTS["inspect"] = PROMPT
            return super().call(stage, payload, media)
        finally:
            PROMPTS["inspect"] = previous


def load(path):
    return json.loads(path.read_text())


def prepare(out):
    verify_lock(PREPARED, "readout-lock.json")
    pool = {(r["q_id"], r["quote_id"]): r for r in load(PREPARED / "image_jobs.json")}
    manifests = [(p, load(p)) for p in sorted((ROOT / "data/mmdocrag").glob("*.manifest.json"))]
    asset_path = ROOT / "outputs/utility-p0-assets-v2/images.manifest.json"
    asset_manifest = load(asset_path)
    if asset_manifest["fetch_source_sha256"] != sha256(ROOT / "scripts/utility_p0_assets.py"):
        raise ValueError("asset downloader provenance changed")
    # This pinned downloader names the public dataset in its source. The old
    # manifest omitted the dataset field; do not modify that sealed artifact.
    manifests.append((asset_path, {**asset_manifest, "dataset": "MMDocIR/MMDocRAG"}))
    prior = []
    for name in ("utility-p0-compact-reader-v1", "utility-p0-compact-reader-completed-v1"):
        p = ROOT / "outputs" / name / "requests.jsonl"
        if p.exists():
            prior.extend(json.loads(x) for x in p.read_text().splitlines())
    jobs = []; provenance = []
    for number, (qid, quote, criterion) in enumerate(CASES):
        old = pool[qid, quote]
        image = old["image"]
        assert sha256(ROOT / "data/mmdocrag" / image["path"]) == image["sha256"]
        matches = [{"manifest": str(p.relative_to(ROOT)), "dataset": d["dataset"], "revision": d["revision"]}
                   for p, d in manifests if d.get("dataset") == "MMDocIR/MMDocRAG"
                   and any(f["path"] == image["path"] and f["sha256"] == image["sha256"] for f in d["files"])]
        if not matches:
            raise ValueError("missing public dataset provenance")
        requests = [r["request_id"] for r in prior if (r.get("q_id"), r.get("quote_id")) == (qid, quote) and r.get("attempted_http")]
        if not requests:
            raise ValueError("case is not previously exposed to reader")
        jobs.append({"q_id": qid, "quote_id": quote, "group": "fixed_regression" if number < 6 else "broader_exposed",
                     "image": image, "payload": old["payload"], "criterion": criterion})
        provenance.append({"q_id": qid, "quote_id": quote, "image": image, "matches": matches, "prior_request_ids": requests})
    config = load(ROOT / "configs/deepseek-flash.json")
    config["max_output_tokens"] = 4096
    out.mkdir(parents=True, exist_ok=False)
    names = [str(p.relative_to(ROOT)) for p in sorted((ROOT / "activeprobe").glob("*.py"))]
    names += ["scripts/utility_p0_reader_v6.py", "scripts/utility_p0_reader_v5.py", "scripts/utility_p0_run_readouts.py",
              "docs/utility-p0-structured-protocol-v6.md", "tests/test_structured_reader_v6.py"]
    hashes = {}
    for name in names:
        dest = out / "snapshot" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, dest)
        hashes[name] = sha256(dest)
    write_new(out / "design.json", {"schema": "structured-reader-diagnostic-v6", "created_utc": datetime.now(timezone.utc).isoformat(),
              "jobs": jobs, "source_hashes": hashes, "prompt": PROMPT, "planned_calls": 12, "max_run_usd": .10,
              "retries": 0, "hard_rendered_character_limit": 2000, "source_jobs_sha256": sha256(PREPARED / "image_jobs.json"),
              "gate": "all12 pass schema/consistency/length AND predeclared source-semantic criteria; report groups separately",
              "scope": "exposed coordinator-selected calibration, not blinded independent evaluation or H1",
              "policy_change": "structured facts; no geometric estimates; optional exact differences computed locally",
              "failure_policy": "retain invalid/incomplete readings; no automatic repair, filtering, rerun or fallback",
              "not_generated": ["answers", "revisions", "utility_predictions", "independent_quality_scores"]})
    write_new(out / "config.json", config)
    write_new(out / "data-provenance.json", {"destination": config["base_url"], "images": provenance,
              "asset_downloader": "scripts/utility_p0_assets.py", "asset_downloader_sha256": asset_manifest["fetch_source_sha256"]})
    write_new(out / "preparation-lock.json", {p.name: sha256(p) for p in sorted(out.iterdir()) if p.is_file()})
    print("Prepared 12 cases; 6 fixed regression + 6 broader exposed images; no API calls.")


def run(out, prompt=False):
    verify_lock(out, "preparation-lock.json")
    design, config = load(out / "design.json"), load(out / "config.json")
    def check():
        for name, h in design["source_hashes"].items():
            if sha256(ROOT / name) != h:
                raise ValueError("frozen source changed")
        for job in design["jobs"]:
            if sha256(ROOT / "data/mmdocrag" / job["image"]["path"]) != job["image"]["sha256"]:
                raise ValueError("frozen image changed")
    check()
    destination = out / "run"
    if destination.exists():
        raise FileExistsError("refuse rerun/overwrite")
    keys = load_credentials(config, prompt=prompt, roles=("reader",))
    destination.mkdir()
    ledger = Ledger(design["max_run_usd"])
    backend = StructuredBackend(config, keys, ledger, destination)
    write_new(destination / "manifest.json", {"started_utc": datetime.now(timezone.utc).isoformat(),
              "preparation_lock_sha256": sha256(out / "preparation-lock.json")})
    failures = []; aborted = False; passed = 0
    for number, job in enumerate(design["jobs"], 1):
        check()
        backend.context = {"q_id": job["q_id"], "quote_id": job["quote_id"]}
        before = len(ledger.events)
        row = {**backend.context, "status": "ok", "structured": None, "rendered": None}
        try:
            backend.preflight("inspect")
            data = (ROOT / "data/mmdocrag" / job["image"]["path"]).read_bytes()
            media = [{"type": "text", "text": f"Evidence {job['quote_id']}:"},
                     {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(data).decode(), "detail": "original"}}]
            row["structured"] = backend.call("inspect", job["payload"], media)
            row["rendered"] = validate_and_render(row["structured"], job["quote_id"])
            passed += 1
        except (ModelError, BudgetExceeded, OSError, ValueError) as exc:
            aborted = failure_requires_abort(ledger.events[before:], config)
            row.update(status="validation_failed" if isinstance(exc, ValueError) else "request_failed", error_type=type(exc).__name__)
            if isinstance(exc, ValueError):
                row["validation_error"] = str(exc)
            failures.append({**backend.context, "status": row["status"]})
        append(destination / "readouts.jsonl", row)
        append(destination / "events.jsonl", {**backend.context, "trace": ledger.events[before:]})
        print(f"structured {number}/12: {row['status']}; ${ledger.spent_usd_upper:.8f}", flush=True)
        if aborted:
            break
    write_new(destination / "summary.json", {"status": "aborted" if aborted else "complete_with_failures" if failures else "complete",
              "actual_calls": sum(e.get("llm_calls", 0) for e in ledger.events), "internal_check_pass_count": passed,
              "failures": failures, "cost_usd_upper": ledger.spent_usd_upper,
              "semantic_audit": "pending", "ready_for_H1": False})
    write_new(destination / "run-lock.json", {p.name: sha256(p) for p in sorted(destination.iterdir()) if p.is_file()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run"))
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--key-prompt", action="store_true")
    args = parser.parse_args()
    prepare(args.out) if args.action == "prepare" else run(args.out, args.key_prompt)
