#!/usr/bin/env python3
"""Prepare, execute and independently review a frozen cross-modal pilot."""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import shutil
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from activeprobe.backend import APIBackend, PROMPTS, SYSTEM_PREFIX, ModelError
from activeprobe.budget import Ledger, BudgetExceeded
from activeprobe.config import load_credentials
from activeprobe.data import sha256
from activeprobe.crossmodal_v7 import ACTIONS, UTILITY_PROMPT, RELEVANCE_PROMPT, prepare_choices, ordinary_choices, predictor_payload, validate_scores, choose, validate_review
from activeprobe.utility_measurement import write_new, check_answer, REVISION_PROMPT
from scripts.utility_p0_run_readouts import verify_lock, append, failure_requires_abort

OUT = ROOT / "outputs/crossmodal-pilot-v7"


def read(path): return json.loads(path.read_text())
def lines(path): return [json.loads(s) for s in path.read_text().splitlines()]


class Backend(APIBackend):
    def __init__(self, config, keys, ledger, out):
        super().__init__(config, keys, ledger, required_roles=("planner", "answer"))
        self.out = out

    def invoke(self, kind, payload, context):
        if kind not in ("initial", "utility", "relevance", "revision"):
            raise ValueError("unknown run stage")
        stage = "plan" if kind in ("utility", "relevance") else "answer"
        prompt = {"initial": PROMPTS["answer"], "utility": UTILITY_PROMPT,
                  "relevance": RELEVANCE_PROMPT, "revision": REVISION_PROMPT}[kind]
        previous = PROMPTS[stage]; before = len(self.ledger.events)
        try:
            PROMPTS[stage] = prompt
            return super().call(stage, payload)
        finally:
            PROMPTS[stage] = previous
            trace = self.ledger.events[before:]
            append(self.out / "requests.jsonl", {**context, "kind": kind, "system": SYSTEM_PREFIX + prompt, "payload": payload,
                   "request_id": next((e.get("request_id") for e in trace if e.get("llm_calls")), None)})
            append(self.out / "events.jsonl", {**context, "kind": kind, "trace": trace})


def prepare():
    data = read(ROOT / "experiments/crossmodal-v7/source-inputs.json")
    OUT.mkdir(parents=True, exist_ok=False)
    states = []; refs = []; choices = {}
    for r in data:
        states.append({k: r[k] for k in ("q_id", "question", "observations", "candidates")})
        choices[str(r["q_id"])] = prepare_choices(r)
        refs.append({k: r[k] for k in ("reference_id", "question", "sources", "required_units", "source_answer_short_preserved")})
        for s in r["sources"]:
            if s["modality"] == "image" and sha256(ROOT / "data/mmdocrag" / s["path"]) != s["sha256"]:
                raise ValueError("source pixels changed")
    write_new(OUT / "states-without-answers.json", states)
    write_new(OUT / "references.json", refs)
    write_new(OUT / "choices.json", choices)
    config = read(ROOT / "configs/deepseek-flash.json"); config["max_output_tokens"] = 2048
    write_new(OUT / "config.json", config)
    design = {"schema": "crossmodal-pilot-v7", "created_utc": datetime.now(timezone.utc).isoformat(),
              "groups": {str(r["q_id"]): r["group"] for r in data}, "reference_ids": {str(r["q_id"]): r["reference_id"] for r in data},
              "primary_actions": list(ACTIONS), "diagnostic_actions": ["T1", "I1", "ALT"], "repeats": 2,
              "primary_methods": ["bm25_fusion", "fixed_quota", "state_diversity", "relevance", "utility"],
              "planned_calls": {"initial": 6, "prediction": 12, "revision": 84, "total": 102}, "max_run_usd": .20,
              "within_modality": "BM25 k1=1.2 b=.75; ranks immutable; ties quote_id lexical",
              "pool": "Coordinator-curated exposed diagnostic pools, 2 text+2 images each; not a full-corpus retrieval benchmark",
              "representation": "Original text plus coordinator-verified image transcriptions, all methods equal; no raw-pixel advantage tested",
              "prediction_lock": "All 12 prediction outputs and 6 A0 must lock before any revision",
              "primary_difference": "per-judge mean Q(utility allocation)-Q(each ordinary baseline and same-model relevance), mixed group and same-modality group separately",
              "complementarity": "Q(TI)-max(Q(T1),Q(I1)); interaction Q(TI)-Q(T1)-Q(I1)+Q(control)",
              "ordinary_rank_failure": "q864 top text is operating-profit distractor; ALT=T2+I1 diagnoses missed complement, never enters primary choice",
              "quality": "mean required-unit credits times0.5 if independent material extra error, else1; report base and full profiles too",
              "inference": "Descriptive pilot only, no H1 pass/significance/power claim; no choosing best baseline after observing output",
              "failure_policy": "no retries; initial/prediction failure stops revisions; failed revision retained and zero in policy result; uncertain references remain null",
              "source_selection_note": "Public dataset question/gold-modality metadata were inspected; cases restricted to previously exposed sample union. No unexposed-confirmation claim.",
              "next_step_permission": "User authorized proceeding from successful step1 to step2 without waiting"}
    write_new(OUT / "design.json", design)
    jobs = []
    for s in states:
        for repeat in range(2):
            for action in ("CONTROL", *ACTIONS, "T1", "I1", "ALT"):
                ids = [] if action == "CONTROL" else choices[str(s["q_id"])]["actions"][action]
                jobs.append({"job_id": f"q{s['q_id']}_{action}_r{repeat}", "q_id": s["q_id"], "action": action, "repeat": repeat, "added_ids": ids})
    random.Random(2026111207).shuffle(jobs)
    write_new(OUT / "jobs.json", jobs)
    (OUT / "RUBRIC.md").write_text((ROOT / "docs/crossmodal-v7-rubric.md").read_text())
    for tag in "ab":
        folder = OUT / "reviews" / tag; folder.mkdir(parents=True)
        for name in ("references.json", "RUBRIC.md"):
            shutil.copyfile(OUT / name, folder / name)
        for r in refs:
            for source in r["sources"]:
                if source["modality"] == "image":
                    dest = folder / source["path"]; dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(ROOT / "data/mmdocrag" / source["path"], dest)
        write_new(folder / "reference-check-template.json", {"completed": False, "reviewer_model_label": None,
                  "references": [{"reference_id": r["reference_id"], "status": "pending", "units_acceptable": None,
                                  "reason": None, "images_inspected": []} for r in refs], "rubric_issues": []})
        write_new(folder / "reference-input-lock.json", {str(p.relative_to(folder)): sha256(p) for p in sorted(folder.rglob('*')) if p.is_file()})
    files = [str(p.relative_to(ROOT)) for p in sorted((ROOT / "activeprobe").glob('*.py'))]
    files += ["scripts/crossmodal_v7.py", "scripts/utility_p0_run_readouts.py", "experiments/crossmodal-v7/source-inputs.json",
              "docs/crossmodal-v7-protocol.md", "docs/crossmodal-v7-rubric.md", "tests/test_crossmodal_v7.py"]
    hashes = {}
    for name in files:
        dest = OUT / "snapshot" / name; dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, dest); hashes[name] = sha256(dest)
    write_new(OUT / "code-lock.json", hashes)
    write_new(OUT / "preparation-lock.json", {p.name: sha256(p) for p in sorted(OUT.iterdir()) if p.is_file()})
    print("Prepared 6 cases / 102 capped calls; independent reference review required before run.")


def check_sources():
    verify_lock(OUT, "preparation-lock.json")
    for name, h in read(OUT / "code-lock.json").items():
        if sha256(ROOT / name) != h: raise ValueError("frozen code changed: " + name)


def step1():
    check_sources(); refs = read(OUT / "references.json")
    for tag in "ab":
        folder = OUT / "reviews" / tag; verify_lock(folder, "reference-input-lock.json")
        result = read(folder / "reference-check.json")
        if result.get("completed") is not True: raise ValueError("reference review pending")
        if len(result["references"]) != len(refs) or {r["reference_id"] for r in result["references"]} != {r["reference_id"] for r in refs}:
            raise ValueError("reference coverage mismatch")
        for r in result["references"]:
            if r["status"] != "scorable" or r["units_acceptable"] is not True:
                raise ValueError("step1 source/criteria gate failed")
        write_new(folder / "reference-before-answers-lock.json", {"reference-check.json": sha256(folder / "reference-check.json")})
    write_new(OUT / "step1-pass.json", {"passed": True, "checked_utc": datetime.now(timezone.utc).isoformat(),
              "reference_review_hashes": {t: sha256(OUT / "reviews" / t / "reference-check.json") for t in "ab"},
              "scope": "permits descriptive pilot, not H1 confirmation or independent visual ability claim"})
    print("Step1 passed; step2 may proceed under user authorization.")


def revision_payload(state, ids):
    by_id = {c["quote_id"]: c for c in state["candidates"]}
    return {"question": state["question"], "observations": state["observations"], "initial_answer": state["initial_answer"],
            "additional_evidence": [{"quote_id": i, "content": by_id[i]["content"]} for i in ids]}


def run(prompt=False):
    check_sources(); gate = read(OUT / "step1-pass.json")
    if gate["passed"] is not True: raise ValueError("step1 not passed")
    for tag in "ab":
        verify_lock(OUT / "reviews" / tag, "reference-before-answers-lock.json")
        if sha256(OUT / "reviews" / tag / "reference-check.json") != gate["reference_review_hashes"][tag]:
            raise ValueError("reference review changed")
    run_dir = OUT / "run"
    if run_dir.exists(): raise FileExistsError("refuse overwrite or adaptive retry")
    config = read(OUT / "config.json"); design = read(OUT / "design.json")
    keys = load_credentials(config, prompt=prompt, roles=("planner", "answer"))
    run_dir.mkdir(); ledger = Ledger(design["max_run_usd"]); backend = Backend(config, keys, ledger, run_dir)
    states = read(OUT / "states-without-answers.json"); choices = read(OUT / "choices.json")
    write_new(run_dir / "manifest.json", {"started_utc": datetime.now(timezone.utc).isoformat(),
              "preparation_lock_sha256": sha256(OUT / "preparation-lock.json"), "step1_sha256": sha256(OUT / "step1-pass.json")})
    predictions = []; ordinary = {}; failure = None; valid_revisions = 0
    try:
        for s in states:
            check_sources()
            answer = backend.invoke("initial", {"question": s["question"], "observations": s["observations"]}, {"q_id": s["q_id"]})
            check_answer(answer, [o["quote_id"] for o in s["observations"]]); s["initial_answer"] = answer
            append(run_dir / "initial-answers.jsonl", {"q_id": s["q_id"], "answer": answer})
        write_new(run_dir / "states.json", states)
        for s in states:
            p = choices[str(s["q_id"])]; ordinary[str(s["q_id"])] = ordinary_choices(s, p)
            for method in ("utility", "relevance"):
                check_sources()
                output = backend.invoke(method, predictor_payload(s, p), {"q_id": s["q_id"]})
                scores = validate_scores(output, method)
                item = {"q_id": s["q_id"], "method": method, "scores": scores, "choice": choose(scores)}
                append(run_dir / "predictions.jsonl", item); predictions.append(item)
        write_new(run_dir / "ordinary-choices.json", ordinary)
        write_new(run_dir / "prediction-lock.json", {name: sha256(run_dir / name) for name in
                  ("states.json", "initial-answers.jsonl", "predictions.jsonl", "ordinary-choices.json", "requests.jsonl", "events.jsonl")})
        # Request/event logs keep appending; their prediction-prefix hashes are
        # checked by reconstructing the first18 requests in final verification.
        print("All 12 predictions locked before revisions.", flush=True)
        by_q = {s["q_id"]: s for s in states}
        for number, job in enumerate(read(OUT / "jobs.json"), 1):
            check_sources(); state = by_q[job["q_id"]]; before = len(ledger.events)
            result = {**job, "status": "ok", "answer": None}
            try:
                answer = backend.invoke("revision", revision_payload(state, job["added_ids"]), job)
                check_answer(answer, [o["quote_id"] for o in state["observations"]] + job["added_ids"])
                result["answer"] = answer; valid_revisions += 1
            except (ModelError, BudgetExceeded, OSError, ValueError) as exc:
                result.update(status="failed", error_type=type(exc).__name__)
                if failure_requires_abort(ledger.events[before:], config): failure = type(exc).__name__
            append(run_dir / "responses.jsonl", result)
            print(f"revision {number}/84 {result['status']}; ${ledger.spent_usd_upper:.6f}", flush=True)
            if failure: break
    except (ModelError, BudgetExceeded, OSError, ValueError) as exc:
        failure = type(exc).__name__
    complete = failure is None and valid_revisions == 84
    write_new(run_dir / "summary.json", {"status": "complete" if complete else "incomplete", "failure": failure,
              "initial_count": sum("initial_answer" in s for s in states), "prediction_count": len(predictions),
              "valid_revisions": valid_revisions, "actual_calls": sum(e.get("llm_calls", 0) for e in ledger.events),
              "cost_usd_upper": ledger.spent_usd_upper, "independent_scoring": "pending", "H1_confirmed": False})
    write_new(run_dir / "run-lock.json", {p.name: sha256(p) for p in sorted(run_dir.iterdir()) if p.is_file()})


def packet():
    check_sources(); verify_lock(OUT / "run", "run-lock.json")
    run_dir = OUT / "run"; states = {s["q_id"]: s for s in read(run_dir / "states.json")}
    design = read(OUT / "design.json"); rows = []
    for q, s in states.items():
        rows.append(({"reference_id": design["reference_ids"][str(q)], "question": s["question"], "available_observations": s["observations"],
                      "answer": s["initial_answer"]}, {"q_id": q, "kind": "initial", "action": None, "repeat": None}))
    for r in lines(run_dir / "responses.jsonl"):
        if r["status"] != "ok": continue
        s = states[r["q_id"]]; payload = revision_payload(s, r["added_ids"])
        rows.append(({"reference_id": design["reference_ids"][str(r["q_id"])], "question": s["question"],
                      "available_observations": payload["observations"] + payload["additional_evidence"], "answer": r["answer"]},
                     {"q_id": r["q_id"], "kind": "revision", "action": r["action"], "repeat": r["repeat"]}))
    random.Random(2026111208).shuffle(rows); answers = []; private = []
    for i, (a, b) in enumerate(rows, 1):
        iid = f"item_{i:03d}"; answers.append({"item_id": iid, **a}); private.append({"item_id": iid, **b})
    dest = OUT / "judging"; dest.mkdir()
    write_new(dest / "answers.json", answers); write_new(dest / "private-assignments.json", private)
    write_new(dest / "packet-lock.json", {p.name: sha256(p) for p in dest.iterdir() if p.is_file()})
    refs = {r["reference_id"]: r for r in read(OUT / "references.json")}
    for tag in "ab":
        folder = OUT / "reviews" / tag
        verify_lock(folder, "reference-input-lock.json"); verify_lock(folder, "reference-before-answers-lock.json")
        shutil.copyfile(dest / "answers.json", folder / "answers.json")
        write_new(folder / "answer-release-lock.json", {name: sha256(folder / name) for name in
                  ("answers.json", "references.json", "RUBRIC.md", "reference-check.json", "reference-before-answers-lock.json")})
        template = {"schema": "crossmodal-v7-quality", "reviewer_identity": {"kind": "model", "id": f"cursor-crossmodal-{tag}", "service": "Cursor desktop", "model": "REPLACE_WITH_UI_MODEL_LABEL"},
                    "completed": False, "reference_first_attested": False, "source_packet_sha256": sha256(folder / "answer-release-lock.json"),
                    "items": [{"item_id": a["item_id"], "reference_status": "pending", "units": [{"unit_id": u["unit_id"], "credit": None,
                               "error_tags": [], "reason": None} for u in refs[a["reference_id"]]["required_units"]], "extraneous_material_error": None, "reason": None} for a in answers], "rubric_issues": []}
        write_new(folder / "grade-template.json", template)
    print("Released", len(answers), "masked answers; method labels and predictions withheld.")


def analyze():
    check_sources(); verify_lock(OUT / "judging", "packet-lock.json"); verify_lock(OUT / "run", "run-lock.json")
    answers = read(OUT / "judging/answers.json"); assignments = read(OUT / "judging/private-assignments.json")
    refs = read(OUT / "references.json"); design = read(OUT / "design.json")
    model_choices = {(str(r["q_id"]), r["method"]): r["choice"] for r in lines(OUT / "run/predictions.jsonl")}
    ordinary = read(OUT / "run/ordinary-choices.json")
    reviews = {}; keys = []
    for tag in "ab":
        folder = OUT / "reviews" / tag
        for name in ("reference-input-lock.json", "reference-before-answers-lock.json", "answer-release-lock.json"):
            verify_lock(folder, name)
        if (folder / "answers.json").read_bytes() != (OUT / "judging/answers.json").read_bytes(): raise ValueError("packets differ")
        key, scores, bases, profiles = validate_review(read(folder / "grades.json"), answers, refs, sha256(folder / "answer-release-lock.json"))
        keys.append(key); reviews[tag] = {"scores": scores, "bases": bases, "profiles": profiles}
    if keys[0] == keys[1]: raise ValueError("same reviewer model")
    agreement = []; per_judge = {}
    for a in answers:
        iid = a["item_id"]; x, y = reviews['a'], reviews['b']
        agreement.append({"item_id": iid, "Q_a": x['scores'][iid], "Q_b": y['scores'][iid],
                          "profile_agreement": x['profiles'][iid] == y['profiles'][iid]})
    for tag, reviewed in reviews.items():
        cases = []
        for q, group in design["groups"].items():
            branch = {}
            for a in ("CONTROL", *ACTIONS, "T1", "I1", "ALT"):
                ids = [r['item_id'] for r in assignments if str(r['q_id']) == q and r['kind'] == 'revision' and r['action'] == a]
                values = [reviewed['scores'][i] for i in ids]
                # Missing generation is a zero only in a fully scorable question;
                # unresolved reference stays null, never silently imputed.
                if any(v is None for v in values): value = None
                else: value = sum(values) / design['repeats']
                branch[a] = {'Q': value, 'values': values, 'successful_repeats': len(values)}
            control = branch['CONTROL']['Q']; policies = {}
            for method in design['primary_methods']:
                selected = model_choices[q, method] if method in ('utility','relevance') else ordinary[q][method]['choice']
                quality = branch[selected]['Q']
                policies[method] = {'choice': selected, 'Q': quality, 'gain_over_control': None if quality is None or control is None else quality-control}
            ti,t1,i1 = (branch[a]['Q'] for a in ('TI','T1','I1'))
            cases.append({'q_id': int(q), 'group': group, 'branches': branch, 'policies': policies,
                          'joint_above_best_single': None if any(v is None for v in (ti,t1,i1)) else ti-max(t1,i1),
                          'interaction': None if any(v is None for v in (ti,t1,i1,control)) else ti-t1-i1+control})
        groups = {}
        for group in ('mixed','same_modality','all'):
            selected = [c for c in cases if group == 'all' or c['group'] == group]; contrasts = {}
            for method in design['primary_methods']:
                if method == 'utility': continue
                differences = [None if c['policies']['utility']['Q'] is None or c['policies'][method]['Q'] is None else
                               c['policies']['utility']['Q']-c['policies'][method]['Q'] for c in selected]
                contrasts[method] = {'paired_differences': differences,
                                     'mean_difference': None if any(x is None for x in differences) else statistics.mean(differences)}
            groups[group] = {'cases': len(selected), 'utility_minus_comparator': contrasts}
        per_judge[tag] = {'cases': cases, 'groups': groups}
    write_new(OUT / 'analysis.json', {'schema':'crossmodal-v7-descriptive-analysis','reviewer_identities':keys,
              'item_count':len(agreement),'profile_agreement_count':sum(r['profile_agreement'] for r in agreement),
              'agreement':agreement,'per_judge':per_judge,'final_labels_adjudicated':False,'H1_confirmed':False,
              'raw_visual_advantage_tested':False,'small_curated_exposed_pilot_only':True})
    print('Analysis saved; no confirmatory conclusion or averaged judge truth created.')


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('prepare','step1','run','packet','analyze'));p.add_argument('--key-prompt',action='store_true');a=p.parse_args()
    run(a.key_prompt) if a.action=='run' else globals()[a.action]()
