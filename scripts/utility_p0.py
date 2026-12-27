#!/usr/bin/env python3
"""Prepare exposed-material calibration or run a synthetic offline measurement."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import random
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from activeprobe.data import image_path, parse_record, sha256
from activeprobe.index import CheapIndex
from activeprobe.utility_measurement import (
    branch_requests, digest, export_review, lock_predictions, score_review, write_new,
)


def read_json(relative):
    return json.loads((ROOT / relative).read_text())


def prepare(out):
    old_path = "outputs/probe-exploration-sample-v1/sample.manifest.json"
    validation_path = "outputs/validation-locked-v1/protocol.json"
    review_path = "outputs/validation-answer-review-v1/review-protocol.json"
    notes_path = "outputs/validation-answer-review-v1/reference-notes-before-answers.json"
    old, validation = read_json(old_path), read_json(validation_path)
    exposed = set(old["q_ids"]) | set(old["excluded_previously_inspected_q_ids"]) | set(validation["q_ids"])
    review = read_json(review_path)
    review_ids = review["q_ids"]
    if len(exposed) != 46 or len(review_ids) != 8 or not set(review_ids) <= exposed:
        raise ValueError("exposure registry changed; revise the preparation protocol")
    # Purposeful calibration: retain all 8 known reference edge cases, then 4 random extras.
    # Not a representative or confirmatory sample; never filter new questions by gold.
    seed = 20261111
    selected = review_ids + random.Random(seed).sample(sorted(exposed - set(review_ids)), 4)
    dataset = ROOT / "data/mmdocrag/dev_20.jsonl"
    examples, targets, documents, invalid = {}, {}, {}, []
    with dataset.open() as stream:
        for line in stream:
            raw = json.loads(line)
            try:
                example, target = parse_record(raw)
            except ValueError:
                invalid.append(raw["q_id"])
                continue
            if example.q_id in examples or not raw.get("doc_name"):
                raise ValueError("duplicate q_id or missing document identity")
            examples[example.q_id], targets[example.q_id] = example, target
            documents[example.q_id] = raw["doc_name"]
    if not exposed <= set(examples):
        raise ValueError("exposed question missing from valid dataset")
    exposed_docs = {documents[q] for q in exposed}
    eligible = sorted(q for q in examples if documents[q] not in exposed_docs)
    notes = read_json(notes_path)["cases"]
    if len(notes) != len(review_ids):
        raise ValueError("reference notes do not align with old review protocol")
    reference_notes = {}
    for position, (qid, note) in enumerate(zip(review_ids, notes), 1):
        if note["case_id"] != "case_%02d" % position:
            raise ValueError("unexpected old reference case order")
        reference_notes[qid] = note
    online, references, inventory = [], [], []
    for qid in selected:
        example = examples[qid]
        online.append(asdict(example))  # Only label-free Example fields cross this boundary.
        initial = CheapIndex(example, seed=45, mode="lexical").find([example.question], top_r=1)[0]["quote_id"]
        images = []
        for candidate in example.candidates:
            if candidate.modality == "image":
                path = image_path(ROOT / "data/mmdocrag", candidate.img_path)
                images.append({"quote_id": candidate.quote_id, "path": candidate.img_path,
                               "present": path.is_file(), "sha256": sha256(path) if path.is_file() else None})
        inventory.append({"q_id": qid, "doc_name": documents[qid], "candidate_count": len(example.candidates),
                          "initial_id": initial, "initial_rule": "lexical top1; clue96; seed45; question only",
                          "images": images, "shared_readouts": "not_generated",
                          "initial_answer": "not_generated"})
        references.append({"q_id": qid, "target": asdict(targets[qid]),
                           "prior_reference_note": reference_notes.get(qid),
                           "scope": "inherited diagnostic notes, not independent adjudication",
                           "adjudication_status": "pending_full_candidate_context_review"})
    repeats = 3
    n = len(selected)
    candidates = sum(len(examples[q].candidates) for q in selected)
    # One initial answer plus R*(remaining candidates + no-addition control).
    answer_calls = n + repeats * candidates
    counts = {"reader_one_item_per_call": candidates, "initial_answers": n,
              "revision_answers": repeats * candidates, "all_answer_calls": answer_calls,
              "two_model_predictors_one_call_each_per_question": 2 * n,
              "judge_one_call_per_answer_including_initial": answer_calls}
    config = read_json("configs/deepseek-flash.json")
    ceilings = {}
    for role in ("reader", "answer", "planner"):
        ceilings[role] = (config["max_input_tokens"] * config[role]["input_usd_per_million"]
                          + config["max_output_tokens"] * config[role]["output_usd_per_million"]) / 1e6
    events = {}
    for name in ("outputs/validation-run-v1/trace.jsonl", "outputs/validation-run-v1/prefixes.jsonl"):
        for line in (ROOT / name).read_text().splitlines():
            for event in json.loads(line)["trace"]:
                if event.get("request_id") and event.get("accounting") == "usage_at_configured_rate_ceiling":
                    events[event["request_id"]] = event
    historical = {}
    for role in ("reader", "answer", "planner"):
        costs = [e["cost_usd_upper"] for e in events.values() if e.get("role") == role]
        historical[role] = {"physical_requests": len(costs), "mean_old_request_cost": statistics.mean(costs)}
    estimated = candidates * historical["reader"]["mean_old_request_cost"] + answer_calls * historical["answer"]["mean_old_request_cost"] + 2 * n * historical["planner"]["mean_old_request_cost"]
    partial_cap = candidates * ceilings["reader"] + answer_calls * ceilings["answer"] + 2 * n * ceilings["planner"]
    budget = {"status": "planning_only_not_a_run_budget", "repeats": repeats, "counts": counts,
              "old_config_per_call_token_ceiling_usd": ceilings,
              "partial_ceiling_excluding_judge_and_system_usd": partial_cap,
              "historical_usage_scenario_excluding_judge_and_system_usd": estimated,
              "historical_request_statistics": historical,
              "judge_cost": None, "full_cost_ceiling": None,
              "limitations": "Old config rates, not newly verified prices. Old batched readers and answer prompts differ; historical extrapolation is not a forecast or safe cap. Future input may exceed token limits. Independent judge, system overhead and retry policy unresolved; no paid run authorized by this artifact."}
    manifest = {"stage": "P0_preparation", "seed": seed, "sample_rule": "all 8 previously reviewed reference cases + 4 seed-sampled remaining exposed questions",
                "q_ids": selected, "all_exposed_q_ids": sorted(exposed),
                "exposed_document_names": sorted(exposed_docs), "invalid_q_ids": invalid,
                "eligible_new_dev_questions_after_document_exclusion": len(eligible),
                "eligible_new_dev_documents": len({documents[q] for q in eligible}),
                "new_confirmatory_sample_selected": False, "research_result": False,
                "dataset_sha256": sha256(dataset), "new_api_calls": 0,
                "source_sha256": {p: sha256(ROOT / p) for p in (old_path, validation_path, review_path, notes_path)},
                "online_boundary": "online-examples.json only; evaluation/ is never a predictor or answerer input"}
    out.mkdir(parents=True, exist_ok=False)
    (out / "evaluation").mkdir()
    write_new(out / "manifest.json", manifest)
    write_new(out / "online-examples.json", online)
    write_new(out / "evidence-inventory.json", inventory)
    write_new(out / "evaluation/reference-calibration.json", references)
    write_new(out / "budget-scenarios.json", budget)
    files = [p for p in out.rglob("*.json")]
    write_new(out / "preparation-lock.json", {str(p.relative_to(out)): sha256(p) for p in files})
    return {"selected_q_ids": selected, "candidate_count": candidates,
            "local_images": sum(i["present"] for row in inventory for i in row["images"]),
            "missing_images": sum(not i["present"] for row in inventory for i in row["images"]),
            "eligible_dev_questions": len(eligible), "eligible_dev_documents": manifest["eligible_new_dev_documents"],
            "calls": counts, "partial_cost_scenario": estimated, "partial_token_ceiling": partial_cap}


def smoke(out):
    state = {"q_id": -1, "question": "How much did the customer count increase?", "answerer": "synthetic_fixture",
             "observations": [{"quote_id": "text1", "content": "2020: 10; 2021: 12."}],
             "candidates": [{"quote_id": "text2", "content": "Counts are in thousands of customers."},
                            {"quote_id": "text3", "content": "A different company reports a decrease."}],
             "initial_answer": {"answer": "Increase of 2; scale unknown.", "citations": ["text1"]}}
    predictions = {"synthetic_utility": {"text2": 0.5, "text3": -0.5},
                   "synthetic_relevance": {"text2": 0.1, "text3": 0.9}}
    lock_predictions(out, state, predictions)
    requests = branch_requests(out)
    write_new(out / "branch-requests.json", requests)
    responses = []
    for request in requests:
        candidate = request["candidate_id"]
        answer = {None: "Increase of 2; scale unknown.", "text2": "Increase of 2,000 customers.",
                  "text3": "The customer count decreased."}[candidate]
        responses.append({"request_id": request["request_id"], "status": "ok",
                          "answer": {"answer": answer, "citations": ["text1"] + ([candidate] if candidate else [])}})
    packet = export_review(out, responses)
    grades = []
    for item in packet:
        # Deliberately manufactured engineering labels; NOT model judgments or results.
        text = item["answer"]["answer"]
        value = 1 if "2,000" in text else 0 if "decreased" in text else 0.5
        grades.append({"item_id": item["item_id"], "status": "scorable",
                       "dimensions": dict.fromkeys(("facts", "completion", "units_scope", "support"), value),
                       "reason": "Synthetic predetermined grade to test arithmetic; not a real assessment."})
    result = score_review(out, grades)
    write_new(out / "provenance.json", {"synthetic": True, "api_calls": 0, "research_evidence": False,
                                        "predictions_and_grades": "handcrafted fixtures"})
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "smoke"))
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps((prepare if args.action == "prepare" else smoke)(args.out), indent=2))
