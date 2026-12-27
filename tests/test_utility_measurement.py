"""P0 measurement invariants, including counterfactual/no-addition separation."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from activeprobe.utility_measurement import (
    branch_requests, export_review, lock_predictions, make_judge_packet,
    predictor_payload, quality, score_review, summarize, validate_responses,
)


def fixture():
    return {"q_id": -1, "question": "What was the increase in customers?", "answerer": "synthetic",
            "observations": [{"quote_id": "text1", "content": "2020: 10; 2021: 12."}],
            "candidates": [{"quote_id": "text2", "content": "Units are thousands of customers."},
                           {"quote_id": "text3", "content": "The office walls are blue."}],
            "initial_answer": {"answer": "Increase of 2; scale unknown.", "citations": ["text1"]}}


class UtilityMeasurementTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "run"
        self.state = fixture()
        self.predictions = {"utility": {"text2": 0.8, "text3": -0.2},
                            "ordinary": {"text2": 0.1, "text3": 0.2}}
        lock_predictions(self.root, self.state, self.predictions, repeats=2)

    def responses(self):
        return [{"request_id": r["request_id"], "status": "ok",
                 "answer": {"answer": "Synthetic answer", "citations": ["text1"]}}
                for r in branch_requests(self.root)]

    def grades(self, responses):
        packet, mapping = make_judge_packet(self.root, responses)
        requests = {r["request_id"]: r for r in branch_requests(self.root)}
        grades = []
        for item in packet:
            candidate = requests[mapping[item["item_id"]]]["candidate_id"]
            value = 1 if candidate == "text2" else 0.5 if candidate is None else 0
            grades.append({"item_id": item["item_id"], "status": "scorable",
                           "dimensions": dict.fromkeys(("facts", "completion", "units_scope", "support"), value),
                           "reason": "Synthetic fixture; no scientific inference."})
        return mapping, grades

    def test_rejects_labels_at_both_schema_boundaries(self):
        for state in [dict(self.state, gold_quotes=["text2"]), deepcopy(self.state)]:
            if "gold_quotes" not in state:
                state["candidates"][0]["answer_short"] = "leak"
            with self.assertRaises(ValueError):
                predictor_payload(state)

    def test_predictor_copy_cannot_mutate_common_state(self):
        payload = predictor_payload(self.state)
        payload["observations"][0]["content"] = "changed"
        self.assertNotEqual(payload["observations"], self.state["observations"])

    def test_requires_lock_before_branch_generation(self):
        with self.assertRaises(FileNotFoundError):
            branch_requests(Path(self.tmp.name) / "not_locked")

    def test_hash_checks_and_overwrite_refusal(self):
        with self.assertRaises(FileExistsError):
            lock_predictions(self.root, self.state, self.predictions)
        (self.root / "predictions.json").write_text("{}")
        with self.assertRaises(ValueError):
            branch_requests(self.root)

    def test_disjoint_branch_contexts_and_identical_controls(self):
        requests = branch_requests(self.root)
        self.assertEqual(len(requests), 6)
        self.assertEqual(len({r["request_id"] for r in requests}), 6)
        self.assertEqual(len({r["system"] for r in requests}), 1)
        self.assertEqual(sum(r["candidate_id"] is None for r in requests), 2)
        for request in requests:
            payload = request["payload"]
            self.assertEqual(payload["initial_answer"], self.state["initial_answer"])
            self.assertEqual(payload["observations"], self.state["observations"])
            self.assertEqual(len(payload["additional_evidence"]), int(request["candidate_id"] is not None))
            self.assertNotIn("candidates", payload)
        requests[0]["payload"]["initial_answer"]["answer"] = "mutation"
        self.assertNotEqual(requests[0]["payload"], branch_requests(self.root)[0]["payload"])

    def test_response_cross_branch_citation_is_rejected(self):
        responses = self.responses()
        requests = branch_requests(self.root)
        i = next(i for i, r in enumerate(requests) if r["candidate_id"] is None)
        responses[i]["answer"]["citations"] = ["text2"]
        with self.assertRaises(ValueError):
            validate_responses(requests, responses)

    def test_missing_duplicate_and_unknown_accounting_rejected(self):
        responses = self.responses()
        requests = branch_requests(self.root)
        for bad in [responses[:-1], [responses[0]] * len(responses),
                    [{"request_id": responses[0]["request_id"], "status": "failed", "error_code": "timeout"}] + responses[1:]]:
            with self.assertRaises(ValueError):
                validate_responses(requests, bad)

    def test_incomplete_nonfinite_predictions_rejected(self):
        for scores in [{"text2": 1}, {"text2": float("nan"), "text3": 0}]:
            with self.assertRaises(ValueError):
                lock_predictions(Path(self.tmp.name) / "bad", self.state, {"x": scores})

    def test_actual_gain_subtracts_no_addition_revision(self):
        responses = self.responses()
        assignments, grades = self.grades(responses)
        result = summarize(self.root, responses, assignments, grades)
        self.assertEqual(result["no_addition_quality"], 0.5)
        self.assertEqual(result["candidate_utilities"], {"text2": 0.5, "text3": -0.5})
        self.assertEqual(result["method_utilities"]["utility"]["utility"], 0.5)
        self.assertEqual(result["method_utilities"]["ordinary"]["utility"], -0.5)
        self.assertFalse(result["independent_judge_verified"])

    def test_failed_branch_is_zero_not_dropped(self):
        responses = self.responses()
        requests = branch_requests(self.root)
        i = next(i for i, r in enumerate(requests) if r["candidate_id"] == "text2")
        responses[i] = {"request_id": responses[i]["request_id"], "status": "failed", "error_code": "schema"}
        assignments, grades = self.grades(responses)
        result = summarize(self.root, responses, assignments, grades)
        self.assertEqual(result["failure_count"], 1)
        self.assertEqual(result["candidate_utilities"]["text2"], 0)

    def test_uncertainty_invalidates_question_without_selective_dropping(self):
        responses = self.responses()
        assignments, grades = self.grades(responses)
        grades[0].update(status="reference_uncertain", dimensions=None)
        result = summarize(self.root, responses, assignments, grades)
        self.assertEqual(result["status"], "reference_uncertain")
        self.assertIsNone(result["method_utilities"])
        with self.assertRaises(ValueError):
            summarize(self.root, responses, assignments, grades[:-1])

    def test_review_packet_masks_methods_and_locks_before_summary(self):
        responses = self.responses()
        packet = export_review(self.root, responses)
        for item in packet:
            self.assertEqual(set(item), {"item_id", "question", "evidence", "answer"})
        _, grades = self.grades(responses)
        score_review(self.root, grades)
        self.assertTrue((self.root / "review/judgment-lock.json").exists())
        with self.assertRaises(FileExistsError):
            score_review(self.root, grades)

    def test_review_assignment_tamper_detected(self):
        responses = self.responses()
        export_review(self.root, responses)
        _, grades = self.grades(responses)
        path = self.root / "review/private-assignments.json"
        mapping = json.loads(path.read_text())
        keys = list(mapping)
        mapping[keys[0]], mapping[keys[1]] = mapping[keys[1]], mapping[keys[0]]
        path.write_text(json.dumps(mapping))
        with self.assertRaises(ValueError):
            score_review(self.root, grades)

    def test_rubric_handles_units_abstention_and_invalid_scores(self):
        judgment = {"item_id": "a", "status": "scorable", "reason": "fixture",
                    "dimensions": {"facts": 1, "completion": 1, "units_scope": 0, "support": 1}}
        self.assertEqual(quality(judgment), 0.5)
        judgment["dimensions"]["completion"] = 0
        self.assertEqual(quality(judgment), 0)
        judgment["dimensions"]["facts"] = True
        with self.assertRaises(ValueError):
            quality(judgment)


if __name__ == "__main__":
    unittest.main()
