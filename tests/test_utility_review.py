from copy import deepcopy
import unittest
from activeprobe.utility_review import compare_reviews, review_template


class ExternalReviewTests(unittest.TestCase):
    def review(self, name):
        result = review_template(["case1", "case2"], "packet-hash")
        result.update(reviewer_identity={"kind": "human", "id": name}, independent_from_predictor=True,
                      reference_first_attested=True, completed=True)
        for case in result["cases"]:
            case.update(reference_status="scorable", answer_status="scorable",
                        dimensions={"facts": 1, "completion": 1, "units_scope": 1, "support": 1}, reason="Fixture only")
        return result

    def compare(self, a, b): return compare_reviews(a, b, ["case1", "case2"], "packet-hash")

    def test_pending_template_cannot_become_a_real_score(self):
        with self.assertRaises(ValueError): self.compare(review_template(["case1", "case2"], "packet-hash"), self.review("b"))

    def test_wrong_packet_missing_cases_and_uncertain_scores_rejected(self):
        for mode in ("hash", "missing", "uncertain"):
            a = self.review("a")
            if mode == "hash": a["source_packet_sha256"] = "wrong"
            elif mode == "missing": a["cases"].pop()
            else: a["cases"][0]["reference_status"] = "reference_uncertain"
            with self.assertRaises(ValueError): self.compare(a, self.review("b"))

    def test_self_judging_and_duplicate_model_runs_rejected(self):
        a, b = self.review("a"), self.review("b")
        a["reviewer_identity"] = {"kind": "model", "id": "run1", "service": "fixture", "model": "deepseek-flash"}
        with self.assertRaises(ValueError): self.compare(a, b)
        a["reviewer_identity"]["model"] = "other-model"
        b["reviewer_identity"] = {**a["reviewer_identity"], "id": "run2"}
        with self.assertRaises(ValueError): self.compare(a, b)

    def test_matching_scores_are_not_automatically_ground_truth(self):
        result = self.compare(self.review("a"), self.review("b"))
        self.assertEqual(result["adjudication_count"], 0)
        self.assertEqual(result["score_mean_absolute_difference"], 0)
        self.assertFalse(result["truth_validated"])
        self.assertFalse(result["ready_for_H1"])
        self.assertTrue(all(c["final_quality"] is None for c in result["cases"]))

    def test_disagreement_and_reference_uncertainty_stay_visible(self):
        a, b = self.review("a"), self.review("b")
        b["cases"][0]["dimensions"]["completion"] = 0.5
        b["cases"][1].update(reference_status="reference_uncertain", answer_status="reference_uncertain", dimensions=None)
        result = self.compare(a, b)
        self.assertEqual(result["mutually_scorable_count"], 1)
        self.assertEqual(result["adjudication_count"], 2)
        self.assertEqual(result["reference_status_disagreements"], 1)
        self.assertAlmostEqual(result["score_mean_absolute_difference"], 0.15)


if __name__ == "__main__": unittest.main()
