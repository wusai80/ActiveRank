from copy import deepcopy
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

from activeprobe.backend import PROMPTS
from activeprobe.reader_policy_v5 import CONSTRAINTS, reader_payload
from activeprobe.utility_quality_v5 import score_item, compare_profiles
from scripts.utility_p0_reader_v5 import LabelFirstBackend, run
from scripts.utility_p0_run_readouts import LoggedBackend


ANSWER = "The increase was about 30 percentage points. The printed combined shares differ by 23 points."


def item(credit=.5, materiality="material"):
    return {"item_id": "example", "reference_status": "scorable", "reason": "Source-grounded example.",
            "units": [{"unit_id": "gap", "credit": credit,
                       "error_tags": ["scope_loss"] if credit < 1 else [],
                       "defect_ids": ["missing-market"] if credit < 1 else [],
                       "reason": "Japan scope omitted." if credit < 1 else "Required unit satisfied."}],
            "extra_claims": [] if materiality is None else [{
                "defect_id": "wrong-chart-calculation", "answer_excerpt": "The printed combined shares differ by 23 points.",
                "source_ids": ["image2"], "source_basis": "Printed combined shares are 59% and 83%; 83-59=24 pp.",
                "materiality": materiality, "reason": "Different error from market qualifier in required unit."}]}


def score(value):
    return score_item(value, ["gap"], ["text11", "image2"], ANSWER)


class QualityV5Tests(unittest.TestCase):
    def test_partial_score_no_longer_hides_independent_error(self):
        self.assertEqual(score(item(.5, None))["Q"], .5)
        self.assertEqual(score(item(.5))["Q"], .25)
        self.assertEqual(score(item(1))["Q"], .5)
        self.assertEqual(score(item(1, None))["Q"], 1)

    def test_zero_score_still_exposes_materiality_disagreement(self):
        first, second = score(item(0)), score(item(0, "immaterial"))
        comparison = compare_profiles(first, second)
        self.assertTrue(comparison["numeric_agreement"])
        self.assertFalse(comparison["profile_agreement"])
        self.assertTrue(comparison["requires_adjudication"])

    def test_unresolved_claim_and_reference_never_receive_quality(self):
        pending = score(item(.5, "unresolved"))
        self.assertEqual(pending["base"], .5)
        self.assertIsNone(pending["Q"])
        self.assertTrue(compare_profiles(pending, pending)["requires_adjudication"])
        value = item(); value.update(reference_status="reference_uncertain", units=None, extra_claims=None)
        self.assertIsNone(score(value)["Q"])
        value["extra_claims"] = []
        with self.assertRaises(ValueError): score(value)

    def test_double_charge_and_duplicate_extra_records_rejected(self):
        value = item(); value["extra_claims"][0]["defect_id"] = "missing-market"
        with self.assertRaises(ValueError): score(value)
        value = item(); value["extra_claims"] *= 2
        with self.assertRaises(ValueError): score(value)

    def test_extra_error_requires_actual_span_known_source_and_reason(self):
        for key, value in [("answer_excerpt", "fabricated quotation"), ("source_ids", ["image99"]),
                           ("source_basis", ""), ("reason", " "), ("materiality", True)]:
            with self.subTest(key=key):
                annotation = item(); annotation["extra_claims"][0][key] = value
                with self.assertRaises(ValueError): score(annotation)

    def test_invalid_credits_and_inconsistent_defects_rejected(self):
        for value in [True, float("nan"), float("inf"), -.5, .25, "0.5"]:
            annotation = item(); annotation["units"][0]["credit"] = value
            with self.subTest(value=value), self.assertRaises(ValueError): score(annotation)
        for credit, defects in [(.5, []), (1, ["spurious"])]:
            annotation = item(credit); annotation["units"][0]["defect_ids"] = defects
            with self.assertRaises(ValueError): score(annotation)

    def test_complete_unit_coverage_and_monotonic_penalty(self):
        annotation = item(); annotation["units"] = []
        with self.assertRaises(ValueError): score(annotation)
        annotation = item(); annotation["units"] *= 2
        with self.assertRaises(ValueError): score(annotation)
        for credit in [0, .5, 1]:
            self.assertLessEqual(score(item(credit))["Q"], score(item(credit, None))["Q"])
        self.assertEqual(score(item(.5, "immaterial"))["Q"], .5)

    def test_multiple_extra_errors_do_not_compound_and_inputs_unchanged(self):
        annotation = item(); original = deepcopy(annotation)
        score(annotation); self.assertEqual(annotation, original)
        second = deepcopy(annotation["extra_claims"][0]); second["defect_id"] = "another-error"
        second["answer_excerpt"] = "The increase was about 30 percentage points."
        annotation["extra_claims"].append(second)
        self.assertEqual(score(annotation)["Q"], .25)

    def test_different_defect_names_do_not_force_disagreement(self):
        a, b = item(), item(); b["extra_claims"][0]["defect_id"] = "reviewer-b-id"
        self.assertFalse(compare_profiles(score(a), score(b))["requires_adjudication"])


class ReaderV5Tests(unittest.TestCase):
    def setUp(self):
        self.payload = {"question": "What changed?", "evidence": [{"quote_id": "image2", "image_number": 1}]}

    def test_rejects_accidental_reference_leakage_and_preserves_payload(self):
        for field in ["criterion", "gold", "reading_constraints", "observations"]:
            with self.assertRaises(ValueError): reader_payload({**self.payload, field: "forbidden"})
        result = reader_payload(self.payload)
        result["evidence"][0]["quote_id"] = "changed"
        result["reading_constraints"]["version"] = "changed"
        self.assertEqual(self.payload["evidence"][0]["quote_id"], "image2")
        self.assertEqual(CONSTRAINTS["version"], "label-first-v5-candidate")

    def test_adapter_passes_policy_to_logged_transport_without_global_changes(self):
        original = deepcopy(PROMPTS)
        backend = object.__new__(LabelFirstBackend)
        with patch.object(LoggedBackend, "call", return_value={}) as call:
            backend.call("inspect", self.payload, [])
            self.assertEqual(call.call_args.args[1], reader_payload(self.payload))
        for stage in ["answer", "plan", "full_inspect"]:
            with self.assertRaises(ValueError): backend.call(stage, self.payload)
        self.assertEqual(PROMPTS, original)

    def test_missing_frozen_inputs_prevents_credentials_or_api(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch("scripts.utility_p0_reader_v5.load_credentials") as credentials:
                with self.assertRaises(FileNotFoundError): run(Path(directory))
                credentials.assert_not_called()


if __name__ == "__main__":
    unittest.main()
