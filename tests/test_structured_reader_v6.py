from copy import deepcopy
import unittest
from unittest.mock import patch

from activeprobe.backend import PROMPTS
from activeprobe.structured_reader_v6 import SCHEMA, PROMPT, validate_and_render
from scripts.utility_p0_reader_v6 import StructuredBackend
from scripts.utility_p0_run_readouts import LoggedBackend


def fact(fid, value, series="A", period=None):
    return {"id": fid, "value": value, "unit": "%", "qualifier": "exact", "series": series,
            "period": period, "scope": "combined activity", "components": ["driving", "stops"], "basis": "printed",
            "locator": {"kind": "bracket", "start": "baseline", "end": "stops", "covers": ["driving", "stops"]}}


def reading():
    return {"schema": SCHEMA, "quote_id": "image1", "status": "readable", "subject": "Stacked chart",
            "facts": [fact("f1", 42), fact("f2", 71, "B")],
            "differences": [{"id": "d1", "minuend": "f2", "subtrahend": "f1"}], "limitations": []}


def render(value):
    return validate_and_render(value, "image1")


class StructuredReaderTests(unittest.TestCase):
    def test_regression_wrong_bracket_endpoint_rejected(self):
        r = reading(); r["facts"][0]["locator"]["end"] = "driving"
        with self.assertRaisesRegex(ValueError, "endpoint"): render(r)

    def test_coverage_disagreement_and_segment_order_rejected(self):
        for covers in [["driving"], ["stops", "driving"], ["driving", "driving"]]:
            r = reading(); r["facts"][0]["locator"]["covers"] = covers
            with self.assertRaises(ValueError): render(r)

    def test_computed_difference_is_exact_and_not_model_supplied(self):
        r = reading(); original = deepcopy(r)
        output = render(r)
        self.assertEqual(output["computations"][0]["value"], 29)
        self.assertEqual(output["computations"][0]["unit"], "percentage points")
        self.assertIn("bracket baseline→stops", output["observation"]["content"])
        self.assertFalse(output["visual_truth_verified"])
        self.assertEqual(r, original)
        r["differences"][0]["value"] = 28
        with self.assertRaises(ValueError): render(r)

    def test_decimal_difference_and_missing_unit_preserved(self):
        r = reading(); r["facts"][0]["value"] = 10.04; r["facts"][1]["value"] = 9.61
        self.assertEqual(render(r)["computations"][0]["value"], -.43)
        for f in r["facts"]: f["unit"] = None
        self.assertIsNone(render(r)["computations"][0]["unit"])
        self.assertIn("unit not printed", render(r)["observation"]["content"])

    def test_mixed_scope_scale_and_components_rejected(self):
        for field, value in [("unit", "fraction"), ("scope", "driving only"), ("components", ["driving"])]:
            r = reading(); r["facts"][1][field] = value
            if field == "components":
                r["facts"][1]["locator"].update(covers=value, end="driving")
            with self.assertRaisesRegex(ValueError, "mixes"): render(r)

    def test_preserve_qualifiers_but_no_false_exact_arithmetic(self):
        for qualifier in ["approximately", "over", "at_most", "unspecified"]:
            r = reading(); r["facts"][0]["qualifier"] = qualifier
            with self.assertRaises(ValueError): render(r)
            r["differences"] = []
            self.assertIn(qualifier, render(r)["observation"]["content"])

    def test_no_estimate_replacement_duplicate_quantities_or_fake_operands(self):
        r = reading(); r["facts"][0]["basis"] = "visual_estimate"
        with self.assertRaises(ValueError): render(r)
        r = reading(); f = deepcopy(r["facts"][0]); f["id"] = "f3"; f["value"] = 40; r["facts"].append(f)
        with self.assertRaisesRegex(ValueError, "conflicting"): render(r)
        r = reading(); r["differences"][0]["subtrahend"] = "invented"
        with self.assertRaisesRegex(ValueError, "operand"): render(r)

    def test_numeric_boolean_nonfinite_and_calculation_overflow_rejected(self):
        for value in [True, float("nan"), float("inf"), {}, []]:
            r = reading(); r["facts"][0]["value"] = value
            with self.assertRaises(ValueError): render(r)
        r = reading(); r["facts"][0]["value"] = -1e308; r["facts"][1]["value"] = 1e308
        with self.assertRaises(ValueError): render(r)

    def test_text_facts_and_irrelevant_image_remain_usable(self):
        r = reading(); r["facts"] = []; r["differences"] = []; r["limitations"] = ["Requested securities information absent."]
        self.assertIn("readable", render(r)["observation"]["content"])
        f = fact("name", "A person", "Chair"); f.update(unit=None, components=[], scope="signature row")
        f["locator"] = {"kind": "cell", "start": None, "end": None, "covers": []}
        r["facts"] = [f]
        self.assertIn("A person", render(r)["observation"]["content"])
        r["status"] = "unreadable"
        with self.assertRaises(ValueError): render(r)

    def test_wrong_id_unbounded_output_and_freeform_summary_rejected(self):
        r = reading(); r["quote_id"] = "image9"
        with self.assertRaises(ValueError): render(r)
        r = reading(); r["summary"] = "Brackets stop elsewhere."
        with self.assertRaises(ValueError): render(r)
        r = reading(); r["differences"] = []
        r["facts"] = [fact("f"+str(i), i, "series"+str(i)+"x"*125) for i in range(16)]
        with self.assertRaisesRegex(ValueError, "2000"): render(r)

    def test_comparing_two_changing_dimensions_rejected(self):
        r = reading(); r["facts"][0]["period"] = "2020"; r["facts"][1]["period"] = "2021"
        with self.assertRaisesRegex(ValueError, "series OR period"): render(r)

    def test_prompt_override_restores_even_on_transport_failure(self):
        backend = object.__new__(StructuredBackend)
        payload = {"question": "Change?", "evidence": [{"quote_id": "image1", "image_number": 1}]}
        original = deepcopy(PROMPTS)
        def fail(*args):
            self.assertEqual(PROMPTS["inspect"], PROMPT)
            raise RuntimeError("synthetic")
        with patch.object(LoggedBackend, "call", side_effect=fail):
            with self.assertRaises(RuntimeError): backend.call("inspect", payload, [])
        self.assertEqual(PROMPTS, original)
        with self.assertRaises(ValueError): backend.call("answer", payload)
        with self.assertRaises(ValueError): backend.call("inspect", {**payload, "criterion": "gold"})


if __name__ == "__main__":
    unittest.main()
