from copy import deepcopy
import unittest
from unittest.mock import patch

from scripts.utility_p0_compact_reader import CONSTRAINTS, CompactBackend, compact_payload
from scripts.utility_p0_run_readouts import LoggedBackend
from activeprobe.backend import PROMPTS


class CompactReaderTests(unittest.TestCase):
    def setUp(self):
        self.payload = {"question": "Change from2018to2020?", "evidence": [{"quote_id": "image1", "image_number": 1}]}

    def test_does_not_mutate_shared_payload_or_global_prompt(self):
        original = deepcopy(self.payload)
        prompt = PROMPTS["inspect"]
        result = compact_payload(self.payload)
        result["evidence"][0]["quote_id"] = "changed"
        result["reading_constraints"]["target_characters"] = 999
        self.assertEqual(self.payload, original)
        self.assertEqual(PROMPTS["inspect"], prompt)
        self.assertEqual(CONSTRAINTS["target_characters"], 1200)
        self.assertEqual(CONSTRAINTS["hard_max_characters"], 2000)

    def test_rejects_labels_and_unexpected_input(self):
        for key in ("answer_short", "observations", "reading_constraints"):
            with self.assertRaises(ValueError): compact_payload({**self.payload, key: "forbidden"})

    def test_logs_actual_augmented_request_and_prohibits_answering(self):
        instance = object.__new__(CompactBackend)
        with patch.object(LoggedBackend, "call", return_value={}) as call:
            instance.call("inspect", self.payload, [])
            sent = call.call_args.args[1]
            self.assertEqual(sent["reading_constraints"], CONSTRAINTS)
            self.assertEqual(sent["evidence"], self.payload["evidence"])
        with self.assertRaises(ValueError): instance.call("answer", {}, [])


if __name__ == "__main__": unittest.main()
