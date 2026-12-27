import json
from pathlib import Path
import unittest

from scripts.utility_p0_run_readouts import failure_requires_abort


class ReadoutFailureTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads((Path(__file__).resolve().parents[1] / "configs/deepseek-flash.json").read_text())
        self.event = {"llm_calls": 1, "role": "reader", "accounting": "usage_at_configured_rate_ceiling",
                      "input_tokens": 200, "input_token_bound": 1000, "output_tokens": 100}

    def test_known_billed_schema_failure_can_continue(self):
        self.assertFalse(failure_requires_abort([{"stage": "open"}, self.event], self.config))

    def test_unknown_billing_and_no_attempt_abort(self):
        self.assertTrue(failure_requires_abort([], self.config))
        self.assertTrue(failure_requires_abort([{**self.event, "accounting": "unknown_reserved_ceiling"}], self.config))

    def test_token_bound_violation_aborts_even_when_error_label_was_replaced(self):
        self.assertTrue(failure_requires_abort([{**self.event, "input_tokens": 1001, "error": "ModelError"}], self.config))
        self.assertTrue(failure_requires_abort([{**self.event, "output_tokens": 9000}], self.config))


if __name__ == "__main__":
    unittest.main()
