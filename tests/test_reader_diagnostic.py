import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from activeprobe.backend import APIBackend, MockBackend, ModelError
from activeprobe.budget import Ledger, BudgetExceeded
from activeprobe.config import load_credentials, role_config
from activeprobe.data import parse_record
from activeprobe.diagnostic import prepare_sample, run_gold_diagnostic, execute_sample
from activeprobe.eval import summarize, paired_bootstrap
from test_transport import FakeOpener


FIXTURE = Path("tests/fixtures/synthetic.jsonl")


def mixed_config():
    config = json.loads(Path("configs/deepseek-flash.json").read_text())
    for role in ("reader", "answer"):
        config[role].update(base_url="https://vision.example.test/v1", api_key_env="VISION_API_KEY",
                            model="vision-test", request_options={}, image_detail="high", image_token_bound=4096,
                            output_token_parameter="max_completion_tokens", temperature=None,
                            max_input_tokens=12000, max_output_tokens=1000,
                            input_usd_per_million=2.0, cached_input_usd_per_million=1.0,
                            output_usd_per_million=10.0)
    return config


class RoleRoutingTests(unittest.TestCase):
    def response(self):
        return {"choices": [{"finish_reason": "stop", "message": {"content": '{}'}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20, "prompt_cache_hit_tokens": 40}}

    def test_role_endpoint_key_options_and_cost_are_independent(self):
        backend = APIBackend(mixed_config(), {"DEEPSEEK_API_KEY": "planner-placeholder",
                                              "VISION_API_KEY": "vision-placeholder"}, Ledger(1))
        backend.opener = FakeOpener(self.response())
        backend.call("plan", {"question": "Q"})
        media = [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA==", "detail": "original"}}]
        backend.call("inspect", {"question": "Q"}, media)
        plan, read = backend.opener.requests
        self.assertEqual(plan.full_url, "https://api.deepseek.com/chat/completions")
        self.assertEqual(read.full_url, "https://vision.example.test/v1/chat/completions")
        self.assertEqual(plan.get_header("Authorization"), "Bearer planner-placeholder")
        self.assertEqual(read.get_header("Authorization"), "Bearer vision-placeholder")
        body = json.loads(read.data)
        self.assertNotIn("thinking", body)
        self.assertNotIn("temperature", body)
        self.assertNotIn("max_tokens", body)
        self.assertEqual(body["max_completion_tokens"], 1000)
        self.assertEqual(body["messages"][1]["content"][1]["image_url"]["detail"], "high")
        self.assertEqual(media[0]["image_url"]["detail"], "original")
        self.assertAlmostEqual(backend.ledger.events[1]["cost_usd_upper"], (60 * 2 + 40 * 1 + 20 * 10) / 1e6)
        self.assertAlmostEqual(backend.max_cost("answer"), .034)
        self.assertNotIn("placeholder", json.dumps(backend.ledger.events))

    def test_answer_reservation_uses_answer_provider(self):
        backend = APIBackend(mixed_config(), {"DEEPSEEK_API_KEY": "p", "VISION_API_KEY": "v"}, Ledger(.06))
        with self.assertRaises(BudgetExceeded):
            backend.preflight("inspect")  # reader .034 + answer .034 > .06

    def test_cross_endpoint_cannot_inherit_a_key_or_vision_assumptions(self):
        for field in ("api_key_env", "image_token_bound", "request_options", "image_detail"):
            config = mixed_config()
            del config["reader"][field]
            with self.assertRaises(ValueError):
                role_config(config, "reader")

    def test_diagnostic_does_not_require_or_allow_planner(self):
        config = mixed_config()
        with patch.dict("os.environ", {"VISION_API_KEY": "v"}, clear=True):
            keys = load_credentials(config, roles=("reader", "answer"))
        self.assertEqual(keys, {"VISION_API_KEY": "v"})
        backend = APIBackend(config, keys, Ledger(1), required_roles=("reader", "answer"))
        with self.assertRaises(ModelError):
            backend.preflight("plan")


class DiagnosticTests(unittest.TestCase):
    def test_only_gold_raw_evidence_and_no_reference_are_sent(self):
        raw = json.loads(FIXTURE.read_text().splitlines()[0])
        raw["answer_short"] = "PRIVATE_REFERENCE_SENTINEL"
        example, target = parse_record(raw)
        class Spy(MockBackend):
            def __init__(self):
                super().__init__(Ledger(1))
                self.requests = []

            def call(self, stage, payload, media=None):
                self.requests.append((stage, copy.deepcopy(payload)))
                return super().call(stage, payload, media)
        backend = Spy()
        result = run_gold_diagnostic(example, target, backend, Path("."))
        self.assertEqual(result["status"], "ok")
        self.assertEqual(set(result["opened_ids"]), set(target.gold_quotes))
        self.assertEqual([x[0] for x in backend.requests], ["inspect", "answer"])
        serialized = json.dumps(backend.requests)
        self.assertNotIn("PRIVATE_REFERENCE_SENTINEL", serialized)
        self.assertNotIn("gold_quotes", serialized)
        self.assertNotIn("text6", serialized)
        with self.assertRaises(ValueError):
            summarize([result])
        with self.assertRaises(ValueError):
            paired_bootstrap([result], [result])

    def test_sample_is_fixed_unchanged_and_deterministic(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = prepare_sample(FIXTURE, root / "a", size=2, exclude=(0,))
            second = prepare_sample(FIXTURE, root / "b", size=2, exclude=(0,))
            self.assertEqual(first["items"], second["items"])
            original = set(FIXTURE.read_text().splitlines())
            self.assertTrue(set((root / "a/sample.jsonl").read_text().splitlines()) <= original)
            self.assertNotIn(0, [r["q_id"] for r in first["items"]])
            summary = execute_sample(root / "a", Path("unused"), root / "run", root, backend_name="mock")
            self.assertEqual(summary["n_ok"], 2)
            self.assertEqual(summary["quality_status"], "unreviewed")
            with (root / "a/sample.jsonl").open("a") as stream:
                stream.write("\n")
            with self.assertRaises(ValueError):
                execute_sample(root / "a", Path("unused"), root / "run2", root, backend_name="mock")


if __name__ == "__main__":
    unittest.main()
