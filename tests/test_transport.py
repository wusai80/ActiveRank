import io
import json
from pathlib import Path
import unittest
from activeprobe.backend import APIBackend, ModelError
from activeprobe.budget import Ledger


class FakeOpener:
    def __init__(self, result):
        self.result, self.requests = result, []

    def open(self, request, timeout):
        self.requests.append(request)
        if isinstance(self.result, Exception):
            raise self.result
        return io.BytesIO(json.dumps(self.result).encode())


class TransportTests(unittest.TestCase):
    def backend(self, result):
        config = json.loads(Path("configs/deepseek-flash.json").read_text())
        backend = APIBackend(config, "test-placeholder", Ledger(.1))
        backend.opener = FakeOpener(result)
        return backend

    def response(self, content='{"slots":["regional growth"]}'):
        return {"choices": [{"finish_reason": "stop", "message": {"content": content}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20, "prompt_cache_hit_tokens": 40},
                "model": "verified-returned-model", "id": "fake-request"}

    def test_usage_and_cache_cost(self):
        backend = self.backend(self.response())
        self.assertEqual(backend.call("plan", {"question": "growth?"})["slots"], ["regional growth"])
        self.assertAlmostEqual(backend.ledger.spent_usd_upper, (60 * .3 + 40 * .006 + 20 * 1.2) / 1e6)
        self.assertNotIn("test-placeholder", json.dumps(backend.ledger.events))
        payload = json.loads(backend.opener.requests[0].data)
        self.assertEqual(payload["thinking"], {"type": "disabled"})

    def test_invalid_json_still_charged(self):
        backend = self.backend(self.response(""))
        with self.assertRaises(ModelError):
            backend.call("plan", {"question": "growth?"})
        self.assertGreater(backend.ledger.spent_usd_upper, 0)
        self.assertEqual(len(backend.ledger.events), 1)

    def test_failure_and_missing_usage_charge_reserved_ceiling(self):
        for response in (OSError("secret should not appear"), {"choices": []}):
            backend = self.backend(response)
            with self.assertRaises(ModelError) as caught:
                backend.call("plan", {"question": "growth?"})
            self.assertNotIn("secret", str(caught.exception))
            self.assertEqual(backend.ledger.spent_usd_upper, backend.max_cost("plan"))
            self.assertEqual(len(backend.opener.requests), 1)

    def test_oversized_input_never_sent(self):
        backend = self.backend(self.response())
        with self.assertRaises(ModelError):
            backend.call("plan", {"question": "x" * 70000})
        self.assertEqual(backend.opener.requests, [])
        self.assertEqual(backend.ledger.spent_usd_upper, 0)

    def test_usage_bound_violation_aborts(self):
        response = self.response()
        response["usage"]["prompt_tokens"] = 100000
        backend = self.backend(response)
        with self.assertRaises(ModelError):
            backend.call("plan", {"question": "growth?"})
        self.assertGreater(backend.ledger.spent_usd_upper, 0)


if __name__ == "__main__":
    unittest.main()
