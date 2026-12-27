import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

spec = importlib.util.spec_from_file_location("compare_readers", Path("scripts/compare_readers.py"))
comparison = importlib.util.module_from_spec(spec)
spec.loader.exec_module(comparison)


class ReaderComparisonTests(unittest.TestCase):
    def create_run(self, root, name, model="test-reader", failed=False):
        directory = root / name
        directory.mkdir()
        config = json.loads(Path("configs/deepseek-flash.json").read_text())
        config["reader"]["model"] = config["answer"]["model"] = model
        config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
        manifest = {"kind": comparison.KIND, "config": config, "config_sha256": config_hash,
                    "source_sha256": "source", "sample_manifest_sha256": "manifest",
                    "disabled_stages": ["plan", "find", "select", "update"],
                    "sample": {"sample_sha256": "sample", "items": [{"q_id": 1, "group": "text_only", "gold_count": 1}]}}
        row = {"kind": comparison.KIND, "not_a_selector_benchmark": True, "q_id": 1,
               "group": "text_only", "status": "error" if failed else "ok", "error": "test error" if failed else None,
               "answer": "" if failed else "A", "observations": [], "opened_ids": ["text1"],
               "cost_usd_upper": .01, "latency_ms": 1000, "trace": [{"stage": "inspect"}],
               "config_sha256": config_hash, "source_sha256": "source", "sample_sha256": "sample"}
        review = [{"q_id": 1, "question": "Q", "reference_answer": "A", "gold_quotes": ["text1"], "model_answer": row["answer"]}]
        (directory / "manifest.json").write_text(json.dumps(manifest))
        (directory / "diagnostic.jsonl").write_text(json.dumps(row) + "\n")
        (directory / "review.json").write_text(json.dumps(review))
        return directory

    def test_pending_packet_does_not_invent_candidate_or_quality(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            left = self.create_run(root, "a")
            result = comparison.generate(left, root / "out")
            self.assertEqual(result["status"], "awaiting_candidate")
            self.assertIsNone(result["candidate"])
            self.assertIsNone(result["pairs"][0]["candidate"])
            self.assertEqual(result["pairs"][0]["review_verdict"], "unreviewed")

    def test_cross_model_pairing_keeps_failed_attempts(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            a = self.create_run(root, "a")
            b = self.create_run(root, "b", "other-reader", failed=True)
            result = comparison.generate(a, root / "out", b)
            self.assertEqual(result["comparison_type"], "cross_model")
            self.assertEqual(result["execution_summary"]["candidate"]["n"], 1)
            self.assertEqual(result["execution_summary"]["candidate"]["n_ok"], 0)
            self.assertEqual(result["execution_summary"]["candidate"]["cost_usd_upper"], .01)

    def test_source_mismatch_and_repeated_run_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            a, b = self.create_run(root, "a"), self.create_run(root, "b")
            with self.assertRaises(ValueError):
                comparison.generate(a, root / "same", a)
            p = b / "manifest.json"
            manifest = json.loads(p.read_text())
            manifest["source_sha256"] = "changed"
            p.write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):
                comparison.generate(a, root / "mismatch", b)

    def test_incomplete_or_tampered_evidence_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            a = self.create_run(root, "a")
            p = a / "diagnostic.jsonl"
            row = json.loads(p.read_text())
            row["opened_ids"] = ["text99"]
            p.write_text(json.dumps(row) + "\n")
            with self.assertRaises(ValueError):
                comparison.load_run(a)
            p.write_text("")
            with self.assertRaises(ValueError):
                comparison.load_run(a)


if __name__ == "__main__":
    unittest.main()
