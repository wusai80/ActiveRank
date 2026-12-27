from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from activeprobe.data import Candidate, Example
from activeprobe.utility_readouts import EMPTY_TEXT, prepare_readouts


class UtilityReadoutTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        image = self.root / "image.jpg"
        image.write_bytes(b"fixture bytes, not a decoded image")
        self.manifest = {"files": [{"path": "image.jpg", "bytes": image.stat().st_size,
                                   "sha256": hashlib.sha256(image.read_bytes()).hexdigest()}]}
        self.rows = [asdict(Example(1, "Question?", (
            Candidate("text1", "text", "text", 1, 1, text="  full source\n" + "x" * 2200),
            Candidate("text2", "text", "text", 1, 2, text=""),
            Candidate("image1", "image", "table", 1, 3, img_path="image.jpg"))))]
        self.rows = json.loads(json.dumps(self.rows))

    def test_preserves_long_text_whitespace_and_empty_source(self):
        result = prepare_readouts(self.rows, self.manifest, self.root)
        self.assertEqual(result["readouts"][0]["observation"]["content"], self.rows[0]["candidates"][0]["text"])
        self.assertEqual(result["readouts"][1]["observation"]["content"], EMPTY_TEXT)
        self.assertEqual(result["readouts"][1]["source_text_chars"], 0)
        self.assertFalse(result["readouts"][0]["truncated"])

    def test_pending_images_are_not_fabricated_observations(self):
        result = prepare_readouts(self.rows, self.manifest, self.root)
        self.assertIsNone(result["readouts"][2]["observation"])
        job = result["image_jobs"][0]
        self.assertEqual(job["payload"], {"question": "Question?", "evidence": [{"quote_id": "image1", "image_number": 1}]})
        self.assertEqual(result["summary"]["complete_states"], 0)

    def test_rejects_label_fields_and_duplicate_ids(self):
        for change in ("label", "duplicate", "nested_label"):
            rows = deepcopy(self.rows)
            if change == "label": rows[0]["gold_quotes"] = ["image1"]
            elif change == "nested_label": rows[0]["candidates"][0]["img_description"] = "label"
            else: rows[0]["candidates"][1]["quote_id"] = "text1"
            with self.assertRaises(ValueError): prepare_readouts(rows, self.manifest, self.root)

    def test_changed_or_missing_image_fails_before_jobs_are_returned(self):
        (self.root / "image.jpg").write_bytes(b"changed")
        with self.assertRaises(ValueError): prepare_readouts(self.rows, self.manifest, self.root)
        (self.root / "image.jpg").unlink()
        with self.assertRaises(ValueError): prepare_readouts(self.rows, self.manifest, self.root)

    def test_question_dependent_duplicate_image_requires_separate_job(self):
        rows = deepcopy(self.rows)
        second = deepcopy(rows[0])
        second.update(q_id=2, question="Different question?")
        rows.append(second)
        result = prepare_readouts(rows, self.manifest, self.root)
        self.assertEqual(result["summary"]["unique_image_files"], 1)
        self.assertEqual(result["summary"]["pending_images"], 2)
        self.assertNotEqual(result["image_jobs"][0]["job_id"], result["image_jobs"][1]["job_id"])

    def test_duplicate_questions_are_rejected(self):
        with self.assertRaises(ValueError):
            prepare_readouts(self.rows + self.rows, self.manifest, self.root)


if __name__ == "__main__":
    unittest.main()
