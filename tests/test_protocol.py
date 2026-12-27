import copy
import json
from pathlib import Path
import unittest
from activeprobe.backend import MockBackend, ModelError
from activeprobe.budget import BudgetExceeded, Ledger
from activeprobe.data import parse_record, image_path
from activeprobe.eval import paired_bootstrap, quote_scores, score
from activeprobe.index import CheapIndex
from activeprobe.selector import EvidenceStore, run, validate_selection


FIXTURE = Path(__file__).parent / "fixtures/synthetic.jsonl"


class FeedbackBackend(MockBackend):
    def __init__(self, ledger):
        super().__init__(ledger)
        self.selections = []

    def call(self, stage, payload, media=None):
        if stage == "select":
            self.selections.append(copy.deepcopy(payload))
        if stage == "update":
            result = super().call(stage, payload, media)
            result["slots"] = ["regional explanation"]
            return result
        return super().call(stage, payload, media)


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.row = json.loads(FIXTURE.read_text().splitlines()[0])
        self.example, self.target = parse_record(self.row)

    def test_no_gold_or_descriptions_in_online_view(self):
        mutated = copy.deepcopy(self.row)
        mutated["answer_short"] = "SECRET ANSWER"
        mutated["gold_quotes"] = ["text6"]
        mutated["img_description"] = "SECRET IMAGE"
        other, _ = parse_record(mutated)
        self.assertEqual(other, self.example)
        self.assertNotIn("SECRET", repr(CheapIndex(other).handles))
        self.assertTrue(all(len(h.clue) <= 96 for h in CheapIndex(other).handles))

    def test_image_description_is_never_a_clue(self):
        self.row["img_quotes"] = [{"quote_id": "image1", "type": "table", "img_path": "images/a.jpg",
                                   "img_description": "SECRET", "page_id": 2, "layout_id": 5}]
        e, _ = parse_record(self.row)
        h = CheapIndex(e).handles[-1]
        self.assertEqual(h.modality, "image")
        self.assertEqual(h.clue, "")
        self.assertNotIn("SECRET", repr(e))

    def test_duplicate_and_orphan_ids_rejected(self):
        self.row["gold_quotes"] = ["text99"]
        with self.assertRaises(ValueError):
            parse_record(self.row)
        self.row["gold_quotes"] = []
        self.row["text_quotes"].append(self.row["text_quotes"][0])
        with self.assertRaises(ValueError):
            parse_record(self.row)

    def test_path_traversal_rejected(self):
        with self.assertRaises(ValueError):
            image_path(Path("/tmp/images"), "../../etc/passwd")

    def test_budget_reserves_answer(self):
        ledger = Ledger(.10)
        ledger.record({"cost_usd_upper": .04})
        with self.assertRaises(BudgetExceeded):
            ledger.check(.04, .03)
        self.assertEqual(len(ledger.events), 1)
        with self.assertRaises(ValueError):
            Ledger(float("nan"))

    def test_open_is_atomic_for_invalid_ids_and_repeat(self):
        backend = MockBackend(Ledger(1))
        store = EvidenceStore(self.example, Path("."), backend, 2)
        with self.assertRaises(ModelError):
            store.open(["text1", "text99"])
        self.assertEqual(store.opened_ids, [])
        store.open(["text1"])
        with self.assertRaises(ModelError):
            store.open(["text1"])
        with self.assertRaises(BudgetExceeded):
            store.open(["text2", "text3"])
        self.assertEqual(store.opened_ids, ["text1"])

    def test_open_preflight_before_access(self):
        class Reject(MockBackend):
            def preflight(self, stage):
                raise BudgetExceeded("refused")
        store = EvidenceStore(self.example, Path("."), Reject(Ledger(1)), 2)
        with self.assertRaises(BudgetExceeded):
            store.open(["text1"])
        self.assertEqual(store.opened_ids, [])

    def test_illegal_selection_rejected(self):
        handles = CheapIndex(self.example).find([self.example.question])
        for ids in (["text999"], ["text1", "text1"], ["text1"]):
            with self.assertRaises(ModelError):
                validate_selection({"ids": ids, "stop": False}, handles, 2, True)

    def test_two_round_feedback_and_matched_budget(self):
        backend = FeedbackBackend(Ledger(1))
        result = run(self.example, backend, "active", 3)
        self.assertEqual(result["status"], "ok", result["error"])
        self.assertEqual(result["rounds"], 2)
        self.assertEqual(len(result["opened_ids"]), 3)
        self.assertEqual(backend.selections[0]["observations"], [])
        self.assertEqual(len(backend.selections[1]["observations"]), 2)
        self.assertEqual(backend.selections[1]["slots"], ["regional explanation"])
        initial_ids = {x["quote_id"] for x in backend.selections[1]["observations"]}
        self.assertFalse(initial_ids & {h["quote_id"] for h in backend.selections[1]["handles"]})
        self.assertEqual(set(backend.selections[1]["already_opened_ids"]),initial_ids)
        self.assertFalse(initial_ids & set(backend.selections[1]["allowed_ids"]))

    def test_repeated_model_selection_is_logged_and_never_opened(self):
        class Repeat(FeedbackBackend):
            def call(self,stage,payload,media=None):
                if stage=='select' and payload['observations']:
                    return {'ids':[payload['observations'][0]['quote_id']],'stop':False}
                return super().call(stage,payload,media)
        result=run(self.example,Repeat(Ledger(1)),'active',3)
        self.assertEqual(result['status'],'error')
        self.assertEqual(len(result['opened_ids']),2)
        self.assertEqual(len(result['decisions']),2)
        self.assertFalse(result['decisions'][-1]['valid'])
        self.assertEqual(len(result['decisions'][-1]['handles']),4)

    def test_full_inspection_is_not_reported_as_k_opens(self):
        r = run(self.example, MockBackend(Ledger(1)), "full_listwise", 2)
        self.assertEqual(r["status"], "ok", r["error"])
        self.assertEqual(len(r["opened_ids"]), len(self.example.candidates))
        self.assertEqual(len(r["selected_ids"]), 2)

    def test_stop_and_invalid_answer_are_explicit(self):
        class Stop(MockBackend):
            def call(self, stage, payload, media=None):
                if stage == "select":
                    return {"ids": [], "stop": True}
                if stage == "answer":
                    return {"answer": "Insufficient evidence.", "citations": []}
                return super().call(stage, payload, media)
        r = run(self.example, Stop(Ledger(1)), "active", 2, exact_count=False)
        self.assertEqual(r["opened_ids"], [])
        self.assertEqual(r["stop_reason"], "sufficient")
        class Invalid(MockBackend):
            def call(self, stage, payload, media=None):
                if stage == "answer":
                    return {"answer": "Invented [999]", "citations": ["text999"]}
                return super().call(stage, payload, media)
        r = run(self.example, Invalid(Ledger(1)), "topk", 2)
        self.assertEqual(r["status"], "error")
        self.assertEqual(r["answer"], "")

    def test_structured_citations_render_when_prose_has_none(self):
        class PlainAnswer(MockBackend):
            def call(self, stage, payload, media=None):
                if stage == "answer":
                    return {"answer": "Insufficient numeric evidence.",
                            "citations": [payload["observations"][0]["quote_id"]]}
                return super().call(stage, payload, media)
        result = run(self.example, PlainAnswer(Ledger(1)), "topk", 2)
        self.assertEqual(result["status"], "ok")
        self.assertIn("Evidence: [", result["answer"])

    def test_f1_and_paired_bootstrap(self):
        self.assertEqual(quote_scores(["a", "b"], ["b", "c"])["f1"], .5)
        left, right = [], []
        for qid in (1, 2, 3):
            r = run(self.example, MockBackend(Ledger(1)), "topk", 2)
            r["q_id"] = qid
            r["metrics"] = score(r, self.target)
            left.append(r)
            right.append(copy.deepcopy(r))
        ci = paired_bootstrap(left, right, samples=100)
        self.assertEqual(ci["ci95"], [0, 0])
        right[0]["opened_ids"] = []
        with self.assertRaises(ValueError):
            paired_bootstrap(left, right)


if __name__ == "__main__":
    unittest.main()
