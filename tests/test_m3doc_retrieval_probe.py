import importlib.util
from pathlib import Path
import unittest

SPEC = importlib.util.spec_from_file_location(
    "m3doc_probe", Path(__file__).resolve().parents[1] / "scripts/m3doc_retrieval_probe.py")
probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe)


class RetrievalProbeTests(unittest.TestCase):
    def ranking(self):
        # Early ranks repeat document A. Both needed documents are available
        # only after rank four; a diversity rule can recover B within budget.
        return [["A", i, 100 - i] for i in range(4)] + [
            ["B", 0, 96]] + [["C", i, 95 - i] for i in range(25)]

    def test_document_coverage_not_page_count_and_fixed_denominator(self):
        rows = {"q": {"page_retrieval_results": self.ranking()}, "unselected": {}}
        result, _ = probe.evaluate(rows, {"q": ["A", "B"]}, {"A", "B", "C"})
        self.assertEqual(result["questions"], 1)
        self.assertEqual(result["ignored_extra_predictions"], 1)
        self.assertEqual(result["by_k"]["4"]["macro_support_document_recall"], .5)
        self.assertEqual(result["by_k"]["4"]["mean_unique_document_fraction"], .25)
        self.assertEqual(result["doc_proxy_feasible_with_4_but_incomplete_at_4"], 1)
        self.assertEqual(result["diverse4_all_support"], 1)

    def test_missing_query_cannot_disappear(self):
        with self.assertRaises(ValueError):
            probe.evaluate({}, {"q": ["A"]}, {"A"})

    def test_incomplete_pool_is_not_full_pool_result(self):
        with self.assertRaises(ValueError):
            probe.validate_ranking(self.ranking()[:10], {"A", "B", "C"})

    def test_duplicate_page_rejected(self):
        rows = self.ranking()
        rows[1][1] = 0
        with self.assertRaises(ValueError):
            probe.validate_ranking(rows, {"A", "B", "C"})

    def test_unknown_document_and_nonfinite_score_rejected(self):
        for score in [float("nan"), float("inf"), True]:
            rows = self.ranking()
            rows[0][2] = score
            with self.assertRaises(ValueError):
                probe.validate_ranking(rows, {"A", "B", "C"})
        with self.assertRaises(ValueError):
            probe.validate_ranking(self.ranking(), {"A", "B"})

    def test_budget_impossibility_is_separate_from_selection_headroom(self):
        rows = [[f"d{i}", 0, 100-i] for i in range(30)]
        result, _ = probe.evaluate({"q": {"page_retrieval_results": rows}},
                                  {"q": [f"d{i}" for i in range(5)]},
                                  {f"d{i}" for i in range(30)})
        self.assertEqual(result["complete_at_30_but_not_4"], 1)
        self.assertEqual(result["doc_proxy_feasible_with_4_but_incomplete_at_4"], 0)
        self.assertEqual(result["more_than_four_support_docs"], 1)

    def test_deterministic_sampling_excludes_old_queries(self):
        ids = [f"q{i}" for i in range(100)]
        a = probe.select_qids(ids, {"q2", "q5"}, 50)
        b = probe.select_qids(reversed(ids), {"q5", "q2"}, 50)
        self.assertEqual(a, b)
        self.assertFalse(set(a) & {"q2", "q5"})
        self.assertEqual(len(set(a)), 50)


if __name__ == "__main__":
    unittest.main()
