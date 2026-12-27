"""Verify quote metrics against pinned official functions without importing NLTK."""
import ast
from pathlib import Path
import re
import unittest
from activeprobe.eval import quote_scores


class OfficialMetricParity(unittest.TestCase):
    def test_official_quote_metric_parity(self):
        tree = ast.parse(Path("upstream/mmdocrag/eval_all.py").read_text())
        functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("get_scores", "extract_citations")]
        namespace = {"re": re}
        exec(compile(ast.Module(body=functions, type_ignores=[]), "official_quote_metrics", "exec"), namespace)
        for predicted, gold in [([], []), (["text1"], []), ([], ["image1"]),
                                (["text1", "text1", "image2"], ["image2", "text3"])]:
            expected = namespace["get_scores"](gold, predicted)
            ours = quote_scores(predicted, gold)
            self.assertEqual(tuple(ours.values()), expected)
        self.assertEqual(namespace["extract_citations"]("Answer [5] [9] (image7)")[2], ["text5", "text9", "image7"])
