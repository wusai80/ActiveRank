"""Acquisition accounting invariants; no network, model, or support-label access."""
import sys
from pathlib import Path
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from fif_b30_adapter import Budget, PilotStop, MARKER


class BudgetTests(unittest.TestCase):
    def test_rejected_candidates_still_consume_budget(self):
        b=Budget([str(i) for i in range(60)])
        b.commit([str(i) for i in range(10)],'initial')
        candidates=b.filter([str(i) for i in range(10,50)])
        self.assertEqual(len(candidates),20)
        b.commit(candidates,'llm-candidate-selection')
        # Even if the selector retains only one, all20 candidates were read.
        self.assertEqual(b.remaining,0)
        self.assertEqual(b.filter(['59']),[])

    def test_repeated_reads_and_scope(self):
        b=Budget(['a','b','c'],2)
        b.commit(['a'],'initial')
        self.assertEqual(b.filter(['outside','a','b','c']),['a','b'])
        b.commit(['a','b'],'second')
        self.assertEqual(b.events[-1]['repeated'],['a'])
        self.assertEqual(b.filter(['c','a']),['a'])

    def test_oversized_prompt_rejected_atomically(self):
        b=Budget(['a','b'],1)
        with self.assertRaises(PilotStop):b.commit(['a','b'],'bad')
        self.assertEqual(list(b.paid),[])

    def test_markers_strip_without_exposing_instrumentation(self):
        text='<acquisition-record id="image:abc123"/>native component'
        self.assertEqual(MARKER.findall(text),['image:abc123'])
        self.assertEqual(MARKER.sub('',text),'native component')


if __name__=='__main__':unittest.main()
