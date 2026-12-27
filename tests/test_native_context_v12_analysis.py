import unittest
from fractions import Fraction as F
from scripts.analyze_native_context_v12_stage2 import interval,aggregate,resolve


class PairedBoundTests(unittest.TestCase):
    def test_shared_missing_branch_cancels(self):
        r=interval([('same',F(1)),('same',F(-1))],{})
        self.assertEqual((r['lower'],r['upper'],r['point']),(0,0,0))

    def test_distinct_missing_branches_are_not_imputed_zero(self):
        r=interval([('self',F(1)),('external',F(-1))],{})
        self.assertEqual((r['lower'],r['upper'],r['point']),(-1,1,None))

    def test_fixed_denominator_not_complete_case_denominator(self):
        r=aggregate([[('a',F(1)),('b',F(-1))],[('c',F(1)),('d',F(-1))]],{'a':F(1),'b':F(0)})
        self.assertEqual(r['complete_pair_mean'],1)
        self.assertEqual((r['lower'],r['upper'],r['fully_graded_pairs'],r['planned_pairs']),(0,1,1,2))

    def test_direction_switches_for_target_b(self):
        mapping={('c','B','pixels'):{'method_to_branch':{'selector_A':'ext','selector_B':'own'}}}
        self.assertEqual(resolve(mapping,'c','B','pixels','self'),'own')
        self.assertEqual(resolve(mapping,'c','B','pixels','external'),'ext')

    def test_difference_of_differences_includes_shared_covariation(self):
        # The same unknown blank-control response is used in both representations.
        r=interval([('raw',F(1)),('blank',F(-1)),('ocr',F(-1)),('blank',F(1))],{'raw':F(3,4),'ocr':F(1,4)})
        self.assertEqual(r['point'],.5);self.assertEqual(r['unknown_outcome_count_after_cancellation'],0)


if __name__=='__main__':unittest.main()
