import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from mmqa_metadata_expansion14 import select_remaining, dispatch


class ExpansionPolicyTest(unittest.TestCase):
    def test_all_remaining_in_original_order_without_outcome_selection(self):
        qs=[{'qid':str(i),'old_answer_correct':i%2==0} for i in range(16)]
        remaining=select_remaining(qs,['3','8'])
        self.assertEqual([q['qid'] for q in remaining],[str(i) for i in range(16) if i not in (3,8)])

    def test_invalid_case_does_not_replace_or_skip_later_cases(self):
        seen=[]
        def work(x):seen.append(x);return False
        attempted,halted=dispatch([1,2,3],work,workers=1)
        self.assertEqual(attempted,[1,2,3]);self.assertEqual(seen,[1,2,3]);self.assertFalse(halted)

    def test_shared_failure_stops_new_dispatch(self):
        seen=[]
        def work(x):seen.append(x);return x==2
        attempted,halted=dispatch([1,2,3,4],work,workers=1)
        self.assertEqual(attempted,[1,2]);self.assertEqual(seen,[1,2]);self.assertTrue(halted)

    def test_reject_invalid_population(self):
        with self.assertRaises(ValueError):select_remaining([{'qid':'a'},{'qid':'a'}],[])
        with self.assertRaises(ValueError):select_remaining([{'qid':'a'}],['b'])


if __name__=='__main__':unittest.main()
