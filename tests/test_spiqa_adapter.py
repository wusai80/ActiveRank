"""SPIQA boundaries: finite queues, evidence groups, and frozen core reuse."""
import sys,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from prepare_spiqa_testc import balanced
from evaluate_spiqa_selection import score,match_gold

class SpiqaAdapterTests(unittest.TestCase):
 def test_short_image_queue_transfers_unused_slots(self):
  queues={'text':[{'id':f't{i}'} for i in range(36)],'image':[{'id':f'i{i}'} for i in range(4)]}
  fixed=balanced(queues,30,False);refill=balanced(queues,30,True)
  self.assertEqual(len(fixed),19);self.assertEqual(len(refill),30)
  self.assertEqual(sum(x.startswith('i') for x in refill),4)
  self.assertTrue(set(fixed)<=set(refill));self.assertEqual(len(set(refill)),30)
 def test_exhausted_total_capacity_is_not_padded(self):
  qs={'text':[{'id':'t'}],'image':[{'id':'i'}]}
  self.assertEqual(set(balanced(qs,30,True)),{'t','i'})
 def test_alternatives_are_or_but_sources_are_and(self):
  gold=[{'source':'text','ids':['a','alias']},{'source':'image','ids':['v']}]
  self.assertFalse(score(['a','alias'],gold)['covered'])
  self.assertTrue(score(['alias','v'],gold)['covered'])
  self.assertEqual(score(['v'],gold)['recall'],.5)
 def test_unmapped_and_empty_support_do_not_become_success(self):
  self.assertFalse(score(['a'],[{'ids':['UNMAPPED']}])['covered'])
  self.assertFalse(score([],[])['covered'])
 def test_all_official_annotations_map_without_fuzzy_matching(self):
  gold,headings,unmapped=match_gold()
  self.assertEqual(len(gold),493);self.assertEqual(unmapped,[])
  self.assertEqual(len(set(h['qid'] for h in headings)),8)
if __name__=='__main__':unittest.main()
