import unittest
from scripts.federated_fusion_v13_labels import recover

class RecoverSourceTests(unittest.TestCase):
    def test_colliding_ids_keep_each_source_grade(self):
        labels,_=recover([[['q','Q0','1','0']],[['q','Q0','1','3']]],['a','b'],{'a':[('q','1')],'b':[('q','1')]})
        self.assertEqual(labels,{('q','a::1'):0,('q','b::1'):3})

    def test_different_block_order_never_changes_matching_labels(self):
        rows=[['q2','Q0','2','3'],['q1','Q0','1','0']]
        labels,_=recover([rows],['a'],{'a':[('q1','1'),('q2','2')]})
        self.assertEqual(labels[('q2','a::2')],3)

    def test_bad_block_and_duplicate_fail_closed(self):
        with self.assertRaises(ValueError):recover([[['q','Q0','2','0']]],['a'],{'a':[('q','1')]})
        rows=[['q','Q0','1','0']]*2
        with self.assertRaises(ValueError):recover([rows],['a'],{'a':[('q','1')]*2})

if __name__=='__main__':unittest.main()
