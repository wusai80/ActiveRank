import unittest
from activeprobe.federated_fusion_v13 import identity,merge,resolve_labels,metrics,macro_bounds


class FederatedFusionTests(unittest.TestCase):
    def setUp(self):
        self.c=[{'id':identity(s,str(i)),'source':s,'docid':str(i),'rank':i,'score':v}
                for s,values in [('a',[9,8,1]),('b',[.9,.5,.1])] for i,v in enumerate(values,1)]

    def test_identity_is_source_scoped(self):self.assertNotEqual(identity('a','1'),identity('b','1'))

    def test_reciprocal_equals_round_robin_for_disjoint_identity(self):
        self.assertEqual(merge('q',self.c,'round_robin'),merge('q',self.c,'rank_reciprocal'))

    def test_merges_ignore_input_order(self):
        for method in ['round_robin','rank_reciprocal','score_minmax','score_zscore']:
            self.assertEqual(merge('q',self.c,method),merge('q',self.c[::-1],method))

    def test_normalization_invariant_to_positive_affine_source_score_change(self):
        changed=[dict(c,score=c['score']*100+200 if c['source']=='a' else c['score']) for c in self.c]
        for method in ['score_minmax','score_zscore']:
            self.assertEqual(merge('q',self.c,method),merge('q',changed,method))

    def test_zero_variance_and_illegal_score(self):
        c=[dict(x,score=1) for x in self.c]
        self.assertEqual(len(merge('q',c,'score_zscore')),6)
        c[0]['score']=float('nan')
        with self.assertRaises(ValueError):merge('q',c,'score_zscore')

    def test_raw_id_collision_requires_identical_known_text(self):
        c=[self.c[0],self.c[3]]
        labels,issues=resolve_labels(c,{'1':{3}},{'a::1':'apple','b::1':'banana'})
        self.assertEqual(labels,{})
        self.assertEqual(issues[0]['reason'],'ambiguous_cross_source_docid')
        labels,issues=resolve_labels(c,{'1':{3}},{'a::1':'apple','b::1':'apple'})
        self.assertEqual(labels,{'a::1':3,'b::1':3});self.assertFalse(issues)

    def test_missing_and_conflicting_are_not_zero(self):
        for qrels,reason in [({},'unjudged'),({'1':{0,3}},'conflicting_qrels')]:
            labels,issues=resolve_labels(self.c[:1],qrels,{})
            self.assertFalse(labels);self.assertEqual(issues[0]['reason'],reason)

    def test_ndcg_known_value_and_zero_relevance(self):
        self.assertEqual(metrics(['a','b'],{'a':3,'b':0},2)['ndcg'],1)
        self.assertAlmostEqual(metrics(['b','a'],{'a':3,'b':0},2)['ndcg'],1/__import__('math').log2(3))
        self.assertEqual(metrics(['a','b'],{'a':0,'b':0},2)['ndcg'],0)
        with self.assertRaises(ValueError):metrics(['a','b'],{'a':3},2)

    def test_missing_cases_keep_fixed_denominator(self):
        r=macro_bounds([1,0],4)
        self.assertEqual((r['lower'],r['upper'],r['known_mean']),(0.25,0.75,0.5))

if __name__=='__main__':unittest.main()
