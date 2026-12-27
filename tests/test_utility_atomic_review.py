import copy
import unittest
from activeprobe.utility_atomic_review import score_item, validate, compare


def item(credits=(1,0), extra=False):
    return {'item_id':'x','reference_status':'scorable','units':[{'unit_id':str(i),'credit':c,'error_tags':[],'reason':'evidence'} for i,c in enumerate(credits)],'extraneous_material_error':extra,'reason':'test'}


class AtomicReviewTests(unittest.TestCase):
    def test_partial_credit_has_no_completion_gate(self):
        self.assertEqual(score_item(item((1,0)),['0','1']),.5)
        self.assertEqual(score_item(item((1,.5)),['0','1']),.75)

    def test_extra_error_cap_does_not_raise_low_score(self):
        self.assertEqual(score_item(item((1,1),True),['0','1']),.5)
        self.assertEqual(score_item(item((.5,0),True),['0','1']),.25)

    def test_uncertainty_is_not_zero(self):
        x=item();x.update(reference_status='reference_uncertain',units=None,extraneous_material_error=None)
        self.assertIsNone(score_item(x,['0','1']))
        x['units']=[]
        with self.assertRaises(ValueError):score_item(x,['0','1'])

    def test_duplicate_missing_and_boolean_credits_rejected(self):
        for mutate in (lambda x:x['units'].append(x['units'][0]),lambda x:x['units'].pop(),lambda x:x['units'][0].update(credit=True)):
            x=item();mutate(x)
            with self.assertRaises(ValueError):score_item(x,['0','1'])

    def inputs(self):
        a=[{'item_id':'x','reference_id':'r'}];r=[{'reference_id':'r','required_units':[{'unit_id':'0'},{'unit_id':'1'}]}]
        v={'schema':'atomic-v3-candidate','reviewer_identity':{'kind':'model','id':'a','service':'Cursor','model':'a'},'completed':True,'reference_first_attested':True,'source_packet_sha256':'hash','items':[item()],'rubric_issues':[]}
        e=[{'item_id':'x','reference_id':'r','reference_status':'scorable','credits':[1,0],'extraneous_material_error':False,'category':'partial','expected_Q':.5}]
        return a,r,v,e

    def test_wrong_packet_and_duplicate_items_rejected(self):
        a,r,v,e=self.inputs()
        with self.assertRaises(ValueError):validate(v,a,r,'different')
        v['items'].append(copy.deepcopy(v['items'][0]))
        with self.assertRaises(ValueError):validate(v,a,r,'hash')

    def test_same_model_rejected_and_agreement_does_not_prove_truth(self):
        a,r,v,e=self.inputs();b=copy.deepcopy(v)
        with self.assertRaises(ValueError):compare(v,b,a,r,['hash','hash'],e)
        b['reviewer_identity']['model']='b'
        result=compare(v,b,a,r,['hash','hash'],e)
        self.assertTrue(result['all_gates_pass'])
        self.assertFalse(result['ready_for_H1'])
        self.assertFalse(result['expectations_are_independent_truth'])
