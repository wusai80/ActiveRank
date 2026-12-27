import copy
import unittest
from activeprobe.dynamic_feedback import validate_feedback


class FeedbackTest(unittest.TestCase):
    def fixture(self):
        needs = [{'id':'N1','question_span':'color','kind':'explicit_constraint',
                  'relation':'color','sources':['image']}]
        p = {'question':'What color?', 'documents':[{'id':'T03','library':'text','rank':3},
             {'id':'T04','library':'text','rank':4}], 'images':[],
             'previous_decision':{'requirements':needs,'quotas':{'text':6,'image':2}},
             'observed_prefix_depths':{'text':4,'image':2},'new_observation_ids':['T03','T04']}
        r = {'answers':[],'evidence_ids':[],'insufficient_evidence':True,'requirements':copy.deepcopy(needs),
             'hypotheses':[{'id':'H1','interpretation':'Unbound target','anchor_ids':[],
                'priority':'protected','priority_reason':'Still unknown','conditions':[
                    {'requirement_id':'N1','status':'open','evidence_ids':[],'note':'Missing color'}]}],
             'source_decisions':{'text':{'open_hypotheses':[],'recovery_reason':'No required text'},
                                 'image':{'open_hypotheses':['H1'],'recovery_reason':'Color missing'}},
             'quotas':{'text':4,'image':4},'allocation_reason':'Inspect more images','changed_quota':True,
             'feedback':[{'evidence_id':i,'impact':'irrelevant','requirement_ids':[],
                          'summary':'Does not establish the color'} for i in ['T03','T04']]}
        return p,r

    def test_valid_reallocation_retains_spent_budget(self):
        p,r=self.fixture();self.assertTrue(validate_feedback(r,p)['changed_quota'])

    def test_irrelevant_reads_still_cost_budget(self):
        p,r=self.fixture();r['quotas']={'text':3,'image':5}
        with self.assertRaisesRegex(ValueError,'refunded'):validate_feedback(r,p)

    def test_no_silent_requirement_rewrite(self):
        p,r=self.fixture();r['requirements'][0]['relation']='different target'
        with self.assertRaisesRegex(ValueError,'Frozen'):validate_feedback(r,p)

    def test_old_evidence_is_not_a_new_observation(self):
        p,r=self.fixture();r['feedback'][1]['evidence_id']='T01'
        with self.assertRaisesRegex(ValueError,'non-new'):validate_feedback(r,p)


if __name__=='__main__':unittest.main()
