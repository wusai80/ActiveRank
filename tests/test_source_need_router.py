import copy
import unittest
from activeprobe.source_need_router import next_action


class SourceNeedRouterTest(unittest.TestCase):
    def setUp(self):
        need={'id':'color','question_span':'color','kind':'explicit_constraint',
              'relation':'color of object','sources':['image']}
        self.p={'question':'What color?', 'frozen_requirements':[need],
            'observed_prefix_depths':{'text':2,'image':2},'queue_lengths':{'text':10,'image':10},
            'total_candidate_budget':8,
            'documents':[{'id':f'T{i}','library':'text','rank':i} for i in (1,2)],
            'images':[{'id':f'I{i}','library':'image','rank':i} for i in (1,2)]}
        self.r={'answers':[],'evidence_ids':[],'insufficient_evidence':True,'requirements':[need],
            'hypotheses':[{'id':'H1','interpretation':'unknown object','priority':'protected',
                'priority_reason':'only candidate','anchor_ids':[],
                'conditions':[{'requirement_id':'color','status':'open','evidence_ids':[],'note':'missing'}]}],
            'source_decisions':{'text':{'open_hypotheses':[],'recovery_reason':'no text need'},
                                'image':{'open_hypotheses':['H1'],'recovery_reason':'need to see color'}},
            'action':'read_next','probe_source':'image','target_requirement_ids':['color'],
            'allocation_reason':'Inspect visual attribute'}

    def test_routes_without_model_budget_or_numeric_score(self):
        old=copy.deepcopy(self.r);a=next_action(self.r,self.p)
        self.assertEqual(a['next_observed_prefix_depths'],{'text':2,'image':3})
        self.assertEqual(a['remaining_candidate_budget'],4)
        self.assertEqual(old,self.r)

    def test_model_budget_fields_rejected(self):
        for key in ['quotas','stopping_status','changed_quota']:
            r=dict(self.r);r[key]='irrelevant'
            with self.assertRaises(ValueError):next_action(r,self.p)

    def test_cannot_route_to_wrong_source_or_closed_need(self):
        self.r['probe_source']='text'
        with self.assertRaises(ValueError):next_action(self.r,self.p)

    def test_cannot_stop_with_open_need(self):
        self.r.update(action='stop_sufficient',probe_source=None,target_requirement_ids=[])
        with self.assertRaises(ValueError):next_action(self.r,self.p)

    def test_probe_then_stop_at_five_records(self):
        previous=copy.deepcopy(self.r);a=next_action(self.r,self.p)
        self.p.update(observed_prefix_depths=a['next_observed_prefix_depths'],
                      previous_decision=previous,new_observation_ids=['I3'])
        self.p['images'].append({'id':'I3','library':'image','rank':3})
        self.r['hypotheses'][0]['conditions'][0].update(status='supported',evidence_ids=['I3'])
        self.r['source_decisions']['image']['open_hypotheses']=[]
        self.r.update(action='stop_sufficient',probe_source=None,target_requirement_ids=[],
            feedback=[{'evidence_id':'I3','impact':'closed_gap','requirement_ids':['color'],'summary':'color visible'}])
        self.assertEqual(next_action(self.r,self.p)['final_quotas'],{'text':2,'image':3})

    def test_actual_budget_stop_does_not_need_model_arithmetic(self):
        self.p['total_candidate_budget']=4
        self.assertEqual(next_action({},self.p)['reason'],'budget_exhausted')

    def test_every_new_observation_needs_feedback(self):
        self.p.update(previous_decision=self.r,new_observation_ids=['I2'])
        with self.assertRaises(ValueError):next_action(self.r,self.p)


if __name__=='__main__':unittest.main()
