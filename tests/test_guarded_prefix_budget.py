import copy
import unittest
from activeprobe.guarded_prefix_budget import assess_stopping, next_action, resource_stop, online_signals


class GuardedPrefixBudgetTest(unittest.TestCase):
    def setUp(self):
        needs = [{'id':'n', 'question_span':'color', 'kind':'explicit_constraint',
                  'relation':'object color', 'sources':['image']}]
        self.p = {'question':'What color?', 'frozen_requirements':needs,
            'observed_prefix_depths':{'text':2,'image':2}, 'total_candidate_budget':8,
            'queue_lengths':{'text':10,'image':10},
            'documents':[{'id':f'T{i}', 'library':'text', 'rank':i} for i in (1,2)],
            'images':[{'id':f'I{i}', 'library':'image', 'rank':i} for i in (1,2)]}
        self.r = {'answers':[], 'evidence_ids':[], 'insufficient_evidence':True,
            'requirements':needs, 'hypotheses':[{'id':'H1','interpretation':'unknown object',
                'priority':'protected','priority_reason':'only branch','anchor_ids':[],
                'conditions':[{'requirement_id':'n','status':'open','evidence_ids':[],'note':'missing'}]}],
            'source_decisions':{'text':{'open_hypotheses':[],'recovery_reason':'none'},
                                'image':{'open_hypotheses':['H1'],'recovery_reason':'uncertain'}},
            'quotas':{'text':2,'image':2},'allocation_reason':'stop at preview',
            'stopping_status':'low_expected_gain','stop_reason':'zero later proxy gain',
            'probe_source':'image'}

    def ready(self):
        self.r['hypotheses'][0]['conditions'][0].update(status='supported', evidence_ids=['I1'])
        self.r['source_decisions']['image']['open_hypotheses']=[]
        self.r['stopping_status']='sufficient_evidence'

    def test_low_gain_cannot_stop_and_llm_routes_one_record(self):
        result = next_action(self.r, self.p)
        self.assertEqual(result['action'], 'read_one')
        self.assertEqual(result['next_observed_prefix_depths'], {'text':2,'image':3})
        self.assertEqual(self.r['quotas'], {'text':2,'image':2})  # raw proposal preserved
        self.assertFalse(result['low_value_calibration_available'])

    def test_visible_sufficiency_can_stop_below_cap(self):
        self.ready()
        r=next_action(self.r,self.p)
        self.assertEqual(r['action'],'stop')
        self.assertEqual(r['final_quotas'],{'text':2,'image':2})
        self.assertFalse(r['semantic_truth_verified'])

    def test_probe_then_sufficient_stop_uses_five_not_eight(self):
        action=next_action(self.r,self.p)
        previous=copy.deepcopy(self.r)
        self.p['observed_prefix_depths']=action['next_observed_prefix_depths']
        self.p['images'].append({'id':'I3','library':'image','rank':3})
        self.p.update(previous_decision=previous,new_observation_ids=['I3'])
        self.ready()
        self.r['hypotheses'][0]['conditions'][0]['evidence_ids']=['I3']
        self.r.update(quotas={'text':2,'image':3},changed_quota=True,probe_source=None,
                      feedback=[{'evidence_id':'I3','impact':'closed_gap',
                                 'requirement_ids':['n'],'summary':'new record resolves color'}])
        final=next_action(self.r,self.p)
        self.assertEqual(final['action'],'stop')
        self.assertEqual(sum(final['final_quotas'].values()),5)

    def test_declared_sufficiency_with_open_need_does_not_stop(self):
        self.r['stopping_status']='sufficient_evidence'
        self.assertFalse(assess_stopping(self.r,self.p)['stop'])

    def test_deprioritized_open_alternative_prevents_sufficiency_stop(self):
        alternate=copy.deepcopy(self.r['hypotheses'][0]);alternate.update(id='H2',priority='deprioritized')
        self.ready();self.r['hypotheses'].append(alternate)
        self.r['source_decisions']['image']['open_hypotheses']=['H2']
        self.assertFalse(assess_stopping(self.r,self.p)['stop'])

    def test_planned_full_budget_is_not_a_terminal_state(self):
        self.r.update(quotas={'text':4,'image':4},stopping_status='use_cap')
        self.assertEqual(next_action(self.r,self.p)['action'],'read_one')

    def test_future_quota_is_not_current_sufficiency(self):
        self.ready();self.r['quotas']['image']=3
        self.assertFalse(assess_stopping(self.r,self.p)['stop'])

    def test_fake_calibration_cannot_enable_low_gain_stop(self):
        self.p['tail_probability']=0.0
        self.r['calibrated']=True
        self.assertFalse(assess_stopping(self.r,self.p)['stop'])

    def test_budget_and_queue_exhaustion_stop_without_further_call(self):
        self.p['total_candidate_budget']=4
        self.assertEqual(resource_stop(self.p),'budget_exhausted')
        self.p['total_candidate_budget']=8
        self.p['queue_lengths']={'text':2,'image':2}
        self.assertEqual(resource_stop(self.p),'queues_exhausted')

    def test_missing_source_and_false_observed_depth_rejected(self):
        self.r['probe_source']=None
        with self.assertRaises(ValueError):next_action(self.r,self.p)
        self.p['observed_prefix_depths']['image']=3
        with self.assertRaises(ValueError):resource_stop(self.p)

    def test_routing_signals_remove_proxy_gain_without_mutating_input(self):
        raw={'image':{'unqueried_need_ids':[], 'ranks':[{'rank':3,'need_affinities':{'n':0.8},
             'prefix_proxy_gain':0.0,'outside_need_query_pool':False}]}}
        out=online_signals(raw)
        self.assertNotIn('prefix_proxy_gain',out['image']['ranks'][0])
        self.assertIn('prefix_proxy_gain',raw['image']['ranks'][0])
        self.assertFalse(out['image']['tail_recovery']['calibrated'])


if __name__=='__main__':unittest.main()
