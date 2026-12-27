import copy
import pytest
from test_conditioned_prefix_budget import fixture
from activeprobe.mmqa_conditioned_adapter import fixed_parameters
from activeprobe.conditioned_retrieval_plan import plan_static


def test_open_computation_does_not_pin_retrieval_bottleneck_at_zero():
    s,p,v,c=fixture();v['image'][0]['table_match_count']=1
    baseline=plan_static(s,p,v,c)
    s['requirements'].append({'id':'count','kind':'computation','sources':[]})
    s['hypotheses'][0]['conditions'].append({'requirement_id':'count','status':'open','evidence_ids':[]})
    p=fixed_parameters(s);before=copy.deepcopy(s)
    r=plan_static(s,p,v,c)
    assert r['steps'][0]['selected']['utility_gain']==pytest.approx(baseline['steps'][0]['selected']['utility_gain'])
    assert r['quotas']==baseline['quotas']
    assert 'count' not in r['steps'][0]['selected']['predicted_coverage']['h']
    assert s==before


def test_open_and_compute_status_have_identical_retrieval_scores():
    s,p,v,c=fixture();v['image'][1]['table_match_count']=1
    s['requirements'].append({'id':'count','kind':'computation','sources':[]})
    s['hypotheses'][0]['conditions'].append({'requirement_id':'count','status':'open','evidence_ids':[]})
    p=fixed_parameters(s);opened=plan_static(s,p,v,c)
    s['hypotheses'][0]['conditions'][-1]['status']='compute'
    computed=plan_static(s,p,v,c)
    assert opened['steps']==computed['steps'] and opened['quotas']==computed['quotas']


def test_fix_does_not_relabel_pure_computation_as_observed_success():
    s,p,v,c=fixture();s['hypotheses'][0]['conditions'][0].update(status='supported',evidence_ids=['image1'])
    s['requirements'].append({'id':'count','kind':'computation','sources':[]})
    s['hypotheses'][0]['conditions'].append({'requirement_id':'count','status':'open','evidence_ids':[]})
    r=plan_static(s,fixed_parameters(s),v,c)
    assert r['action']=='review'
    assert s['hypotheses'][0]['conditions'][-1]['status']=='open'
