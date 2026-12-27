import copy
import pytest
from test_conditioned_prefix_budget import fixture
from activeprobe.conditioned_static_plan import plan_static
from activeprobe.mmqa_parameter_contract import parse_parameters


def test_static_forecast_fills_cap_without_faking_observed_support():
    s,p,v,c=fixture();v['image'][1]['table_match_count']=1
    before=copy.deepcopy((s,p,v,c));result=plan_static(s,p,v,c)
    assert result['action']=='read_planned_prefixes'
    assert sum(result['quotas'].values())==8
    assert result['steps'][0]['selected']['end_rank']==4
    assert sum(x['selected']['raw_cost'] for x in result['steps'])==4
    assert (s,p,v,c)==before
    for step in result['steps']:
        a=step['selected'];assert a['start_rank']==step['planned_depths_before'][a['source']]+1
        assert a['raw_cost']>0


def test_forecast_saturation_does_not_stop_static_plan():
    s,p,v,c=fixture();c['feature_weights']=dict(rank_affinity=0,scope_match=1,cross_source_match=0)
    v['image'][0]['table_match_count']=1
    r=plan_static(s,p,v,c)
    assert r['steps'][0]['selected']['predicted_coverage']['h']['n']==1
    assert sum(r['quotas'].values())==8
    assert any(x['reason']=='zero_proxy_explore_one_not_sufficiency' for x in r['steps'])


def test_actual_sufficiency_allows_early_static_stop():
    s,p,v,c=fixture();s['hypotheses'][0]['conditions'][0].update(status='supported',evidence_ids=['image1'])
    r=plan_static(s,p,v,c)
    assert r['action']=='stop' and sum(r['quotas'].values())==4


def contract_fixture():
    s,p,v,c=fixture()
    needs=[dict(s['requirements'][0],question_span='color',relation='color of object')]
    payload={'question':'What color?', 'frozen_requirements':needs,
        'observed_prefix_depths':s['observed_prefix_depths'],'queue_lengths':s['queue_lengths'],
        'total_candidate_budget':8,
        'documents':[dict(r,library='text') for r in s['records'] if r['source']=='text'],
        'images':[dict(r,library='image') for r in s['records'] if r['source']=='image']}
    p['provenance']='fresh_llm_parameters'
    response={'answers':[],'evidence_ids':[],'insufficient_evidence':True,'requirements':needs,
        'hypotheses':[{'id':'h','interpretation':'object','priority':'protected','priority_reason':'only reading','anchor_ids':[],
            'conditions':[dict(s['hypotheses'][0]['conditions'][0],note='not established')]}],
        'source_decisions':{m:{'open_hypotheses':['h'],'recovery_reason':'need color'} for m in ('text','image')},
        'allocation_reason':'Find color evidence','parameters':p,'parameter_reasons':{'h':{'n':'Both can supply color information.'}}}
    return payload,response,v,c


def test_fresh_parameter_contract_accepts_ordinal_parameters():
    payload,r,v,c=contract_fixture();s,p=parse_parameters(payload,r,v,c)
    assert p['provenance']=='fresh_llm_parameters' and s['requirements']==payload['frozen_requirements']


@pytest.mark.parametrize('key,value',[('quotas',{'text':2,'image':6}),('scores',[1,2]),('action','read_next')])
def test_model_cannot_smuggle_quota_or_per_record_scores(key,value):
    payload,r,v,c=contract_fixture();r[key]=value
    with pytest.raises(ValueError):parse_parameters(payload,r,v,c)


def test_parameter_binding_and_support_are_not_interchangeable():
    payload,r,v,c=contract_fixture()
    r['parameters']['hypotheses']['h']['n']['entity_titles']=['image4']
    parse_parameters(payload,r,v,c)
    r['hypotheses'][0]['conditions'][0].update(status='supported',evidence_ids=['MI04'])
    with pytest.raises(ValueError):parse_parameters(payload,r,v,c)
