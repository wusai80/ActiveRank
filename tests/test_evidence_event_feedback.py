import json
from copy import deepcopy
from pathlib import Path
from activeprobe.evidence_event_feedback import next_feedback
from activeprobe.need_conditioned_online import plan

ROOT=Path(__file__).resolve().parents[1]


def fixture():
    cfg=json.loads((ROOT/'configs/need-conditioned-dependencies-v4.json').read_text())
    timing=json.loads((ROOT/'configs/evidence-event-feedback-v1.json').read_text())
    state=dict(observed_prefix_depths=dict(text=2,image=2),total_candidate_budget=30,
        records=[dict(id=s+str(i),source=s,rank=i,title=s+str(i)) for s in ('text','image') for i in (1,2)],
        requirements=[dict(id='N',kind='explicit_constraint',sources=['image'])],
        hypotheses=[dict(id='H',conditions=[dict(requirement_id='N',status='open',evidence_ids=[],note='missing')])])
    params=dict(hypotheses={'H':{'N':dict(source_affinity=dict(text='none',image='direct'),cue_channels=['table'],entity_titles=[])}})
    timeline={s:[dict(id=s+str(i),title=s+str(i),rank=i,action='read') for i in range(1,37)] for s in ('text','image')}
    return state,params,timeline,cfg,timing


def test_waits_for_visible_cue_and_preserves_semantics():
    s,p,t,c,g=fixture();t['image'][10]['scope_match']=True;old=deepcopy(s)
    result=next_feedback(s,p,plan(s,p,t,c),t,0,g)
    assert result['reason']=='new_native_routing_cue'
    assert result['commit']['state']['observed_paid_counts']==dict(text=2,image=11)
    assert result['commit']['state']['hypotheses']==s['hypotheses'] and s==old
    assert result['cue_events'][0]['id']=='image11'


def test_repeated_title_and_free_skips_do_not_trigger():
    s,p,t,c,g=fixture()
    t['image'][2].update(title='image1',scope_match=True)
    t['image'][3].update(action='near_discard',scope_match=True)
    t['image'][4].update(action='exact_alias',representative='image1',scope_match=True)
    result=next_feedback(s,p,plan(s,p,t,c),t,0,g)
    assert result['reason']=='remaining_budget_checkpoint'
    assert result['commit']['new_paid']==17
    assert result['commit']['state']['observed_paid_counts']==dict(text=2,image=19)
    assert result['commit']['state']['observed_scan_depths']==dict(text=2,image=21)


def test_irrelevant_source_or_disabled_cue_does_not_trigger():
    s,p,t,c,g=fixture();p['hypotheses']['H']['N']['cue_channels']=[]
    t['image'][2]['scope_match']=True
    result=next_feedback(s,p,plan(s,p,t,c),t,0,g)
    assert result['reason']=='remaining_budget_checkpoint'


def test_two_call_cap_finishes_without_any_request():
    s,p,t,c,g=fixture();t['image'][3]['scope_match']=True
    result=next_feedback(s,p,plan(s,p,t,c),t,2,g)
    assert result['action']=='finish' and not result['model_call_required']
    assert sum(result['commit']['state']['observed_paid_counts'].values())==30


def test_cue_on_final_record_does_not_cause_useless_review():
    s,p,t,c,g=fixture();s['total_candidate_budget']=6;t['image'][3]['scope_match']=True
    result=next_feedback(s,p,plan(s,p,t,c),t,0,g)
    assert result['action']=='finish' and not result['model_call_required']


def test_no_labels_used_to_choose_timing():
    s,p,t,c,g=fixture();t['image'][9]['scope_match']=True
    before=next_feedback(s,p,plan(s,p,t,c),t,0,g)
    for rows in t.values():
        for r in rows:r['gold_support']=True;r['oracle_required_rank']=3
    after=next_feedback(s,p,plan(s,p,t,c),t,0,g)
    assert before==after
