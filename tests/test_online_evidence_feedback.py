import json
from copy import deepcopy
from pathlib import Path
import pytest
from activeprobe.need_conditioned_online import plan
from activeprobe.online_evidence_feedback import commit, accept_feedback


def fixture():
    cfg = json.loads((Path(__file__).resolve().parents[1] / 'configs/need-conditioned-dependencies-v4.json').read_text())
    state = dict(observed_prefix_depths=dict(text=2, image=2), total_candidate_budget=8,
        records=[dict(id=s+str(i), source=s, rank=i, title=s+str(i)) for s in ('text', 'image') for i in (1,2)],
        requirements=[dict(id='N', kind='explicit_constraint', sources=['image'])],
        hypotheses=[dict(id='H', conditions=[dict(requirement_id='N', status='open', evidence_ids=[], note='missing')])])
    params = dict(hypotheses={'H': {'N': dict(source_affinity=dict(text='none', image='direct'), cue_channels=['table'], entity_titles=[])}})
    rows = {s: [dict(id=s+str(i), rank=i, title=s+str(i), action='read') for i in range(1,13)] for s in ('text','image')}
    rows['image'][2]['action'] = 'near_discard'
    return state, params, rows, cfg


def test_sparse_commit_counts_only_actual_reads_and_preserves_prior_evidence():
    s,p,t,c = fixture(); old = deepcopy(s)
    result = plan(s,p,t,c)
    observed = commit(s,result,t,2)
    assert observed['state']['observed_scan_depths'] == dict(text=2,image=5)
    assert observed['state']['observed_paid_counts'] == dict(text=2,image=4)
    assert observed['new_evidence_ids'] == ['image4','image5']
    assert s == old
    later = plan(observed['state'],p,t,c)
    assert later['paid_counts'] == dict(text=2,image=6)
    assert later['scan_depths']['image'] == 7
    assert 'image3' not in later['selected_evidence_ids']['image']


def response(state, params):
    return dict(hypotheses=[dict(id='H', interpretation='a candidate', priority='protected',
        conditions=[dict(requirement_id='N',status='open',evidence_ids=[],note='not yet known')])],
        parameters=params, acquisition=[dict(hypothesis_id='H',requirement_id='N',mode='missing',cached_facts=[],
            blocked_by=[],source_priority=dict(image='normal'),rationale='more evidence needed')],answer_consistent=False)


def test_unread_title_cannot_become_observed_support():
    s,p,t,c=fixture(); out=response(s,p)
    out['hypotheses'][0]['conditions'][0].update(status='supported', evidence_ids=['MI26'])
    with pytest.raises(AssertionError): accept_feedback(s,dict(documents=[],routing_preview=t),out)


def test_valid_feedback_preserves_paid_history_and_frozen_requirements():
    s,p,t,c=fixture(); out=response(s,p)
    updated=accept_feedback(s,dict(documents=[],routing_preview=t),out)
    assert updated['state']['records']==s['records']
    assert updated['state']['requirements']==s['requirements']
    assert updated['acquisition']['validated_against_observed_evidence']


def test_open_need_cannot_exclude_all_retrievable_sources():
    s,p,t,c=fixture(); out=response(s,deepcopy(p))
    out['parameters']['hypotheses']['H']['N']['source_affinity']['image']='none'
    with pytest.raises(AssertionError): accept_feedback(s,dict(documents=[],routing_preview=t),out)
