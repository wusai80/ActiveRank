from copy import deepcopy
from pathlib import Path
import sys
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import mmqa_single_grok_scale36 as run
import prepare_mmqa_scale36_pool as sampling


def old_initial():
    q=next(q for q in run.load(run.old.SOURCE/'protocol.json')['questions'] if q['index']==17)
    return q,run.old.initial(q)


def test_failed_feedback_executes_last_plan_without_refunding_new_reads(tmp_path,monkeypatch):
    q,a=old_initial(); expected=run.commit_batch(a['state'],a['plan'],2)
    monkeypatch.setattr(run,'OUT',tmp_path)
    monkeypatch.setattr(run,'dynamic_payload',lambda *args: ({},{},{}))
    monkeypatch.setattr(run,'invoke',lambda *args: {})
    def reject(*args):raise ValueError('invalid model output')
    monkeypatch.setattr(run,'parse_allocation',reject)
    captures=[]
    def finish(q,arm,quotas,committed,turns,reason,recovery=None):
        captures.append((arm,quotas,committed,turns,recovery))
        run.write(tmp_path/'terminal'/arm/(q['qid']+'.json'),{'quotas':quotas})
    monkeypatch.setattr(run,'finish',finish)
    result=run.dynamic(q,{'dynamic_prompt':''},{},deepcopy(a))
    assert result['quotas']==a['plan']['quotas']
    assert captures[0][2]==expected['after'] and captures[0][3]==1
    assert captures[0][4]['further_feedback_calls']==0


def test_initial_failure_keeps_three_arms_identical(monkeypatch):
    monkeypatch.setattr(run,'resources',lambda:({'q':{'text':list(range(100)),'image_clip':list(range(100))}},None,None,None))
    captures=[]
    monkeypatch.setattr(run,'finish',lambda *args:captures.append(args))
    run.shared_fallback({'qid':'q'},'needs_contract_failure')
    assert {c[1] for c in captures}==set(run.ARMS)
    assert all(c[2]=={'text':6,'image':6} and c[3]=={'text':2,'image':2} and c[4]==0 for c in captures)


def test_control_failure_preserves_prior_stop():
    _,a=old_initial();a['plan']={'action':'stop','quotas':dict(run.INITIAL)}
    result=run.rethink_recovery(a,'feedback_contract_failure')
    assert result['quotas']==run.INITIAL and result['further_feedback_calls']==0


def test_new_selection_has_no_direct_resource_overlap_or_repeated_question():
    qs=run.load(sampling.OUT/'questions.json')
    seen=run.load(sampling.OUT/'exposure-registry.json')['prior_train_qids']
    train={q['qid']:q for q in sampling.records(sampling.ROOT/'data/mmqa/MMQA_train.jsonl.gz')}
    used=set().union(*(sampling.resources(train[q]) for q in seen));text=set()
    for q in qs:
        rs=sampling.resources(q);key=sampling.norm(q['question'])
        assert not rs & used and key not in text and q['qid'] not in seen
        used|=rs;text.add(key)
    assert len(qs)==36


def test_old_evidence_control_rejects_dynamic_history():
    q,a=old_initial();base=run.load(run.old.SOURCE/'inputs/G17GG.json')
    a['state']=run.load(run.old.OUT/'updates/D17R1.json')['allocation']['state']
    with pytest.raises(AssertionError):run.reconsideration_payload(base,a)
