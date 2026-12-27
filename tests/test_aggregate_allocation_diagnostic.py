import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('allocation_audit',ROOT/'scripts/audit_mmqa_aggregate30.py')
audit = importlib.util.module_from_spec(spec); spec.loader.exec_module(audit)


def fixture():
    timelines = {s:[dict(id=f'{prefix}{i:02d}',doc_id=f'{prefix}-doc-{i}',rank=i,title=f'{s} distinct {i}',action='read')
        for i in range(1,37)] for s,prefix in [('text','T'),('image','I')]}
    cp={s:[r['id'] for r in rows[:4]] for s,rows in timelines.items()}
    cfg=dict(metadata_horizon=36,repeat_title_discount=.25,exploration_weight=.2,
        scope_weight=.4,cross_source_weight=.2,rank_weight=.2,rank_offset=60)
    return timelines,cp,cfg


def test_allocation_opportunity_holds_candidate_order_fixed():
    t,cp,c=fixture()
    r=audit.frozen_order_bound(t,cp,[],c,{'text':{'T-doc-20'},'image':{'I-doc-5'}},{'text':15,'image':15})
    assert r['required_paid']=={'text':20,'image':5}
    assert r['allocation_opportunity'] and not r['fixed_quota_feasible']
    r=audit.frozen_order_bound(t,cp,[dict(id='T20',decision='prioritize')],c,
        {'text':{'T-doc-20'},'image':{'I-doc-5'}},{'text':15,'image':15})
    assert r['required_paid']=={'text':5,'image':5} and not r['allocation_opportunity']


def test_aliases_and_irrevocable_checkpoint_in_diagnostic():
    t,cp,c=fixture();t['image'][30].update(action='exact_alias',representative='I02')
    r=audit.frozen_order_bound(t,cp,[],c,{'text':{'T-doc-20'},'image':{'I-doc-31'}},{'text':15,'image':15})
    assert r['required_paid']=={'text':20,'image':4}
    t['text'][19]['action']='low_match_discard'
    r=audit.frozen_order_bound(t,cp,[],c,{'text':{'T-doc-20'},'image':{'I-doc-31'}},{'text':15,'image':15})
    assert not r['dynamic_feasible'] and r['required_paid']['text'] is None
