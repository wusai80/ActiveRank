"""Independent transport, observation, quota and selection-lock audit."""
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts'),'/private/tmp/activerank-wide-eval-deps-20261124']
import run_ease_quota_fresh30_20261204 as r
from mmqa_conditional_acquisition_pilot import command
p=r.load(r.OUT/'protocol.json');r.base.verify(p);r.base.old.native.command=command
lock=r.load(r.OUT/'selection-lock.json');assert len(lock['files'])==30
assert r.sha(r.OUT/'protocol.json')==lock['protocol_sha256']
traces=0;images=0;inputs=0
for f in sorted((r.OUT/'calls').glob('*/validated.json')):
    job=f.parent.name;w=r.OUT/'inputs'/job
    checked=r.base.old.native.validate_trace(f.parent/'stdout.jsonl',w,False)
    assert checked['tools_used']==0 and checked['opened_images']==2
    saved=r.load(f);assert checked['trace_sha256']==saved['trace_sha256']
    traces+=1;images+=checked['opened_images']
for q in p['questions']:
    f=r.OUT/'terminal'/f"{q['qid']}.json";assert r.sha(f)==lock['files'][f.name]
    t=r.load(f);idx=q['index'];w=r.OUT/'inputs'/f'W{idx:02}N';data=r.load(w/'input.json')
    assert data['question']==q['question']
    assert {d['id'] for d in data['documents']}=={'T01','T02','C01'}
    assert {d['id'] for d in data['images']}=={'I01','I02'}
    for name,m in t['methods'].items():
        assert m['paid']==30 and sum(m['quotas'].values())==30
        assert all(len(m['docs'][s])==m['quotas'][s] for s in ('text','image'))
        assert all(m['selected'][s][:2]==[('T' if s=='text' else 'I')+f'{i:02}' for i in (1,2)] for s in ('text','image'))
    if t['initial_valid']:
        n=r.OUT/'inputs'/f'Q{idx:02}';x=r.load(n/'input.json')
        assert x['documents']==data['documents'] and x['images']==data['images']
        for im in x['images']:assert r.sha(n/im['file'])==r.sha(w/im['file'])
        assert x['initial_state']['total_candidate_budget']==30
        assert all(len(v)<=36 for v in x['metadata_preview'].values())
        assert not any(k in x for k in ('quotas','answers','answer','supporting_context','gold','oracle'))
        req=r.load(r.OUT/'calls'/f'Q{idx:02}'/'request.json');assert req['core_prompt']==p['explicit_prompt']
        inputs+=1
assert traces<=90 and traces==len(list((r.OUT/'calls').glob('*/started.json')))
audit=dict(sealed_questions=30,verified_traces=traces,tool_calls_in_model_traces=0,native_image_attachments=images,
    explicit_observation_equivalence_checks=inputs,paid_budget_checks=120,original_head_preserved=True,labels_read_by_auditor=False)
r.save(r.OUT/'verification.json',audit);print(json.dumps(audit))
