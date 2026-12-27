"""Offline one-step scheduling audits at frozen historical semantic states.

Alternative checkpoints get no reused later model response. This is not an
on-policy dynamic rollout and cannot establish new allocation/QA effectiveness.
"""
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from activeprobe.evidence_event_feedback import next_feedback
from activeprobe.online_evidence_feedback import commit
from activeprobe.need_conditioned_online import plan

SOURCE=ROOT/'outputs/mmqa-wide64-dynamic-20261124'
OUT=ROOT/'outputs/mmqa-event-feedback-schedule-20261125'
CONFIG=ROOT/'configs/evidence-event-feedback-v1.json'


def load(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(name,obj):
    with (OUT/name).open('x') as f:json.dump(obj,f,ensure_ascii=False,indent=2);f.write('\n')


def old_schedule(state,planned,timeline,batch):
    c=commit(state,planned,timeline,batch)
    review=c['new_paid']>0 and sum(c['state']['observed_paid_counts'].values())<state['total_candidate_budget']
    return dict(action='review' if review else 'finish',reason='frozen_fixed_batch',commit=c,
        model_call_required=review,semantic_state_changed=False,cue_events=[])


def main():
    assert not OUT.exists();OUT.mkdir()
    p=load(SOURCE/'protocol.json');cfg=load(CONFIG)
    pins=[Path(__file__),CONFIG,ROOT/'activeprobe/evidence_event_feedback.py',
        ROOT/'activeprobe/online_evidence_feedback.py',ROOT/'activeprobe/need_conditioned_online.py',
        SOURCE/'protocol.json',SOURCE/'inference-lock.json']
    states=[];excluded=[]
    for q in p['questions']:
        f=SOURCE/'initial'/(q['qid']+'.json')
        if not f.exists():excluded.append(q['index']);continue
        tf=SOURCE/'timelines'/(q['qid']+'.json');pf=SOURCE/'static-plans'/(q['qid']+'.json')
        states.append(dict(question=q,stage='initial',feedback_used=0,old_batch=2,
            allocation=load(f),timeline=load(tf),plan=load(pf)))
        pins.extend([f,tf,pf])
        cf=SOURCE/'checkpoints'/f"W{q['index']:02d}F1.json"
        if cf.exists():
            a=load(cf);pins.append(cf)
            states.append(dict(question=q,stage='historical_after_first_feedback',feedback_used=1,old_batch=6,
                allocation=a['allocation'],timeline=a['timeline'],plan=a['plan']))
    write('protocol.json',dict(new_llm_calls=0,config=cfg,assigned_questions=64,
        initial_state_exclusions=excluded,initial_states=sum(s['stage']=='initial' for s in states),
        qualification='Post-hoc scheduling candidate on exposed data. All valid historical states included. Each state is an independent one-step timing audit, not a connected new trajectory. No historical response is reused at a changed checkpoint; no new allocation success or savings claimed.',
        scope='Only feedback timing changes. Original v4 weights/reserves and all filters unchanged. Gold used after schedule lock only for diagnostic visibility.',
        input_hashes={str(f):sha(f) for f in pins}))
    schedules=[]
    for s in states:
        a=s['allocation'];original=s['plan'];timeline=s['timeline']
        assert plan(a['state'],a['parameters'],timeline,p['config'],a['acquisition'],a['priorities'])==original
        event=next_feedback(a['state'],a['parameters'],original,timeline,s['feedback_used'],cfg)
        fixed=old_schedule(a['state'],original,timeline,s['old_batch'])
        for result in (event,fixed):
            after=result['commit']['state'];before=a['state'].get('observed_paid_counts',a['state']['observed_prefix_depths'])
            assert all(after['observed_paid_counts'][source]>=before[source] for source in before)
            assert sum(after['observed_paid_counts'].values())<=30
            assert after['requirements']==a['state']['requirements'] and after['hypotheses']==a['state']['hypotheses']
        if event['action']=='review':
            assert event['remaining_paid']>=cfg['minimum_remaining_paid']
            assert s['feedback_used']<cfg['max_feedback_calls']
        schedules.append(dict(**s['question'],stage=s['stage'],feedback_used=s['feedback_used'],
            initial_record_ids=[r['id'] for r in a['state']['records']],event=event,fixed=fixed))
    write('schedules.json',schedules);write('schedule-lock.json',dict(schedules_sha256=sha(OUT/'schedules.json')))
    ids={q['qid'] for q in p['questions']}
    with gzip.open(ROOT/'data/mmqa/MMQA_train.jsonl.gz','rt') as stream:
        labels={q['qid']:q['supporting_context'] for line in stream if (q:=json.loads(line))['qid'] in ids}
    ranks=load(ROOT/'outputs/mmqa-wide64-pool-20261124/rankings.json')
    results=[]
    for r in schedules:
        methods={}
        gold={s:{e['doc_id'] for e in labels[r['qid']] if e['doc_part']==s} for s in ('text','image')}
        for name in ('fixed','event'):
            result=r[name];st=result['commit']['state'];record_map={x['id']:x for x in st['records'] if x['source'] is not None}
            ids={eid: ranks[r['qid']]['image_clip' if x['source']=='image' else 'text'][x['rank']-1] for eid,x in record_map.items()}
            picked=set(ids.values());new=set(result['commit']['new_evidence_ids'])
            novel_gold={s:sorted(gold[s]&{ids[eid] for eid in new if eid in ids}) for s in gold}
            methods[name]=dict(action=result['action'],reason=result['reason'],paid=st['observed_paid_counts'],
                new_paid=result['commit']['new_paid'],remaining=30-sum(st['observed_paid_counts'].values()),
                has_new_annotated_support=any(novel_gold.values()),
                all_support_visible=all(gold[s]<=picked for s in gold),cue_events=result['cue_events'])
        results.append(dict(index=r['index'],qid=r['qid'],stage=r['stage'],methods=methods))
    summary={}
    for stage in ('initial','historical_after_first_feedback'):
        subset=[r for r in results if r['stage']==stage]
        summary[stage]=dict(n=len(subset),methods={name:dict(
            review_points=sum(r['methods'][name]['action']=='review' for r in subset),
            reasons=dict(Counter(r['methods'][name]['reason'] for r in subset)),
            review_with_new_annotated_support=sum(r['methods'][name]['action']=='review' and r['methods'][name]['has_new_annotated_support'] for r in subset),
            mean_new_paid_at_review=round(sum(r['methods'][name]['new_paid'] for r in subset if r['methods'][name]['action']=='review')/max(1,sum(r['methods'][name]['action']=='review' for r in subset)),2)) for name in ('fixed','event')},
            changed_review_positions=sum(r['methods']['fixed']['action']!=r['methods']['event']['action'] or r['methods']['fixed']['paid']!=r['methods']['event']['paid'] for r in subset))
    summary.update(new_llm_calls=0,new_dynamic_coverage_measured=False,
        q25=[r for r in results if r['index']==25],
        interpretation='Gold visibility is diagnostic only. Event batches can be larger, so higher visibility does not establish better efficiency or better subsequent LLM allocation.')
    write('results.json',results);write('summary.json',summary)
    for name,digest in load(OUT/'protocol.json')['input_hashes'].items():assert sha(Path(name))==digest
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
