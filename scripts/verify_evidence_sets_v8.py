#!/usr/bin/env python3
"""Additional independent offline accounting and provenance verification for v8."""
import json
import hashlib
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from activeprobe.config import role_config
from activeprobe.data import sha256
from activeprobe.utility_measurement import check_answer,write_new
from scripts.evidence_sets_v8_run import OUT,read,lines,validate_review
from scripts.utility_p0_run_readouts import verify_lock

def verify():
    r=OUT/'run';requests=lines(r/'requests.jsonl');logs=lines(r/'events.jsonl');config=read(OUT/'config.json')
    original={s['q_id']:s for s in read(OUT/'states-without-answers.json')};states={s['q_id']:s for s in read(r/'states.json')}
    cost=0.;kind_cost={};outputs={};input_tokens=output_tokens=0
    forbidden={'gold_quotes','answer_short','answer_interleaved','img_description','original_reference','reference_status','required_units','expected_q','api_key','authorization','group'}
    def no_labels(obj):
        if isinstance(obj,dict):
            assert not {str(k).lower() for k in obj}&forbidden
            for v in obj.values():no_labels(v)
        elif isinstance(obj,list):
            for v in obj:no_labels(v)
    for req,log in zip(requests,logs):
        no_labels(req['payload']);events=[e for e in log['trace'] if e.get('llm_calls')];assert len(events)==1
        e=events[0];assert req['request_id']==e['request_id'];assert e['accounting']=='usage_at_configured_rate_ceiling'
        cfg=role_config(config,e['role']);fee=((e['input_tokens']-e['cached_input_tokens'])*cfg['input_usd_per_million']+e['cached_input_tokens']*cfg['cached_input_usd_per_million']+e['output_tokens']*cfg['output_usd_per_million'])/1e6
        assert abs(fee-e['cost_usd_upper'])<1e-12
        cost+=fee;kind_cost[req['kind']]=kind_cost.get(req['kind'],0)+fee;input_tokens+=e['input_tokens'];output_tokens+=e['output_tokens']
        if 'output' in e:outputs[e['request_id']]=e['output']
    for req in requests[:4]:
        s=states[req['q_id']];assert {k:v for k,v in s.items() if k!='initial_answer'}==original[s['q_id']]
        assert s['initial_answer']==outputs[req['request_id']];check_answer(s['initial_answer'],[o['quote_id'] for o in s['observations']])
    for req,response in zip(requests[16:],lines(r/'responses.jsonl')):
        if response['status']=='ok':
            assert response['answer']==outputs[req['request_id']]
            check_answer(response['answer'],[o['quote_id'] for o in req['payload']['observations']+req['payload']['additional_evidence']])
    # Reconstruct original retrieval: candidate texts and image transcriptions
    # must be exact full-pool values, and the top-three ranking must match
    # the cached embeddings; no label-based candidate injection.
    from activeprobe.set_pilot_v8 import bm25,similarity
    full={str(row['q_id']):row['sources'] for row in read(OUT/'full-sources.json')};emb=read(OUT/'embeddings.json');ranks=read(OUT/'rankings.json')
    for q,s in original.items():
        sources=full[str(q)];by_id={c['quote_id']:c for c in sources};text=[c for c in sources if c['modality']=='text'];scores=bm25(s['question'],text)
        first=min(scores,key=lambda i:(-scores[i],i));assert s['observations']==[{'quote_id':first,'content':by_id[first]['content']}]
        for m in ('text','image'):
            ids=[c['quote_id'] for c in sources if c['modality']==m and c['quote_id']!=first]
            ranked=sorted(ids,key=lambda i:(-similarity(emb[str(q)]['question']['vector'],emb[str(q)][i]['vector']),i))[:3]
            assert ranked==ranks[str(q)][m]
        for c in s['candidates']:
            assert all(c[k]==by_id[c['quote_id']][k] for k in c)
    answers=read(OUT/'judging/answers.json');refs=read(OUT/'references.json');review_audit={}
    for tag in 'ab':
        f=OUT/'reviews'/tag;review=read(f/'grades.json');_,scores,bases,profiles=validate_review(review,answers,refs,sha256(f/'answer-release-lock.json'),read(f/'reference-check.json'))
        duplicates={};inconsistent=[]
        for a in answers:
            key=json.dumps({k:v for k,v in a.items() if k!='item_id'},sort_keys=True)
            if key in duplicates and profiles[a['item_id']]!=profiles[duplicates[key]]:inconsistent.append([duplicates[key],a['item_id']])
            duplicates[key]=a['item_id']
        review_audit[tag]={'exact_duplicate_contexts':len(answers)-len(duplicates),'inconsistent_duplicate_profiles':inconsistent,'uncertain_items':sum(v is None for v in scores.values())}
        assert not inconsistent,('identical answers graded differently',tag,inconsistent)
    assert abs(cost-read(r/'summary.json')['cost_usd_upper'])<1e-12
    return {'verified':True,'calls':len(requests),'cost_usd_upper_recomputed':cost,'cost_by_kind':kind_cost,'input_tokens':input_tokens,'output_tokens':output_tokens,
            'original_states_and_answers_verified':True,'retrieval_reconstructed_from_cached_full_pool_vectors':True,'no_reference_fields_in_requests':True,
            'duplicate_grade_checks':review_audit,'scope':'Provenance/accounting, not substantive correctness of every reviewer judgment.'}
if __name__=='__main__':
    x=verify();write_new(OUT/'extended-audit.json',x);print(json.dumps(x,indent=2))
