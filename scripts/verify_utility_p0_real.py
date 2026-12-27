#!/usr/bin/env python3
"""Offline recomputation of visibility, frozen predictions, revisions and cost."""
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from activeprobe.backend import SYSTEM_PREFIX
from activeprobe.config import role_config
from activeprobe.data import sha256
from activeprobe.utility_measurement import check_answer,validate_predictions,write_new
from scripts.utility_p0_run_readouts import verify_lock
from scripts.utility_p0_real_calibration import OUT,QIDS,PREDICT_PROMPT,REVISION_PROMPT,revision_payload


def read(p):return json.loads(p.read_text())
def lines(p):return [json.loads(s) for s in p.read_text().splitlines()]


def verify():
    verify_lock(OUT,'preparation-lock.json');run=OUT/'run';verify_lock(run,'run-lock.json')
    for n,h in read(OUT/'code-lock.json').items():assert sha256(ROOT/n)==sha256(OUT/'snapshot'/n)==h
    original=ROOT/'outputs/utility-p0-compact-reader-completed-v1';verify_lock(original,'run-lock.json')
    source={s['q_id']:s for s in read(original/'states.json')};states={s['q_id']:s for s in read(OUT/'states.json')}
    assert set(states)==set(QIDS) and all(s==source[q] for q,s in states.items())
    seal=read(ROOT/'outputs/validation-locked-v1/seal.json');assert all(sha256(ROOT/n)==h for n,h in seal['files'].items())
    config=read(OUT/'config.json');requests=lines(run/'requests.jsonl');traces=lines(run/'events.jsonl')
    events=[e for row in traces for e in row['trace'] if e.get('llm_calls')]
    assert len(requests)==len(traces)==len(events)==63
    assert [r['kind'] for r in requests]==['predict']*6+['revise']*57
    reqids=[r['physical_request_id'] for r in requests];eventids=[e['request_id'] for e in events]
    assert len(set(reqids))==63 and reqids==eventids and None not in reqids
    output_by_id={e['request_id']:e['output'] for e in events}
    jobs=read(OUT/'jobs.json');responses=lines(run/'responses.jsonl');predictions=lines(run/'predictions.jsonl')
    assert len(predictions)==6 and {p['q_id'] for p in predictions}==set(QIDS)
    pred={p['q_id']:p['scores'] for p in predictions}
    locked=read(run/'prediction-lock.json')
    assert locked['predictions.jsonl']==sha256(run/'predictions.jsonl') and locked['states_sha256']==sha256(OUT/'states.json') and locked['prompts_sha256']==sha256(OUT/'prompts.json')
    forbidden={'gold_quotes','answer_short','answer_interleaved','img_description','original_reference','reference_status','required_units','expected_Q','api_key','authorization'}
    def check_fields(x):
        if isinstance(x,dict):
            assert not {str(k).lower() for k in x}&forbidden
            for v in x.values():check_fields(v)
        elif isinstance(x,list):
            for v in x:check_fields(v)
    for r in requests:check_fields(r['payload'])
    for r in requests[:6]:
        q=r['q_id'];assert r['payload']==states[q] and r['system']==SYSTEM_PREFIX+PREDICT_PROMPT
        validate_predictions(states[q],{'state_utility':pred[q]})
        assert output_by_id[r['physical_request_id']]=={'scores':pred[q]}
    assert len(jobs)==len(responses)==57 and len({j['job_id'] for j in jobs})==57
    for job,r,response in zip(jobs,requests[6:],responses):
        assert all(r[k]==v and response[k]==v for k,v in job.items())
        payload=revision_payload(states[job['q_id']],job['added_ids'])
        assert r['payload']==payload and r['system']==SYSTEM_PREFIX+REVISION_PROMPT
        assert response['status']=='ok' and response['answer']==output_by_id[r['physical_request_id']]
        check_answer(response['answer'],[o['quote_id'] for o in payload['observations']+payload['additional_evidence']])
    total=0;bykind={'predict':0,'revise':0}
    for req,event in zip(requests,events):
        assert event['accounting']=='usage_at_configured_rate_ceiling'
        cfg=role_config(config,event['role'])
        fee=((event['input_tokens']-event['cached_input_tokens'])*cfg['input_usd_per_million']+event['cached_input_tokens']*cfg['cached_input_usd_per_million']+event['output_tokens']*cfg['output_usd_per_million'])/1e6
        assert abs(fee-event['cost_usd_upper'])<1e-12
        total+=fee;bykind[req['kind']]+=fee
    summary=read(run/'summary.json');assert abs(total-summary['cost_usd_upper'])<1e-12 and total<=summary['max_run_usd']==.2
    verify_lock(OUT/'judging','packet-lock.json')
    packet=read(OUT/'judging/answers.json');assign={a['item_id']:a for a in read(OUT/'judging/private-assignments.json')};byjob={r['job_id']:r for r in responses}
    refs={r['q_id']:r['reference_id'] for r in read(OUT/'references.json')}
    assert len(packet)==len(assign)==63
    for a in packet:
        assert set(a)=={'item_id','reference_id','question','available_observations','answer'}
        private=assign[a['item_id']];state=states[private['q_id']]
        assert a['question']==state['question'] and a['reference_id']==refs[state['q_id']]
        if private['kind']=='initial':assert a['answer']==state['initial_answer'] and a['available_observations']==state['observations']
        else:
            r=byjob[private['job_id']];p=revision_payload(state,r['added_ids'])
            assert a['answer']==r['answer'] and a['available_observations']==p['observations']+p['additional_evidence']
    return {'prediction_calls':6,'revision_calls':57,'all_prediction_requests_precede_revisions':True,'unique_physical_requests':63,'all_answer_input_contexts_reconstructed':True,'original_A0_unchanged':True,'masked_packet_items_verified':63,'cost_usd_upper_recomputed':total,'cost_by_kind':bykind,'old_sealed_files_unchanged':len(seal['files']),'this_is':'Engineering provenance and accounting check; not independent answer-quality truth.'}


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();r=verify();write_new(a.out,r);print(json.dumps(r,indent=2))
