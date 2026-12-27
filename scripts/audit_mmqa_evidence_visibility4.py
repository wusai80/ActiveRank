"""Audit frozen paired packets, actual transport and independently reconstructed coverage."""
import gzip
import json
from collections import Counter
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
import mmqa_evidence_visibility4 as run


def main():
    out=run.OUT;load=run.load;proto=load(out/'protocol.json');run.verify(proto)
    assert load(out/'status.json')['status']=='complete'
    assert load(out/'inference-lock.json')=={p.name:run.native.sha(p) for p in (out/'terminal').glob('*.json')}
    results={r['job']:r for r in load(out/'results.json')}
    ids={j['qid'] for j in proto['jobs']}
    with gzip.open(ROOT/'data/mmqa/MMQA_train.jsonl.gz','rt') as f:
        gold={q['qid']:q['supporting_context'] for line in f if (q:=json.loads(line))['qid'] in ids}
    forbidden={'answers','supporting_context','intermediate_answers','pseudo_language_question','wiki_entities_in_answers',
               'gold','ideal_quotas','covered','classification','proof','initial_requirements','original_total_quotas'}
    def recursive(x):
        if isinstance(x,dict):
            assert not forbidden&x.keys()
            for v in x.values():recursive(v)
        elif isinstance(x,list):
            for v in x:recursive(v)
    images=Counter();usage={s:Counter() for s in ('full','metadata_only')};coverage=Counter();checks=0;source_checks=0
    run.native.command=run.command
    for j in proto['jobs']:
        job=j['job'];mode=j['mode'];folder=out/'inputs'/job;data=load(folder/'input.json');recursive(data)
        assert data['evidence_visibility']==mode
        req=load(out/'calls'/job/'request.json');rec=load(out/'calls'/job/'validated.json')
        replay=run.native.validate_trace(out/'calls'/job/'stdout.jsonl',folder,False)
        assert replay['response']==rec['response'] and replay['usage']==rec['usage']
        assert req['core_prompt']==run.PROMPT.read_text()
        assert req['submitted_prompt']==req['core_prompt']+run.native.NATIVE+'\nattachment_order='+json.dumps(req['attachment_order'])+'\n<input.json>\n'+req['input_text']+'\n</input.json>\n'
        assert req['model']==proto['model'] and req['effort']==proto['effort']
        spec=load(out/'prepared'/f'{job}.json');t=load(out/'terminal'/f'{job}.json')
        paid={r['id'] for r in data['paid_metadata']}
        assert paid==set(spec['checkpoint']['text'])|set(spec['checkpoint']['image'])
        assert len(paid)==sum(data['already_paid_counts'].values())==8
        assert data['remaining_budget']==22 and data['total_paid_budget']==30
        for r in data['paid_metadata']:assert set(r)=={'id','library','title','rank'}
        for rows in data['remaining_metadata'].values():
            assert not paid&{r['id'] for r in rows}
            for r in rows:assert set(r)<={'id','title','rank','scope_match','question_match','cross_source_match'}
        for d in data['documents']:
            assert set(d)<=({'id','library','title','content'} if d['id']=='C01' else {'id','library','title','rank','content'})
        if mode=='metadata_only':
            assert not data['images'] and not list(folder.glob('*.png'))
            assert all('content' not in d for d in data['documents'] if d['id']!='C01')
        else:
            assert all('content' in d for d in data['documents'])
            assert len(data['images'])==data['already_paid_counts']['image']
        try:run.validate(rec['response'],run.structural_view(data))
        except Exception:assert t['failure']
        else:assert not t['failure']
        images[mode]+=len(data['images']);usage[mode].update(rec['usage'])
        for m,sel in t['methods'].items():
            complete=True
            for s in ('text','image'):
                read=sel['details'][s]['read_ids'];byid={r['id']:r for r in spec['timeline'][s]}
                assert len(read)==len(set(read))==sel['paid_counts'][s]
                assert set(spec['checkpoint'][s])<=set(read)
                assert all(byid[i]['action']=='read' for i in read)
                docs={byid[i]['doc_id'] for i in read}
                docs.update(r['doc_id'] for r in byid.values() if r['action']=='exact_alias' and r['representative'] in read)
                assert docs==set(sel['selected_doc_ids'][s]);source_checks+=1
                needed={e['doc_id'] for e in gold[j['qid']] if e['doc_part']==s}
                assert sorted(needed-docs)==results[job]['outcomes'][m]['missing'][s]
                complete &= needed<=docs
            assert sum(sel['paid_counts'].values())<=30
            assert complete==results[job]['outcomes'][m]['covered'];checks+=1
            coverage[mode,m]+=complete
    for pair in proto['pairs']:
        n=pair['pair'];f=load(out/'inputs'/f'P{n:02}F'/'input.json');m=load(out/'inputs'/f'P{n:02}M'/'input.json')
        assert run.stripped_view(f)==run.stripped_view(m)
    starts=sorted(load(p)['started_unix'] for p in (out/'calls').glob('*/started.json'))
    assert len(starts)==len(list((out/'calls').glob('*/validated.json')))==8
    assert all(b-a>=15 for a,b in zip(starts,starts[1:]))
    summary=load(out/'summary.json')
    for mode in usage:
        assert dict(usage[mode])==summary['modes'][mode]['usage']
        for m,v in summary['modes'][mode]['coverage'].items():assert v==coverage[mode,m]
    report=dict(calls=8,retries=0,paired_input_equality=True,input_and_terminal_hashes_verified=True,
        packet_allowlists_verified=True,actual_native_transport_verified=True,image_exposures=dict(images),
        independent_coverage_checks=checks,source_ledger_checks=source_checks,usage={s:dict(u) for s,u in usage.items()},
        semantic_review='See interpretation.json; citation identifiers alone do not establish entailment.')
    run.write(out/'completion-audit.json',report);print(json.dumps(report,indent=2))


if __name__=='__main__':main()
