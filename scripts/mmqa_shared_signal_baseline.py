"""Compare frozen LLM quotas with ordinary allocation on the same16 questions."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import mmqa_need_signal_selector as parent
from activeprobe.shared_need_greedy import allocate
import activeprobe.shared_need_greedy as allocator
e=parent.e
OUT=ROOT/'outputs/mmqa-shared-signal-baseline-20261118'
WORK=Path('/private/tmp/activerank-mmqa-shared-signal-baseline-20261118')
PARENT=parent.OUT
PARENT_WORK=parent.WORK
LABELS=ROOT/'outputs/mmqa-fusion-v16'
ARMS=('llm','need_greedy','fixed_3_5')
save=parent.save
WHEEL=Path('/Users/wusai/Library/Caches/pip/wheels/3f/92/b7/eb4483edaab986632f586a777a6fcbef8d1fe0cb212b5f26a8/word2number-1.1-py3-none-any.whl')


def bind():
    e.OUT=OUT;e.WORK=WORK;e.save=save;e.transport.OUT=OUT
    sys.path.insert(0,str(WHEEL))


def jid(key):return hashlib.sha256(('shared-signal-v1:'+key).encode()).hexdigest()[:20]


def prepare():
    assert not OUT.exists();bind()
    for name,digest in e.load(PARENT/'delivery-manifest.json').items():assert e.sha(PARENT/name)==digest,name
    p=e.load(PARENT/'protocol.json');questions=p['questions'];jobs=e.load(PARENT/'selector-jobs.json')
    protocol={'questions':questions,'model':e.transport.MODEL,'reader_prompt':e.READER,'arms':list(ARMS),
        'scope':'Retrospective mechanism comparison on the exact same16 exposed queries/15 groups. Not independent confirmation; prior outcomes already known during baseline design. No new samples or weight search.',
        'primary':'LLM versus one predeclared ordinary marginal-gain-per-cost allocator using exactly the shared numeric note-match summaries; fixed3+5 is secondary. All prior labels and outcomes are excluded from allocator inputs.',
        'ordinary_rule':'Start2+2, retain preview. At each step consider extending ONE source to a subsequent supplied block endpoint4/6/8 within remaining cap8; choose maximum marginal need-match gain per additional raw record. Can jump over a zero-gain block. Need objective=sum(weight*max_source cumulative lexical increment), all existing note weights1. Exact tie-breaks: new source-specific anchor count/cost, historical log-CDF gain/cost, smaller cost, lexical source order. Stop only when no feasible positive gain or no budget. No joint quota-pair enumeration, no learned weights.',
        'fixed':'Text3/image5 was the cross-fit fixed quota in every original fold at8; no fitting to these16 outcomes.',
        'information':'Both approaches have the same heads, old LLM notes and numeric summaries available. Ordinary allocator uses numeric matches/anchor flags/priors; LLM can additionally interpret raw head pixels/text and note semantics. This is not a controlled isolation of numerical optimization ability alone.',
        'LLM_dependency':'Ordinary allocation still reuses LLM-generated notes. This tests the additional LLM ALLOCATION call, not eliminating LLMs from the whole pipeline.',
        'budget':'Same raw observation+reader cap8, and index metadata through8 per source16 records counted separately. Ordinary policy retains both heads whereas LLM can prune. Ordinary may use full cap while LLM may stop early; report actual cost.',
        'metrics':'Official EM/F1 primary; all-support secondary; original all16 denominator and unchanged strata. Report wins/losses and group uncertainty; no alias or prompt changes.',
        'cache':'Reuse exact same qid/context reader ONLY with matching model/prompt and byte-identical input/PNG files. New contexts get one fresh frozen-prompt reader; identical new contexts share a call. No hypothetical scores filled in for unmatched contexts.',
        'calls':'No new selectors. At most32 new reader contexts before dedup; no automatic retries. Reader phase size frozen after materialization, independent of answer outcomes.',
        'limits':['Exposed small enriched sample, not generalization evidence.','A good or bad ordinary baseline result alone cannot establish LLM necessity.','Critical lexical matching is not semantic fulfillment.','Past notes were generated using cross-fold priors; no supervised fitting here.'],
        'inputs':{str(x):e.sha(x) for x in [PARENT/'delivery-manifest.json',LABELS/'delivery-seal.json',e.RANKS,e.CATALOG,e.ASSETS/'image-receipts.json',ROOT/'outputs/mmqa-text-image-budget-20261117/statistical-reference-audit.json',WHEEL]},
        'code':{str(x):e.sha(x) for x in [Path(__file__).resolve(),Path(allocator.__file__),Path(e.__file__),Path(e.transport.__file__),ROOT/'scripts/m3doc_grok_evaluate.py']}}
    # Freeze policy definition before computing allocations or loading labels.
    save(OUT/'protocol.json',protocol)
    mappings=[];allocations=[]
    previous=e.load(PARENT/'evaluation/results.json')
    for question in questions:
        qid=question['qid'];job=next(j for j in jobs if j['qid']==qid and j['arm']=='notes_plus_matches')
        payload=e.load(PARENT/'inputs'/f"{job['job_id']}.json")
        ordinary=allocate(payload)
        original=next(r for r in previous if r['qid']==qid and r['arm']=='notes_plus_matches')
        choices={'llm':original['quotas'],'need_greedy':ordinary['quotas'],'fixed_3_5':{'text':3,'image':5}}
        allocations.append({'qid':qid,'ordinary':ordinary,'quotas':choices,'selector_input_sha256':e.sha(PARENT/'inputs'/f"{job['job_id']}.json")})
        for arm,quota in choices.items():
            e.validate_quota(quota,{'text':2,'image':2})
            mappings.append({'qid':qid,'arm':arm,'quotas':quota,'old_note_call':job['old_note_call'],
                'old_selector_call':job['job_id'] if arm=='llm' else None})
    save(OUT/'allocations-no-labels.json',allocations)
    save(OUT/'allocation-lock.json',{'sha256':e.sha(OUT/'allocations-no-labels.json'),'parameter_search':False,'new_selectors':0})
    # Full local labels remain audit-only, never sent to reader workspaces.
    seal=e.load(LABELS/'delivery-seal.json')['artifact_files'];labels={}
    for q in questions:
        path=LABELS/'labels'/f"{q['qid']}.json"
        assert e.sha(path)==seal[str(path.relative_to(ROOT))]
        labels[q['qid']]=e.load(path)
    save(OUT/'labels-audit-only.json',labels)
    cache={}
    for r in previous:
        sig=json.dumps([r['qid'],r['selected_doc_ids']])
        cache[sig]={'root':str(PARENT),'work':str(PARENT_WORK),'call_id':r['reader_call']}
    assert p['model']==e.transport.MODEL and p['reader_prompt']==e.READER
    qtext={q['qid']:q['question'] for q in questions};newjobs={}
    for m in mappings:
        payload,files,ids=e.evidence(m['qid'],m['quotas'],reader=True);payload['question']=qtext[m['qid']]
        sig=json.dumps([m['qid'],ids]);job=jid(sig);e.packet(job,payload,files)
        if sig in cache:
            ref=cache[sig];old=Path(ref['work'])/ref['call_id']
            assert {f.name:e.sha(f) for f in old.iterdir()}==e.load(OUT/'workspace-locks'/f'{job}.json')
        else:
            ref={'root':str(OUT),'work':str(WORK),'call_id':job};cache[sig]=ref;newjobs[job]={'job_id':job}
        m.update(reader=ref,materialized_job=job,selected_doc_ids=ids)
    save(OUT/'reader-mappings.json',mappings);save(OUT/'reader-jobs.json',list(newjobs.values()))
    coverage={arm:sum({s.split(':')[1] for s in labels[m['qid']]['support_ids']}<=set(m['selected_doc_ids']) for m in mappings if m['arm']==arm) for arm in ARMS}
    save(OUT/'coverage-diagnostic.json',{'n':16,'all_support':coverage,'new_readers':len(newjobs),'warning':'Coverage is not answer accuracy; all rows retained regardless of outcome.'})
    save(OUT/'prepared-manifest.json',{str(f.relative_to(OUT)):e.sha(f) for f in OUT.rglob('*') if f.is_file()})
    print(json.dumps({'prepared':True,'coverage':coverage,'new_readers_needed':len(newjobs)}),flush=True)


def receipt(ref):return e.load(Path(ref['root'])/'calls'/ref['call_id']/'validated.json')


def evaluate():
    maps=e.load(OUT/'reader-mappings.json');labels=e.load(OUT/'labels-audit-only.json')
    refs={q:[[str(a['answer']) for a in l['answers']]] for q,l in labels.items()}
    metric=e.metric_functions();rows=[];summary={'n':16,'arms':{},'paired_vs_need_greedy':{}}
    meta={r['qid']:r for r in e.load(PARENT/'sample-audit-only.json')}
    for arm in ARMS:
        mm=[m for m in maps if m['arm']==arm];pred={m['qid']:receipt(m['reader'])['response']['answers'] for m in mm}
        agg,scores=metric['evaluate_predictions'](pred,refs)
        for m in mm:
            rows.append(dict(m,answers=pred[m['qid']],scores=scores[m['qid']],stratum=meta[m['qid']]['stratum'],group=meta[m['qid']]['group'],
                all_support={s.split(':')[1] for s in labels[m['qid']]['support_ids']}<=set(m['selected_doc_ids']),
                raw_unique_records=sum(max(2,k) for k in m['quotas'].values()),reader_records=len(m['selected_doc_ids']),
                index_metadata_records=16,attributed_calls_including_notes=3 if arm=='llm' else 2))
        rr=[r for r in rows if r['arm']==arm]
        summary['arms'][arm]={**agg,'exact_correct':int(sum(r['scores']['list_em']==1 for r in rr)),
            **{k:sum(r[k] for r in rr) for k in ['all_support','raw_unique_records','reader_records','index_metadata_records','attributed_calls_including_notes']}}
    for subset in ('all','anchor_active','hash_control'):
        aa={r['qid']:r for r in rows if r['arm']=='llm' and (subset=='all' or r['stratum']==subset)}
        bb={r['qid']:r for r in rows if r['arm']=='need_greedy' and r['qid'] in aa}
        summary['paired_vs_need_greedy'][subset]={'n':len(aa),'quota_same':sum(aa[q]['quotas']==bb[q]['quotas'] for q in aa),
            'metrics':{k:{'llm_wins':sum(aa[q]['scores'][k]>bb[q]['scores'][k] for q in aa),'llm_losses':sum(aa[q]['scores'][k]<bb[q]['scores'][k] for q in aa)} for k in ('list_em','list_f1')},
            'support_llm_wins':sum(aa[q]['all_support'] and not bb[q]['all_support'] for q in aa),
            'support_llm_losses':sum(bb[q]['all_support'] and not aa[q]['all_support'] for q in aa)}
    summary['new_reader_calls']=len(e.load(OUT/'reader-jobs.json'));summary['new_selector_calls']=0
    save(OUT/'evaluation/results.json',rows);save(OUT/'evaluation/summary.json',summary)
    print(json.dumps(parent.native(summary)),flush=True)


def run():
    bind();e.verify()
    def call(j):
        e.verify_workspace(j['job_id']);e.transport.call(j['job_id'],WORK/j['job_id'],e.READER,reader=True);e.verify_workspace(j['job_id'])
    e.batch(e.load(OUT/'reader-jobs.json'),call);e.verify();evaluate()
    save(OUT/'manifest.json',{str(f.relative_to(OUT)):e.sha(f) for f in OUT.rglob('*') if f.is_file()})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','run']);globals()[p.parse_args().command]()
