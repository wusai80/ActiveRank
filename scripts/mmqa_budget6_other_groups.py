"""Reader-budget6 replay on other groups, reusing genuine frozen B6 choices."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import mmqa_shared_signal_baseline as shared
from activeprobe.depth_probability import statistical_quotas
e=shared.e
OUT=e.ROOT/'outputs/mmqa-budget6-other-groups-20261118'
WORK=Path('/private/tmp/activerank-mmqa-budget6-other-groups-20261118')
SOURCE=e.SOURCE
OLD=e.ROOT/'outputs/mmqa-need-signal-selector-20261117'
LABELS=shared.LABELS
ARMS=('llm_with_prior','statistical_greedy','crossfit_fixed')
SEED='budget6-other-groups-v1'
save=shared.save


def bind():
    e.OUT=OUT;e.WORK=WORK;e.save=save;e.transport.OUT=OUT
    sys.path.insert(0,str(shared.WHEEL))


def jid(stage,key):return hashlib.sha256((SEED+':'+stage+':'+key).encode()).hexdigest()[:20]


def validate(q):
    assert set(q)=={'text','image'}
    assert all(type(v) is int and 0<=v<=6 for v in q.values()) and sum(q.values())==6


def prepare():
    assert not OUT.exists();bind()
    for name,digest in e.load(SOURCE/'delivery-manifest.json').items():assert e.sha(SOURCE/name)==digest,name
    data=e.load(SOURCE/'evaluation/results.json');old_ids=set(e.load(OLD/'sample-lock.json')['qids'])
    old_groups={r['group'] for r in data if r['qid'] in old_ids}
    eligible=[r for r in data if r['group'] not in old_groups]
    groups=sorted({r['group'] for r in eligible},key=lambda g:jid('group',g))[:16]
    sample=[min((r for r in eligible if r['group']==g),key=lambda r:jid('question',r['qid'])) for g in groups]
    assert len(sample)==len(groups)==16
    questions=[{'qid':r['qid'],'question':r['question']} for r in sample]
    protocol={'questions':questions,'model':e.transport.MODEL,'reader_prompt':e.READER,'arms':list(ARMS),
        'selection':'Exclude all15 connected-support groups containing the previous16 questions. Remaining60 queries/49 groups; select16 groups by a fixed SHA256 seed, then one hash-selected question/group. No feasibility, outcome, feature or difficulty selection. No replacement of poor samples.',
        'version':'Reuse actual frozen LLM allocations[6] from the original84-query LLM+historical-prior experiment. This is NOT the later existing-notes+critical-matching version. Original call jointly produced budget8 primary and budget6 sensitivity choices; B6 never derived by truncating B8.',
        'baselines':'Original statistical greedy log-CDF allocator and fixed quota fitted on other4 connected-group folds. Recompute ordinary choices for verification, no new fitting or tuning.',
        'budget':'Exactly6 reader records per arm. LLM preview is2+2, separately charged; raw preview/context union may exceed6. Reader receives only chosen prefixes. No tail matching metadata added. Ordinary priors require no online LLM selector.',
        'reader':'Same strict frozen reader prompt/model as prior16 experiments. Native full texts and original PNGs, canonical document-ID order. Identical qid/context across arms share one fresh reader. No annotations, gold answers, notes, decisions or method labels in model inputs.',
        'metrics':'Official EM/F1 primary on all16. Annotated-support coverage secondary; paired differences and group bootstrap. Full remaining68 and group-disjoint60 coverage reported locally, never represented as answer results.',
        'calls':'No new selector calls; at most48 new readers before exact-context dedup. One reader/context, no automatic retries or result-dependent edits.',
        'limits':['Previously exposed development questions; different from previous16 groups but not a fresh confirmatory set.','One deterministic hash sample, not selected for maximum allocation headroom.','Original B6 decisions were secondary to B8; this is retrospective reuse.','Coverage is not answer accuracy; exact-match wording penalties remain unchanged.','Ordinary selector uses priors; LLM additionally interprets heads. Do not attribute any gain to a later note-matching component absent here.'],
        'inputs':{str(p):e.sha(p) for p in [SOURCE/'delivery-manifest.json',OLD/'sample-lock.json',LABELS/'delivery-seal.json',e.RANKS,e.CATALOG,e.ASSETS/'image-receipts.json',shared.WHEEL]},
        'code':{str(p):e.sha(p) for p in [Path(__file__).resolve(),Path(e.__file__),Path(e.transport.__file__),e.ROOT/'activeprobe/depth_probability.py',e.ROOT/'scripts/m3doc_grok_evaluate.py']}}
    save(OUT/'protocol.json',protocol)
    save(OUT/'sample-lock.json',{'qids':[r['qid'] for r in sample]})
    save(OUT/'sample-audit-only.json',[{'qid':r['qid'],'group':r['group'],'fold':r['fold']} for r in sample])
    stat=e.load(SOURCE/'statistical-reference-audit.json');jobs={j['qid']:j for j in e.load(SOURCE/'jobs.json')}
    allocations=[]
    for r in sample:
        qid=r['qid'];choices=r['budgets']['6']['allocations'];original=e.load(SOURCE/'decisions'/f'{qid}.json')['response']
        assert choices['llm_with_prior']==original['allocations']['6']['quotas']
        assert choices['statistical_greedy']==statistical_quotas(stat['priors'][str(r['fold'])],budget=6)
        k=stat['fixed_text_quotas'][str(r['fold'])]['6'];assert choices['crossfit_fixed']=={'text':k,'image':6-k}
        for arm in ARMS:validate(choices[arm])
        allocations.append({'qid':qid,'quotas':{arm:choices[arm] for arm in ARMS},'old_selector_call':jobs[qid]['job_id']})
    save(OUT/'allocations.json',allocations);save(OUT/'allocation-lock.json',{'sha256':e.sha(OUT/'allocations.json')})
    seal=e.load(LABELS/'delivery-seal.json')['artifact_files'];labels={}
    for r in sample:
        path=LABELS/'labels'/f"{r['qid']}.json";assert e.sha(path)==seal[str(path.relative_to(e.ROOT))]
        labels[r['qid']]=e.load(path)
    save(OUT/'labels-audit-only.json',labels)
    newjobs={};mappings=[];qtext={q['qid']:q['question'] for q in questions}
    for a in allocations:
        for arm,quota in a['quotas'].items():
            payload,files,ids=e.evidence(a['qid'],quota,reader=True);payload['question']=qtext[a['qid']]
            job=jid('reader',json.dumps([a['qid'],ids]));e.packet(job,payload,files);newjobs[job]={'job_id':job}
            mappings.append({'qid':a['qid'],'arm':arm,'quotas':quota,'selected_doc_ids':ids,'reader_call':job,
                'old_selector_call':a['old_selector_call'] if arm=='llm_with_prior' else None})
    save(OUT/'reader-jobs.json',list(newjobs.values()));save(OUT/'reader-mappings.json',mappings)
    coverage={}
    for name,rr in [('remaining68',[r for r in data if r['qid'] not in old_ids]),('group_disjoint60',eligible),('sample16',sample)]:
        counts={arm:sum(r['budgets']['6']['covered'][arm] for r in rr) for arm in [*ARMS,'uniform']}
        fixed={str(k):sum(r['depths'][0]<=k and r['depths'][1]<=6-k for r in rr) for k in range(1,6)}
        coverage[name]={'n':len(rr),'support_coverage':counts,'annotation_oracle':sum(sum(r['depths'])<=6 for r in rr),
            'posthoc_static_best':max(fixed.values()),'note':'Coverage diagnostic only. No answer inference for unsampled questions.'}
    save(OUT/'coverage-audit.json',coverage)
    save(OUT/'prepared-manifest.json',{str(p.relative_to(OUT)):e.sha(p) for p in OUT.rglob('*') if p.is_file()})
    print(json.dumps({'prepared':True,'sample':16,'new_readers':len(newjobs),'coverage':coverage}),flush=True)


def evaluate():
    labels=e.load(OUT/'labels-audit-only.json');refs={q:[[str(a['answer']) for a in r['answers']]] for q,r in labels.items()}
    maps=e.load(OUT/'reader-mappings.json');metric=e.metric_functions();rows=[];summary={'n':16,'arms':{},'paired':{}}
    for arm in ARMS:
        mm=[m for m in maps if m['arm']==arm]
        pred={m['qid']:e.load(OUT/'calls'/m['reader_call']/'validated.json')['response']['answers'] for m in mm}
        aggregate,scores=metric['evaluate_predictions'](pred,refs)
        for m in mm:
            rows.append(dict(m,answers=pred[m['qid']],scores=scores[m['qid']],
                all_support={s.split(':')[1] for s in labels[m['qid']]['support_ids']}<=set(m['selected_doc_ids']),
                reader_records=6,preview_records=4 if arm=='llm_with_prior' else 0,
                raw_record_union=sum(max(2,k) for k in m['quotas'].values()) if arm=='llm_with_prior' else 6,
                attributed_calls=2 if arm=='llm_with_prior' else 1))
        rr=[r for r in rows if r['arm']==arm]
        summary['arms'][arm]={**aggregate,'exact_correct':int(sum(r['scores']['list_em']==1 for r in rr)),
            **{k:sum(r[k] for r in rr) for k in ['all_support','reader_records','preview_records','raw_record_union','attributed_calls']}}
    aa={r['qid']:r for r in rows if r['arm']=='llm_with_prior'}
    for arm in ARMS[1:]:
        bb={r['qid']:r for r in rows if r['arm']==arm}
        summary['paired'][arm]={'identical_contexts':sum(aa[q]['selected_doc_ids']==bb[q]['selected_doc_ids'] for q in aa),
            'scores':{k:{'llm_wins':sum(aa[q]['scores'][k]>bb[q]['scores'][k] for q in aa),'llm_losses':sum(aa[q]['scores'][k]<bb[q]['scores'][k] for q in aa),'ties':sum(aa[q]['scores'][k]==bb[q]['scores'][k] for q in aa)} for k in ['list_em','list_f1']}}
    summary['new_reader_calls']=len(e.load(OUT/'reader-jobs.json'));summary['new_selector_calls']=0
    save(OUT/'evaluation/results.json',rows);save(OUT/'evaluation/summary.json',summary)
    print(json.dumps(shared.parent.native(summary)),flush=True)


def run():
    bind();e.verify()
    def call(j):
        e.verify_workspace(j['job_id']);e.transport.call(j['job_id'],WORK/j['job_id'],e.READER,True);e.verify_workspace(j['job_id'])
    e.batch(e.load(OUT/'reader-jobs.json'),call);e.verify();evaluate()
    save(OUT/'manifest.json',{str(p.relative_to(OUT)):e.sha(p) for p in OUT.rglob('*') if p.is_file()})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','run']);globals()[p.parse_args().command]()
