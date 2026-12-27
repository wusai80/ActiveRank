"""Global image-near threshold sweep; frozen 30-question diagnostic sample.

Re-execute sequential image screening, including comparisons to newly retained
images. Keep text screening, initial quotas, scores, and cached feedback fixed.
No model generation or gold-directed selection. This is not a held-out test.
"""
from copy import deepcopy
import gzip
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from activeprobe.image_redundancy import ImageRedundancy
from activeprobe.metadata_jump_probe import select
from activeprobe.aggregate_once import pack,continue_selection
OUT=ROOT/'outputs/mmqa-image-threshold30-20261203'
PRIOR=ROOT/'outputs/mmqa-filter-ablation30-20261203'
THRESHOLDS=[0.85,0.90,0.95,0.98,0.99,0.999,None]
load=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def main():
    assert not OUT.exists();OUT.mkdir()
    pins={}
    def read(p):pins[str(p.relative_to(ROOT))]=sha(p);return load(p)
    pins[str(Path(__file__).relative_to(ROOT))]=sha(Path(__file__))
    for n in ['image_redundancy.py','metadata_jump_probe.py','aggregate_once.py']:
        f=ROOT/'activeprobe'/n;pins[str(f.relative_to(ROOT))]=sha(f)
    old=read(PRIOR/'selections.json');sample=read(PRIOR/'sample-lock.json')
    assert sha(PRIOR/'selections.json')==read(PRIOR/'selection-lock.json')['selections_sha256']
    cfg=read(ROOT/'configs/need-conditioned-dependencies-v4.json')
    emb=read(ROOT/'outputs/mmqa-validation300-pool-20261130/image-embeddings.json')
    mat=np.asarray(emb['image_embeddings'],dtype=np.float64);mat/=np.linalg.norm(mat,axis=1,keepdims=True)
    vectors=dict(zip(emb['image_ids'],mat))
    hashes=read(ROOT/'outputs/mmqa-common400-deeper-initial-20261202/canonical-image-hashes.json')
    feedback={}
    for stem in ['old100-common400','validation300']:
        run=ROOT/f'outputs/mmqa-{stem}-run-20261130'
        wanted={p['question'] for p in old if ('old100-common400' if p['cohort']=='original100_reconciled' else 'validation300')==stem}
        for f in (run/'calls').glob('*/validated.json'):
            d=load(f)['response']
            if not isinstance(d,dict) or 'candidate_decisions' not in d:continue
            ip=run/'inputs'/f.parent.name/'input.json';inp=load(ip)
            if inp['question'] in wanted:
                key=(stem,inp['question'])
                if key in feedback:assert feedback[key]==d
                feedback[key]=read(f)['response'];read(ip)
    plans=[]
    for p in old:
        stem='old100-common400' if p['cohort']=='original100_reconciled' else 'validation300'
        run=ROOT/f'outputs/mmqa-{stem}-run-20261130'
        t=read(run/'terminal'/f"{p['qid']}.json")
        scores=read(ROOT/f'outputs/mmqa-{stem}-gme-20261130/remote-results/terminal'/f"P{t['index']:03}.json")['scores']
        scores=sorted(scores,key=lambda r:(-r['score'],r['id']))
        original=p['timeline'];rows=original['image'];quota=t['methods']['static_jump']['paid_counts'];cp=t['checkpoint_paid']
        response=feedback[(stem,p['question'])] if t['feedback_valid'] else None
        arms={}
        for threshold in THRESHOLDS:
            key='exact_only' if threshold is None else f'{threshold:g}'
            tl=deepcopy(original)
            screen=ImageRedundancy({r['id']:hashes[r['doc_id']] for r in rows},
                {r['id']:vectors[r['doc_id']] for r in rows},[r['id'] for r in rows[:2]],threshold)
            new=[]
            for r in rows:
                d=dict(action='read') if r['rank']<=2 else screen.classify(r['id'])
                if r['rank']>2 and d['action']=='read':screen.add(r['id'])
                fields={k:v for k,v in r.items() if k not in ['action','representative','similarity']}
                new.append(dict(**fields,**d))
            tl['image']=new
            if threshold==0.85:
                for a,b in zip(new,rows):
                    for f in ['action','representative']:assert a.get(f)==b.get(f),(p['qid'],a['id'],f)
            chosen=select(tl,quota,cfg);initial=pack(tl,{s:chosen[s]['read_ids'] for s in tl})
            # Cached observations must remain paid. Flag any incompatible replay
            # instead of silently discarding an actual checkpoint observation.
            cp_conflicts=[] if cp is None else [r['id'] for s in tl for r in tl[s] if r['id'] in cp[s] and r['action']!='read']
            assert not cp_conflicts,(p['qid'],threshold,cp_conflicts)
            full=initial if response is None else continue_selection(tl,cp,response['additional_quota'],response['candidate_decisions'],cfg)
            eligible={r['id'] for rs in tl.values() for r in rs if r['action']=='read'}
            ids=[r['id'] for r in scores if r['id'] in eligible][:30]
            gme=pack(tl,{s:[i for i in ids if i.startswith('T' if s=='text' else 'I')] for s in tl})
            pool=pack(tl,{s:[r['id'] for r in rs if r['action']=='read'] for s,rs in tl.items()})
            methods=dict(initial_jump=initial,cached_feedback_continuation=full,gme_top30=gme)
            for m in methods.values():assert sum(m['paid_counts'].values())<=30
            assert initial['paid_counts']==quota
            assert full['paid_counts']==t['methods']['joint_dynamic']['paid_counts']
            if threshold==0.85:
                assert methods==p['variants']['original']['methods']
            arms[key]=dict(image_timeline=new,methods=methods,pool=pool,
                image_near_removed=sum(r['action']=='near_discard' for r in new),
                image_exact_aliases=sum(r['action']=='exact_alias' for r in new),
                image_eligible=sum(r['action']=='read' for r in new),checkpoint_conflicts=cp_conflicts)
        plans.append(dict(**{k:p[k] for k in ['qid','combined_index','stratum','cohort','question']},text_timeline=original['text'],thresholds=arms))
    write(OUT/'selections.json',plans)
    write(OUT/'selection-lock.json',dict(selections_sha256=sha(OUT/'selections.json'),input_hashes=pins))
    write(OUT/'protocol.json',dict(sample=sample,budget=30,horizon=36,thresholds=THRESHOLDS,new_llm_calls=0,
        definition='Discard when normalized CLIP cosine >= threshold; exact payload alias handling unchanged.',
        reclassification='Sequential image screening fully rerun at each global threshold. Earlier newly retained images become comparisons. Text timeline fixed.',
        held_fixed='Initial and feedback source quotas, first2+2, acquired checkpoint, feedback priorities and stop decisions. No new feedback for restored candidates.',
        status='Outcome-enriched diagnostic replay, not new policy execution or a held-out threshold validation. Candidate removals are not demonstrated token savings.'))
    ids={r['qid'] for r in plans}
    with gzip.open(ROOT/'data/mmqa/MMQA_train.jsonl.gz','rt') as f:
        gold={q['qid']:{s:{e['doc_id'] for e in q['supporting_context'] if e['doc_part']==s} for s in ['text','image']} for l in f if (q:=json.loads(l))['qid'] in ids}
    def metric(m,g):
        return dict(complete=all(g[s]<=set(m['selected_doc_ids'][s]) for s in g),
            recall=sum(len(g[s]&set(m['selected_doc_ids'][s])) for s in g)/sum(map(len,g.values())),selected=sum(m['paid_counts'].values()))
    results=[]
    for p in plans:
        g=gold[p['qid']];arms={}
        for key,arm in p['thresholds'].items():
            missed=[]
            for s,rs in [('text',p['text_timeline']),('image',arm['image_timeline'])]:
                for r in rs:
                    if r['doc_id'] in g[s] and r['action'] in ('low_match_discard','near_discard'):
                        missed.append(dict(source=s,id=r['id'],rank=r['rank'],title=r['title'],action=r['action'],similarity=r.get('similarity')))
            arms[key]=dict(methods={m:metric(v,g) for m,v in arm['methods'].items()},pool_complete=metric(arm['pool'],g)['complete'],
                gold_filtered=missed,**{k:arm[k] for k in ['image_near_removed','image_exact_aliases','image_eligible']})
        results.append(dict(**{k:p[k] for k in ['qid','combined_index','stratum','question']},thresholds=arms))
    def agg(rs):
        out={}
        for key in rs[0]['thresholds']:
            out[key]=dict(pool_complete=sum(r['thresholds'][key]['pool_complete'] for r in rs),
                image_near_removed=sum(r['thresholds'][key]['image_near_removed'] for r in rs),
                image_exact_aliases=sum(r['thresholds'][key]['image_exact_aliases'] for r in rs),
                mean_image_eligible=sum(r['thresholds'][key]['image_eligible'] for r in rs)/len(rs),methods={})
            for m in rs[0]['thresholds'][key]['methods']:
                ds=[r['thresholds'][key]['methods'][m] for r in rs]
                out[key]['methods'][m]=dict(complete=sum(d['complete'] for d in ds),mean_recall=sum(d['recall'] for d in ds)/len(ds),
                    mean_selected=sum(d['selected'] for d in ds)/len(ds),
                    wins=sum(r['thresholds'][key]['methods'][m]['complete'] and not r['thresholds']['0.85']['methods'][m]['complete'] for r in rs),
                    losses=sum(not r['thresholds'][key]['methods'][m]['complete'] and r['thresholds']['0.85']['methods'][m]['complete'] for r in rs))
        return dict(questions=len(rs),thresholds=out)
    summary=dict(diagnostic18=agg([r for r in results if r['stratum']=='filter_availability_loss']),
        controls12=agg([r for r in results if r['stratum']=='hash_control']),all30_diagnostic_only=agg(results))
    write(OUT/'results30.json',results);write(OUT/'summary.json',summary)
    for n,h in pins.items():assert sha(ROOT/n)==h
    lines=['Image near-duplicate threshold sweep: same diagnostic30, H36/B30, no new LLM calls.',
        '18 outcome-selected filtering failures and12 hash controls. No overall400 claim.',
        'Sequential image filtering rerun; text filtering unchanged. Quotas and cached feedback held fixed.']
    for group in summary:
        lines+=['',group,'threshold | pool complete | initial jump | cached feedback | GME | near images removed | exact aliases']
        for key,a in summary[group]['thresholds'].items():
            lines.append(f"{key} | {a['pool_complete']} | "+' | '.join(str(a['methods'][m]['complete']) for m in ['initial_jump','cached_feedback_continuation','gme_top30'])+f" | {a['image_near_removed']} | {a['image_exact_aliases']}")
    (OUT/'report.txt').write_text('\n'.join(lines)+'\n');print('\n'.join(lines))
if __name__=='__main__':main()
