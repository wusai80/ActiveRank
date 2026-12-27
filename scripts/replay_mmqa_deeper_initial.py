"""Zero-new-LLM wider-access replay with frozen initial quotas and cheap rules.

Selections are sealed before loading labels. This is NOT a dynamic-feedback
run: old feedback is never used. Local encoder work is accounted separately.
"""
import argparse
from collections import Counter
from functools import lru_cache
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from activeprobe.local_need_match import LocalNeedMatcher, MODEL
import numpy as np
from PIL import Image, ImageOps
from activeprobe.cheap_queue_metadata import make_preview, title_key
from activeprobe.need_conditioned_online import table_keys, entity_key
from activeprobe.text_read_filter import TextScreen
from activeprobe.image_redundancy import ImageRedundancy
from activeprobe.metadata_jump_probe import select
from activeprobe.aggregate_once import pack, continue_selection

OUT = ROOT/'outputs/mmqa-common400-deeper-initial-20261202'
HORIZONS = (36, 60, 100, 200)
SOURCES = ('text', 'image')
COHORTS = [('original100_reconciled','old100-common400'),('fresh300','validation300')]
load = lambda p: json.loads(p.read_text())
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()


def save(path, obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        assert load(path)==obj, path
    else:
        temp=path.with_suffix('.tmp')
        temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
        temp.replace(path)


def status(stage, **kwargs):
    obj=dict(stage=stage, completed=len(list((OUT/'selections').glob('*.json'))),
             total=400, llm_calls=0, updated_unix=time.time(), **kwargs)
    (OUT/'status.json').write_text(json.dumps(obj,indent=2)+'\n')
    print(json.dumps(obj),flush=True)


class CachedMatcher:
    def __init__(self):
        self.matcher=None
        self.new_encodings=0
        self.dir=OUT/'local-embedding-cache'
        self.dir.mkdir(exist_ok=True)

    @lru_cache(maxsize=None)
    def encode(self,text):
        key=hashlib.sha256(text.encode()).hexdigest()
        path=self.dir/(key+'.npy')
        if path.exists(): return np.load(path,allow_pickle=False)
        if self.matcher is None: self.matcher=LocalNeedMatcher()
        v=self.matcher.encode(text)
        np.save(path,v,allow_pickle=False)
        self.new_encodings+=1
        return v

    def score(self,text,notes):
        doc=self.encode(text)
        return {n['id']:float((doc@self.encode(n['text']).T).max()) for n in notes}


def prepare():
    pins=[Path(__file__), ROOT/'configs/need-conditioned-dependencies-v4.json']
    pins+=list((ROOT/'activeprobe').glob('*.py'))
    pins+=[MODEL/n for n in ('model.safetensors','config.json','tokenizer.json')]
    questions=[]
    for cohort,stem in COHORTS:
        pool=ROOT/f'outputs/mmqa-{stem}-pool-20261130'
        run=ROOT/f'outputs/mmqa-{stem}-run-20261130'
        proto=load(run/'protocol.json')
        questions.extend(dict(**q,cohort=cohort,stem=stem) for q in proto['questions'])
        pins+=[pool/n for n in ('rankings.json','rankings-lock.json','text-catalog.json','image-catalog.json','image-receipts.json','image-embeddings.json')]
        pins+=[run/'protocol.json',run/'common-tables.json']
        for sub in ('initial','initial-plans','profiles','terminal','comparator-plans'):
            pins+=sorted((run/sub).glob('*.json'))
    assert len({q['qid'] for q in questions})==len(questions)==400
    protocol=dict(questions=questions,horizons=list(HORIZONS),budget=30,llm_calls=0,
        config=load(ROOT/'configs/need-conditioned-dependencies-v4.json'),
        input_hashes={str(p):sha(p) for p in pins},
        contract=[
            'Reuse frozen initial needs, bindings, source quotas and early-stop budgets. No feedback outputs reused.',
            'Only widen locally accessible candidate ranks to60/100/200; no generation, network, model training, threshold fitting or oracle-directed selection.',
            'Initial-only jump retains2+2. A separate conservative variant retains the historical checkpoint (normally8) while ignoring its feedback.',
            'Original no-feedback initial stop at4 and shared unfiltered15+15 initial-failure fallback remain unchanged.',
            'All ordinary scores/filters/cues unchanged; additional semantic text matching uses the same frozen local MiniLM, not an LLM.',
            'Canonical PNG hash and CLIP cosine reproduce original image rules. Near-duplicate records are not credited as gold aliases.',
            'Filters compare with earlier eligible pool records, as in frozen implementation, not only final selected records. This limitation is retained.',
            'Unchanged cue-based jump scores use local metadata throughout each tested horizon; this is bounded offline lookahead, not a validated rolling stopping controller.',
            'Counts selected by the plan, not new actual LLM reads or answer accuracy. Local preprocessing cost and accessed depth are reported.',
            'H36 selected IDs and filtered decisions must reproduce every frozen question before results are trusted.',
            'All400 plans sealed before reading official support annotations; prior cohort exposure makes this exploratory.'])
    OUT.mkdir(exist_ok=True)
    save(OUT/'protocol.json',protocol)
    return protocol


def run():
    started=time.monotonic()
    protocol=prepare()
    matcher=CachedMatcher()
    pool=ROOT/'outputs/mmqa-validation300-pool-20261130'
    cats={s:{r['id']:r for r in load(pool/(s+'-catalog.json'))} for s in SOURCES}
    receipts=load(pool/'image-receipts.json')['files']
    raw=load(pool/'image-embeddings.json')
    matrix=np.asarray(raw['image_embeddings'],dtype=np.float64)
    matrix/=np.linalg.norm(matrix,axis=1,keepdims=True)
    vectors=dict(zip(raw['image_ids'],matrix))
    hash_path=OUT/'canonical-image-hashes.json'
    image_hashes=load(hash_path) if hash_path.exists() else {}
    canonical_dirs=[ROOT/f'outputs/mmqa-{stem}-run-20261130/canonical-images' for _,stem in COHORTS]

    def image_hash(did):
        if did not in image_hashes:
            original=Path(receipts[did]['path'])
            assert sha(original)==receipts[did]['sha256'],did
            with Image.open(original) as im:
                rgba=ImageOps.exif_transpose(im).convert('RGBA')
                rgb=Image.alpha_composite(Image.new('RGBA',rgba.size,'white'),rgba).convert('RGB')
                b=io.BytesIO();rgb.save(b,format='PNG')
                digest=hashlib.sha256(b.getvalue()).hexdigest()
            for folder in canonical_dirs:
                if (folder/(did+'.png')).exists():
                    assert sha(folder/(did+'.png'))==digest,did
                    break
            image_hashes[did]=digest
        return image_hashes[did]

    res={}
    for cohort,stem in COHORTS:
        p=ROOT/f'outputs/mmqa-{stem}-pool-20261130'
        r=ROOT/f'outputs/mmqa-{stem}-run-20261130'
        assert sha(p/'rankings.json')==load(p/'rankings-lock.json')['rankings_sha256']
        res[cohort]=(load(p/'rankings.json'),load(r/'common-tables.json'),r)
    status('selecting',horizons=HORIZONS)
    for n,q in enumerate(protocol['questions'],1):
        target=OUT/'selections'/(q['qid']+'.json')
        if target.exists(): continue
        ranks,tables,run_dir=res[q['cohort']]
        terminal=load(run_dir/'terminal'/(q['qid']+'.json'))
        comp=load(run_dir/'comparator-plans'/(q['qid']+'.json'))
        order={'text':ranks[q['qid']]['text'],'image':ranks[q['qid']]['image_clip']}
        records={s:[dict(id=('T' if s=='text' else 'I')+f'{i:02d}',rank=i,doc_id=d,
                    title=cats[s][d]['title'],**({'content':cats[s][d]['text']} if s=='text' else {}))
                    for i,d in enumerate(order[s][:max(HORIZONS)],1)] for s in SOURCES}
        failed=terminal['no_feedback_reason']=='shared_initial_failure'
        profile=[]
        if failed:
            quotas=dict(text=15,image=15)
            timelines={s:[dict(r,action='read') for r in rs] for s,rs in records.items()}
        else:
            a=load(run_dir/'initial'/(q['qid']+'.json'))
            quotas=load(run_dir/'initial-plans'/(q['qid']+'.json'))['paid_counts']
            cached=load(run_dir/'profiles'/(q['qid']+'.json'))
            notes=[dict(id='original_question',text=q['question'])]+[dict(id=r['id'],text=r['question_span']+' '+r['relation'])
                for r in a['state']['requirements'] if r['kind']!='computation' and 'text' in r['sources']]
            assert notes==cached['notes']
            preview=make_preview(order,cats,dict(text=2,image=2),30,q['question'],tables[q['qid']],horizon=max(HORIZONS))['sources']
            bound={title_key(t) for h in a['parameters']['hypotheses'].values() for p in h.values() for t in p['entity_titles']}
            protected_ranks={r['rank'] for r in preview['text'] if r['table_match_count'] or r['title_mentioned_in_question'] or r['same_title_as_observed'] or title_key(r['title']) in bound}
            protected={r['id'] for r in records['text'] if r['rank'] in protected_ranks}
            assert all(r['protected']==(r['id'] in protected) for r in cached['scores'])
            byid={r['id']:r for r in records['text']}

            class LazyScores(dict):
                def get(self,eid,default=None):
                    if eid not in self:
                        per_need=matcher.score(byid[eid]['content'],notes)
                        self[eid]=max(per_need.values())
                        profile.append(dict(id=eid,per_need=per_need))
                    return self[eid]

            scores=LazyScores({r['id']:max(r['per_need'].values()) for r in cached['scores']})
            scope=table_keys(tables[q['qid']]);timelines={}
            for s,rs in records.items():
                first=[r['id'] for r in rs[:2]]
                if s=='text':
                    screen=TextScreen(rs,first,scores,protected,near=protocol['config']['text_near'],low=protocol['config']['text_low'])
                else:
                    screen=ImageRedundancy({r['id']:image_hash(r['doc_id']) for r in rs},
                        {r['id']:vectors[r['doc_id']] for r in rs},first,threshold=protocol['config']['image_similarity'])
                cues={r['rank']:r for r in preview[s]};ts=[]
                for r in rs:
                    if r['rank']<=2: d=dict(action='read')
                    else:
                        d=screen.decide(r['id']) if s=='text' else screen.classify(r['id'])
                        if d['action']=='read':
                            if s=='text':screen.paid.append(r['id'])
                            else:screen.add(r['id'])
                    v=cues.get(r['rank'],{})
                    ts.append(dict(**{k:r[k] for k in ('id','rank','doc_id','title')},**d,
                        scope_match=v.get('table_match_count',0)>0 or entity_key(r['title']) in scope,
                        question_match=v.get('title_mentioned_in_question',False),
                        cross_source_match=any(ref['source']!=s for ref in v.get('same_title_as_observed',[]))))
                timelines[s]=ts
        for s in SOURCES:
            for new,old in zip(timelines[s][:36],comp['timeline'][s]):
                for k in ('id','rank','doc_id','action','representative','scope_match','question_match','cross_source_match'):
                    assert new.get(k)==old.get(k),(q['qid'],s,new['id'],k,new.get(k),old.get(k))
        selections={}
        for h in HORIZONS:
            ts={s:rs[:h] for s,rs in timelines.items()}
            cfg=dict(protocol['config'],metadata_horizon=h)
            prefix={s:[r['id'] for r in ts[s] if r['action']=='read'] for s in SOURCES}
            if failed:
                jump=pack(ts,{s:ids[:15] for s,ids in prefix.items()});retained=jump
            else:
                picked=select(ts,quotas,cfg)
                jump=pack(ts,{s:v['read_ids'] for s,v in picked.items()})
                cp=terminal['checkpoint_paid']
                retained=continue_selection(ts,cp,{s:quotas[s]-len(cp[s]) for s in SOURCES},[],cfg)
            methods=dict(initial_jump=jump,checkpoint_retained_jump=retained,
                initial_filtered_prefix=pack(ts,{s:ids[:quotas[s]] for s,ids in prefix.items()}),
                equal_filtered_prefix=pack(ts,{s:ids[:15] for s,ids in prefix.items()}))
            if h==36:
                for method in ('initial_jump','checkpoint_retained_jump'):
                    assert methods[method]==terminal['methods']['static_jump'],(q['qid'],method)
                assert methods['initial_filtered_prefix']==comp['controls']['llm_initial_fixed_prefix']
                assert methods['equal_filtered_prefix']==comp['controls']['equal_fixed_prefix']
            for m in methods.values(): assert sum(m['paid_counts'].values())<=30
            selections[str(h)]=methods
        save(target,dict(**q,quotas=quotas,initial_failure=failed,horizons=selections,
            timeline=timelines,new_local_text_scores=profile,h36_exact_replay=True))
        if n%5==0 or n==400:
            hash_path.write_text(json.dumps(image_hashes,indent=2)+'\n')
            status('selecting',active_cohort=q['cohort'],active_index=q['index'],elapsed_seconds=round(time.monotonic()-started),
                new_local_encodings=matcher.new_encodings,canonical_image_count=len(image_hashes))
    hash_path.write_text(json.dumps(image_hashes,indent=2)+'\n')
    files=sorted((OUT/'selections').glob('*.json'))
    assert len(files)==400
    save(OUT/'selection-lock.json',{p.name:sha(p) for p in files})
    save(OUT/'execution.json',dict(seconds=time.monotonic()-started,new_local_encodings=matcher.new_encodings,
        cached_local_encodings=len(list(matcher.dir.glob('*.npy'))),llm_calls=0))
    evaluate()


def evaluate():
    lock=load(OUT/'selection-lock.json')
    assert len(lock)==400
    for name,h in lock.items(): assert sha(OUT/'selections'/name)==h
    selections=[load(OUT/'selections'/name) for name in lock]
    wanted={r['qid'] for r in selections}
    with gzip.open(ROOT/'data/mmqa/MMQA_train.jsonl.gz','rt') as f:
        gold={q['qid']:{s:{e['doc_id'] for e in q['supporting_context'] if e['doc_part']==s} for s in SOURCES}
              for line in f if (q:=json.loads(line))['qid'] in wanted}
    assert len(gold)==400
    rows=[]
    for r in selections:
        gs=gold[r['qid']]; hr={}
        for h in HORIZONS:
            ts={s:rs[:h] for s,rs in r['timeline'].items()}
            eligible=pack(ts,{s:[v['id'] for v in vs if v['action']=='read'] for s,vs in ts.items()})
            raw={s:{v['doc_id'] for v in vs} for s,vs in ts.items()}
            def metrics(m):
                got={s:set(m['selected_doc_ids'][s]) for s in SOURCES}
                return dict(complete=all(gs[s]<=got[s] for s in SOURCES),
                    recall=sum(len(gs[s]&got[s]) for s in SOURCES)/sum(map(len,gs.values())),
                    selected=sum(m['paid_counts'].values()),
                    max_read_rank={s:max(m['details'][s]['read_ranks'],default=0) for s in SOURCES},
                    selected_beyond36=sum(rank>36 for s in SOURCES for rank in m['details'][s]['read_ranks']))
            bydoc={s:{v['doc_id']:v for v in vs} for s,vs in ts.items()}
            support_status={s:[dict(doc_id=d,rank=bydoc[s][d]['rank'] if d in bydoc[s] else None,
                action=bydoc[s][d]['action'] if d in bydoc[s] else 'outside_horizon',
                cue=any(bydoc[s][d].get(k,False) for k in ('scope_match','question_match','cross_source_match')) if d in bydoc[s] else False)
                for d in sorted(gs[s])] for s in SOURCES}
            hr[str(h)]=dict(methods={m:metrics(v) for m,v in r['horizons'][str(h)].items()},
                raw_complete=all(gs[s]<=raw[s] for s in SOURCES),eligible_complete=metrics(eligible)['complete'],
                support_status=support_status,
                filters={s:dict(Counter(v['action'] for v in vs)) for s,vs in ts.items()})
        rows.append(dict(qid=r['qid'],cohort=r['cohort'],index=r['index'],question=r['question'],horizons=hr))
    def summarize(rs):
        result={}
        for h in HORIZONS:
            methods={}
            for m in rs[0]['horizons'][str(h)]['methods']:
                x=[r['horizons'][str(h)]['methods'][m] for r in rs]
                wins=sum(a['complete'] and not r['horizons']['36']['methods'][m]['complete'] for a,r in zip(x,rs))
                losses=sum(not a['complete'] and r['horizons']['36']['methods'][m]['complete'] for a,r in zip(x,rs))
                methods[m]=dict(complete=sum(a['complete'] for a in x),mean_recall=sum(a['recall'] for a in x)/len(rs),
                    mean_selected=sum(a['selected'] for a in x)/len(rs),wins_vs_h36=wins,losses_vs_h36=losses,
                    questions_selecting_beyond36=sum(a['selected_beyond36']>0 for a in x),
                    max_selected_rank={s:max(a['max_read_rank'][s] for a in x) for s in SOURCES})
            new=[r for r in rs if r['horizons'][str(h)]['raw_complete'] and not r['horizons']['36']['raw_complete']]
            result[str(h)]=dict(methods=methods,raw_complete=sum(r['horizons'][str(h)]['raw_complete'] for r in rs),
                eligible_complete=sum(r['horizons'][str(h)]['eligible_complete'] for r in rs),
                new_raw_reachable=len(new),new_raw_reachable_survive_filters=sum(r['horizons'][str(h)]['eligible_complete'] for r in new),
                new_raw_reachable_selected=sum(r['horizons'][str(h)]['methods']['initial_jump']['complete'] for r in new))
        return dict(questions=len(rs),horizons=result)
    overall=summarize(rows)
    assert overall['horizons']['36']['methods']['initial_jump']['complete']==131
    assert overall['horizons']['36']['eligible_complete']==150
    assert overall['horizons']['36']['methods']['equal_filtered_prefix']['complete']==103
    assert overall['horizons']['36']['methods']['initial_filtered_prefix']['complete']==114
    summary=dict(overall=overall,cohorts={c:summarize([r for r in rows if r['cohort']==c]) for c,_ in COHORTS},
        llm_calls=0,comparison='Initial-only variant, NOT old joint_dynamic138; unchanged initial quotas and cheap rules.',
        validation='All400 H36 filtered actions and selected-record plans exactly reproduced. Selections sealed before label access.')
    save(OUT/'results400.json',rows);save(OUT/'summary.json',summary)
    lines=['Zero-new-LLM wider-access replay. B30, frozen initial quotas/needs/thresholds.',
        'This is an initial-only variant; expanded results are not measured dynamic-feedback performance.',
        'H = local candidate access depth per source. Every method shares the same expanded filtered pool.',
        'H | raw ceiling | filtered ceiling | initial jump | keep old checkpoint jump | initial filtered prefix | equal filtered prefix']
    for h,v in overall['horizons'].items():
        ms=v['methods'];lines.append(' | '.join(map(str,[h,v['raw_complete'],v['eligible_complete']]+[ms[m]['complete'] for m in ('initial_jump','checkpoint_retained_jump','initial_filtered_prefix','equal_filtered_prefix')])))
    lines+=['','All counts /400. Full official support coverage, not QA accuracy.',
        'H36 reproduced all400 plans exactly; old initial-jump131 and full dynamic138 are different methods.',
        'No new LLM calls/tokens. Local MiniLM scoring and image hashing do consume computation.',
        'Raw/filtered ceilings are label-based diagnostics, not method outputs.',
        'All historical feedback ignored. Rolling stopping policy and changed source quotas remain untested.',
        'Original six initial failures and eleven early stops retained; no outcome-selected exclusions.']
    (OUT/'report.txt').write_text('\n'.join(lines)+'\n')
    status('complete',summary_path=str(OUT/'summary.json'))
    print(json.dumps(overall,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--evaluate',action='store_true');a=p.parse_args()
    if a.evaluate: evaluate()
    else: run()
