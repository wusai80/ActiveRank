"""Frozen H800/B30 factorial replay with initial observations only.

No feedback/checkpoint continuation, no generation, no labels before plan seal.
Factorial: equal/model initial quotas x prefix/cue-defer x needs/query-only cues.
Query-only arms receive no model notes, bindings, priorities, or stop decisions;
model-quota query-only arms explicitly retain the model-derived quota vector.
"""
import gzip
import hashlib
import io
import json
import os
import sys
import time
from collections import Counter,defaultdict
from functools import lru_cache
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts'),'/private/tmp/activerank-wide-eval-deps-20261124']
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import numpy as np
from PIL import Image,ImageOps
from activeprobe.streaming_skip_probe import stream_source,text_feature
from activeprobe.cheap_queue_metadata import title_key
from activeprobe.need_conditioned_online import entity_key,table_keys
from activeprobe.local_need_match import LocalNeedMatcher,MODEL

OUT=ROOT/'outputs/ease-attribution400-20261204'
RUN=ROOT/'outputs/mmqa-best400-run-20261203'
DEEP=ROOT/'outputs/mmqa-common400-deeper-initial-20261202'
STREAM=ROOT/'outputs/mmqa-streaming-scan-limits400-20261204'
POOL=ROOT/'outputs/mmqa-validation300-pool-20261130'
GME=ROOT/'outputs/mmqa-gme-common400-h800-20261204'
SOURCES=('text','image')

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text())
def save(p,d):
    p=Path(p);p.parent.mkdir(exist_ok=True,parents=True)
    if p.exists():assert load(p)==d,p;return
    t=p.with_suffix('.next.json');t.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n');t.replace(p)
def status(stage,**extra):
    d=dict(stage=stage,completed=len(list((OUT/'selections').glob('*.json'))),total=400,new_generation_calls=0,**extra)
    (OUT/'status.json').write_text(json.dumps(d,indent=2)+'\n');print(json.dumps(d),flush=True)

def full_budget_quota(old):
    """Keep original counts where feasible; fill missing slots proportionally.

    When all residual weights are zero (the old initial-stop case), use15/15.
    Otherwise integer largest-deficit scheduling allocates only missing slots;
    weights are old quota minus the two irrevocable head records per source.
    """
    q=dict(old);assert all(v>=2 for v in q.values()) and sum(q.values())<=30
    w={s:q[s]-2 for s in SOURCES}
    if not sum(w.values()):return dict(text=15,image=15)
    added={s:0 for s in SOURCES};n=30-sum(q.values())
    for step in range(n):
        s=max(SOURCES,key=lambda s:((step+1)*w[s]-added[s]*sum(w.values()),-SOURCES.index(s)))
        q[s]+=1;added[s]+=1
    return q

class Matcher:
    def __init__(self):self.model=None;self.new=0;self.cache_hits=0
    @lru_cache(maxsize=None)
    def encode(self,text):
        key=hashlib.sha256(text.encode()).hexdigest()+'.npy'
        for root in [DEEP,STREAM,OUT]:
            p=root/'local-embedding-cache'/key
            if p.exists():self.cache_hits+=1;return np.load(p,allow_pickle=False)
        if self.model is None:self.model=LocalNeedMatcher()
        v=self.model.encode(text);p=OUT/'local-embedding-cache'/key;p.parent.mkdir(exist_ok=True);np.save(p,v,allow_pickle=False);self.new+=1;return v
    def score(self,text,needtexts):
        v=self.encode(text)
        return max(float((v@self.encode(n).T).max()) for n in needtexts)

def main():
    start=time.monotonic();OUT.mkdir(exist_ok=True)
    plans=sorted([load(p) for p in (RUN/'plans').glob('*.json')],key=lambda p:p['index']);assert len(plans)==400
    cfg=load(RUN/'protocol.json')['config']
    public=load(GME/'payload/questions.json');byq={q['qid']:q for q in public}
    cats={s:{r['id']:r for r in load(POOL/f'{s}-catalog.json')} for s in SOURCES}
    tables={c:load(ROOT/f'outputs/mmqa-{c}-run-20261130/common-tables.json') for c in ('old100-common400','validation300')}
    hashes=load(STREAM/'canonical-image-hashes.json');receipts=load(POOL/'image-receipts.json')['files'];matcher=Matcher()
    pins={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),ROOT/'activeprobe/streaming_skip_probe.py',ROOT/'activeprobe/local_need_match.py',ROOT/'activeprobe/cheap_queue_metadata.py',ROOT/'activeprobe/need_conditioned_online.py',ROOT/'activeprobe/text_read_filter.py',RUN/'protocol.json',GME/'payload/questions.json',POOL/'text-catalog.json',POOL/'image-catalog.json',POOL/'image-receipts.json',STREAM/'canonical-image-hashes.json']}
    for p in plans:
        f=RUN/'plans'/f"{p['qid']}.json";pins[str(f.relative_to(ROOT))]=sha(f)
        old=ROOT/f"outputs/mmqa-{p['cohort']}-run-20261130"
        for sub in ('profiles','initial'):
            f=old/sub/f"{p['qid']}.json"
            if f.exists():pins[str(f.relative_to(ROOT))]=sha(f)
    for c in tables:
        f=ROOT/f'outputs/mmqa-{c}-run-20261130/common-tables.json';pins[str(f.relative_to(ROOT))]=sha(f)
    save(OUT/'protocol.json',dict(questions=400,budget=30,horizon=800,heads_per_source=2,
        factors=dict(quota=['equal','llm'],selection=['prefix','jump'],features=['needs','query']),
        primary='2x2 on needs features; only source quotas and prefix versus cue-defer selection change.',
        no_llm_baseline='equal_jump_query: only original query, shared table, native titles, source ranks, exact payload hashes, ordinary MiniLM matching, text overlap, and initial raw-title cross-source cues. No semantic model state.',
        quota='Freeze old initial quota when total30 (378 questions); 11 underfilled source-capacity plans extend remaining quota shares to30; 11 zero-residual initial-stop plans become15/15. Retain original equal15/15 fallback for6 initial semantic failures. Also report original-total30 subgroup.',
        observation='Only T01,T02,I01,I02 are anchors. No checkpoint records, feedback fields, initial stopping or feedback stopping. All methods attempt30; report any capacity shortfall without dropping queries.',
        cues='Literal normalized native titles against original question/table and opposite-source initial titles; suffix normalization inherited. LLM features only add cached initial need strings and binding protection. No feedback positive priority used.',
        screening='Exact images only; selected-reference text overlap0.95 and low-match0.20; initial two per source protected. Recompute features uniformly through800 without inherited missing-score fail-open. Query-only score uses original question alone.',
        selection='Existing causal stream_source: screen_only is eligible prefix; cue_defer buffers unknowns and falls back in original order at800. Same source quota for prefix/jump.',
        statistics='Strict support IDs primary; paired query/table-cluster bootstrap10000, seed20261204. All400 previously exposed development queries.',
        gold='Read after sealing all selections; no parameter fitting.',input_hashes=pins,local_model=str(MODEL),model_hashes={n:sha(MODEL/n) for n in ['model.safetensors','config.json','tokenizer.json']},new_generation_calls=0))
    @lru_cache(maxsize=None)
    def tf(did):return text_feature(cats['text'][did]['text'])
    def ih(did):
        if did not in hashes:
            receipt=receipts[did];path=Path(receipt['path']);assert sha(path)==receipt['sha256']
            with Image.open(path) as im:
                rgba=ImageOps.exif_transpose(im).convert('RGBA');rgb=Image.alpha_composite(Image.new('RGBA',rgba.size,'white'),rgba).convert('RGB');b=io.BytesIO();rgb.save(b,format='PNG')
            hashes[did]=hashlib.sha256(b.getvalue()).hexdigest()
        return hashes[did]
    for p in plans:
        qid=p['qid'];dest=OUT/'selections'/f'{qid}.json'
        if dest.exists():continue
        q=byq[qid];assert p['question']==q['question'];order=q['candidates'];table=tables[p['cohort']][qid]
        scope=table_keys(table);literal={title_key(cell) for row in table['rows'] for cell in row if isinstance(cell,str) and len(title_key(cell))>=3 and any(c.isalpha() for c in title_key(cell))}
        qkey=' '+title_key(q['question'])+' ';seen=defaultdict(set)
        for s,ds in order.items():
            for did in ds[:2]:
                title=cats[s][did]['title']
                if len(title)<=160:seen[title_key(title)].add(s)
        old=ROOT/f"outputs/mmqa-{p['cohort']}-run-20261130";ip=old/'initial'/f'{qid}.json';pp=old/'profiles'/f'{qid}.json'
        if ip.exists() and pp.exists():
            a=load(ip);profile=load(pp);needtexts=[n['text'] for n in profile['notes']]
            assert q['question'] in needtexts
            bound={title_key(title) for hh in a['parameters']['hypotheses'].values() for r in hh.values() for title in r['entity_titles']}
            initial_valid=True
        else:needtexts=[q['question']];bound=set();initial_valid=False
        # Query-only settings are constructed from public data without semantic state.
        mode_config={'query':dict(texts=[q['question']],bindings=set()),'needs':dict(texts=needtexts,bindings=bound)}
        quotas={'equal':dict(text=15,image=15),'llm':full_budget_quota(p['initial_quotas'])}
        rows_by_id={};features={};methods={};head={s:[('T' if s=='text' else 'I')+f'{i:02}' for i in [1,2]] for s in SOURCES}
        def records(s):
            for i,did in enumerate(order[s][:800],1):
                eid=('T' if s=='text' else 'I')+f'{i:02}'
                if eid not in rows_by_id:
                    title=cats[s][did]['title'];key=title_key(title[:160]);ok=len(title)<=160
                    scope_match=bool(ok and (key in literal or entity_key(title) in scope))
                    question_match=bool(ok and len(key)>=3 and ' '+key+' ' in qkey)
                    cross=bool(ok and any(other!=s for other in seen.get(key,set())))
                    rows_by_id[eid]=dict(id=eid,rank=i,doc_id=did,title=title,title_key=key,source=s,positive_cue=scope_match or question_match or cross)
                yield rows_by_id[eid]
        # Expose initial heads so the selector can request their paid features.
        for s in SOURCES:
            it=records(s);next(it);next(it)
        def feature(eid,mode):
            key=(eid,mode)
            if key not in features:
                r=rows_by_id[eid];s=r['source'];positive=r['positive_cue']
                if s=='image':f=dict(hash=ih(r['doc_id']),source=s,positive_cue=positive)
                else:
                    protected=positive or (len(r['title'])<=160 and r['title_key'] in mode_config[mode]['bindings'])
                    score=None if protected else matcher.score(cats[s][r['doc_id']]['text'],mode_config[mode]['texts'])
                    f=dict(tf(r['doc_id']),source=s,positive_cue=positive,protected=protected,need_score=score)
                features[key]=f
            return features[key]
        # Finish genuinely query-only equal-quota controls before running LLM-conditioned arms.
        for mode in ('query','needs'):
            for allocation in ('equal','llm'):
                for selection in ('prefix','jump'):
                    traces={s:stream_source(records(s),head[s],quotas[allocation][s],lambda i:feature(i,mode),cfg,'screen_only' if selection=='prefix' else 'cue_defer',scan_guard=800) for s in SOURCES}
                    selected={s:traces[s]['read_ids'] for s in SOURCES}
                    assert all(selected[s][:2]==head[s] for s in SOURCES)
                    name=f'{allocation}_{selection}_{mode}'
                    methods[name]=dict(selected=selected,docs={s:[rows_by_id[i]['doc_id'] for i in selected[s]] for s in SOURCES},source_counts={s:len(selected[s]) for s in SOURCES},
                        paid=sum(map(len,selected.values())),scans={s:traces[s]['scan_depth'] for s in SOURCES},
                        trace_counts={s:dict(Counter(t['action'] for t in traces[s]['trace'])) for s in SOURCES},
                        fallback_reads={s:traces[s]['fallback_reads'] for s in SOURCES})
                    assert methods[name]['paid']<=30
        for mode in ('query','needs'):
            for allocation in ('equal','llm'):
                assert methods[f'{allocation}_prefix_{mode}']['source_counts']==methods[f'{allocation}_jump_{mode}']['source_counts'],qid
        save(dest,dict(qid=qid,index=p['index'],cohort=p['cohort'],initial_valid=initial_valid,original_quotas=p['initial_quotas'],quotas=quotas,quota_normalized=sum(p['initial_quotas'].values())!=30,methods=methods))
        if p['index']%10==0:status('selecting',index=p['index'],new_local_encodings=matcher.new,cache_hits=matcher.cache_hits,seconds=time.monotonic()-start)
    files=sorted((OUT/'selections').glob('*.json'));assert len(files)==400
    save(OUT/'selection-lock.json',dict(files={f.name:sha(f) for f in files},protocol_sha256=sha(OUT/'protocol.json')))
    save(OUT/'execution.json',dict(seconds=time.monotonic()-start,new_local_encodings_this_run=matcher.new,cache_hits_this_run=matcher.cache_hits,new_generation_calls=0))
    save(OUT/'canonical-image-hashes.json',hashes)
    status('selections_sealed')

if __name__=='__main__':main()
