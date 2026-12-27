"""Restore all-method overview with current exact-only H36 controls; no inference."""
import gzip
import hashlib
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts'),'/private/tmp/activerank-wide-eval-deps-20261124']
from activeprobe.rag_baseline_adapters import Upstream,adaptive_k

OUT=ROOT/'outputs/ease-general-results-20261204'
RUN=ROOT/'outputs/mmqa-best400-run-20261203'
GME=ROOT/'outputs/mmqa-gme-common400-h800-20261204'
FINAL=ROOT/'outputs/ease-final-results-20261204'
SOURCES=('text','image')
PINS={}

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):
    PINS[str(p.relative_to(ROOT))]=sha(p)
    return json.loads(p.read_text())
def save(n,v):(OUT/n).write_text(json.dumps(v,indent=2)+'\n')

def main():
    OUT.mkdir(exist_ok=True)
    base=load(GME/'all-selections.json');glock=load(GME/'selection-lock.json')
    assert sha(GME/'all-selections.json')==glock['sha256']
    enc=load(GME/'remote-results/encoder-summary.json');lock=load(RUN/'selection-lock.json')
    old={r['qid']:r for r in load(RUN/'results400.json')}
    replay={r['qid']:r for r in load(FINAL/'replay-results400.json')}
    upstream=Upstream(ROOT/'upstream/rag-baseline-sources-20261126')
    plans=[]
    for q in base:
        qid=q['qid'];p=load(RUN/'plans'/f'{qid}.json');tp=RUN/'terminal'/f'{qid}.json'
        assert sha(tp)==lock['terminal_hashes'][tp.name];t=load(tp)
        fp=GME/'remote-results/terminal'/f"P{q['index']:03}.json"
        assert sha(fp)==enc['terminal_hashes'][fp.name];scores=load(fp)['scores']
        rows={r['id']:r for rs in p['timeline'].values() for r in rs}
        byid={r['id']:r for r in scores}
        assert all(byid[k]['doc_id']==r['doc_id'] for k,r in rows.items())
        methods={}
        def pack(ids):
            return dict(ids=ids,docs={s:[byid[i]['doc_id'] for i in ids if byid[i]['library']==s] for s in SOURCES},paid=len(ids))
        for m in ('equal_fixed_prefix','llm_initial_fixed_prefix','static_jump','ease'):
            ids=[i for s in SOURCES for i in t['methods'][m]['details'][s]['read_ids']]
            methods[m+'_h36']=pack(ids)
        eligible={s:[r['id'] for r in p['timeline'][s] if r['action']=='read'] for s in SOURCES}
        caps={s:len(v) for s,v in eligible.items()}
        quota={'text':min(13,caps['text']),'image':min(17,caps['image'])}
        for s in SOURCES:quota[s]+=min(30-sum(quota.values()),caps[s]-quota[s])
        methods['calibrated_fixed_h36']=pack([i for s in SOURCES for i in eligible[s][:quota[s]]])
        candidates=[dict(byid[i],score_space='gme-official-unit-cosine') for ids in eligible.values() for i in ids]
        sel=adaptive_k(upstream,candidates,score_space='gme-official-unit-cosine',cap=30)
        methods['gme_filtered_h36']=pack(sel['ordered_ids'][:30])
        methods['adaptive_filtered_h36']=pack(sel['selected_ids'])
        for h in ('36','800'):
            g=q['arms'][h]['gme'];methods['gme_raw_h'+h]=dict(docs=g['strict_docs'],paid=g['paid'])
            candidates=[dict(r,score_space='gme-official-unit-cosine') for r in scores if r['rank']<=int(h)]
            sel=adaptive_k(upstream,candidates,score_space='gme-official-unit-cosine',cap=30)
            methods['adaptive_raw_h'+h]=pack(sel['selected_ids'])
        e=q['arms']['800']['ease'];methods['ease_h800']=dict(docs=e['strict_docs'],paid=e['paid'])
        assert all(v['paid']<=30 for v in methods.values())
        plans.append(dict(qid=qid,methods=methods))
    assert len(plans)==400
    save('selections.json',plans)
    save('selection-lock.json',dict(sha256=sha(OUT/'selections.json'),inputs=PINS,script_sha256=sha(__file__)))
    with gzip.open(ROOT/'data/mmqa/MMQA_train.jsonl.gz','rt') as f:
        gold={q['qid']:{s:{e['doc_id'] for e in q['supporting_context'] if e['doc_part']==s} for s in SOURCES}
              for line in f if (q:=json.loads(line))['qid'] in old}
    results=[]
    for p in plans:
        g=gold[p['qid']];metrics={}
        for m,v in p['methods'].items():
            ds={s:set(v['docs'][s]) for s in SOURCES}
            metrics[m]=dict(complete=all(g[s]<=ds[s] for s in SOURCES),recall=sum(len(g[s]&ds[s]) for s in SOURCES)/sum(map(len,g.values())),paid=v['paid'])
        for m in ('equal_fixed_prefix','llm_initial_fixed_prefix','static_jump','ease'):
            assert metrics[m+'_h36']['complete']==old[p['qid']]['metrics'][m]['strict_complete']
            assert metrics[m+'_h36']['paid']==old[p['qid']]['metrics'][m]['selected']
        for h in ('36','800'):
            a=metrics['adaptive_raw_h'+h];b=replay[p['qid']]['adaptive'][h]
            assert a['complete']==b['strict_complete'] and a['paid']==b['paid'] and abs(a['recall']-b['strict_recall'])<1e-12
        results.append(dict(qid=p['qid'],metrics=metrics))
    stats={m:dict(complete=sum(r['metrics'][m]['complete'] for r in results),
                 coverage_percent=100*sum(r['metrics'][m]['complete'] for r in results)/400,
                 recall_percent=100*sum(r['metrics'][m]['recall'] for r in results)/400,
                 mean_records=sum(r['metrics'][m]['paid'] for r in results)/400) for m in results[0]['metrics']}
    save('results400.json',results)
    save('summary.json',dict(questions=400,budget=30,metric='strict document-ID complete support coverage',methods=stats,new_llm_calls=0,new_encoder_calls=0,
         protocol='H36 internal/filtered controls share current exact-only image screening. Fixed calibrated target remains13text/17image, transfer only unusable slots. Raw GME/Adaptive-k use original scores. H800 EASE retains prior selected set. All choices sealed before label evaluation.'))
    print(json.dumps(stats,indent=2))

if __name__=='__main__':main()
