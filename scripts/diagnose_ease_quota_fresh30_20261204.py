"""Post-hoc allocation envelope; unchanged label-blind selector, zero model calls."""
import gzip,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts'),'/private/tmp/activerank-wide-eval-deps-20261124']
import run_ease_quota_fresh30_20261204 as r
from activeprobe.cheap_queue_metadata import title_key
OUT=ROOT/'outputs/ease-quota-fresh30-opportunity-20261204'

def main():
    r.install();p=r.load(r.OUT/'protocol.json');r.base.verify(p)
    OUT.mkdir(exist_ok=True)
    r.save(OUT/'protocol.json',dict(kind='Post-hoc diagnostic, not an online algorithm or held-out predictive result',
        budget=30,horizon=800,text_quotas=list(range(2,29)),new_llm_calls=0,
        policy='Unchanged frozen selector and initial semantics; enumerate all quotas only to measure retrospective headroom. No tuning.',
        timing='Primary30 results already evaluated before this diagnostic. Construct and seal all grid selections before reloading support labels.',
        inputs={str(f):r.sha(f) for f in (Path(__file__),ROOT/'scripts/ease_frozen_stream_selector.py',r.OUT/'protocol.json',r.OUT/'selection-lock.json')}))
    ranks,cats,_,tables,_=r.base.old.resources();grids=[]
    for q in p['questions']:
        dest=OUT/'selections'/f"{q['qid']}.json"
        if dest.exists():grids.append(r.load(dest));continue
        term=r.load(r.OUT/'terminal'/f"{q['qid']}.json")
        if term['initial_valid']:
            a=r.load(r.OUT/'initial'/f"{q['qid']}.json");notes=r.load(r.OUT/'profiles'/f"{q['qid']}.json")['notes'];texts=[n['text'] for n in notes]
            bound={title_key(t) for hh in a['parameters']['hypotheses'].values() for x in hh.values() for t in x['entity_titles']}
        else:texts=[q['question']];bound=set()
        order=dict(text=ranks[q['qid']]['text'],image=ranks[q['qid']]['image_clip'])
        methods=r.select(q['question'],order,cats,tables[q['qid']],texts,bound,{str(k):dict(text=k,image=30-k) for k in range(2,29)},p['config'],r.matcher(),lambda did:r.sha(r.base.old.canonical(did)))
        for m in term['methods'].values():assert methods[str(m['quotas']['text'])]['docs']==m['docs']
        out=dict(**q,initial_valid=term['initial_valid'],methods=methods);r.save(dest,out);grids.append(out)
    fs=list((OUT/'selections').glob('*.json'));assert len(fs)==30
    r.save(OUT/'selection-lock.json',dict(files={f.name:r.sha(f) for f in fs},protocol_sha256=r.sha(OUT/'protocol.json')))
    ids={q['qid'] for q in grids}
    with gzip.open(ROOT/'data/mmqa/MMQA_train.jsonl.gz','rt') as f:
        gold={q['qid']:{s:{x['doc_id'] for x in q['supporting_context'] if x['doc_part']==s} for s in ('text','image')} for line in f if (q:=json.loads(line))['qid'] in ids}
    out=[]
    for q in grids:
        g=gold[q['qid']];valid=[int(k) for k,m in q['methods'].items() if all(g[s]<=set(m['docs'][s]) for s in g)]
        term=r.load(r.OUT/'terminal'/f"{q['qid']}.json")
        raw=all(g[s]<=set(ranks[q['qid']]['image_clip' if s=='image' else 'text'][:800]) for s in g)
        source_good={s:[m['quotas'][s] for m in q['methods'].values() if g[s]<=set(m['docs'][s])] for s in g}
        out.append(dict(qid=q['qid'],index=q['index'],initial_valid=q['initial_valid'],successful_text_quotas=sorted(valid),oracle_feasible=bool(valid),raw_available=raw,
            minimum_source_quota={s:min(v) if v else None for s,v in source_good.items()},
            failure_reason='feasible' if valid else 'outside_H800' if not raw else 'source_exceeds28_or_selector_miss' if any(not v for v in source_good.values()) else 'combined_exceeds30',
            actual_quotas={n:m['quotas'] for n,m in term['methods'].items()}))
    from collections import Counter
    summary=dict(n=30,diagnostic_oracle=sum(x['oracle_feasible'] for x in out),
        equal15=sum(15 in x['successful_text_quotas'] for x in out),fixed18=sum(18 in x['successful_text_quotas'] for x in out),
        equal_misses_rescuable=[x['index'] for x in out if x['oracle_feasible'] and 15 not in x['successful_text_quotas']],
        failure_reasons=dict(Counter(x['failure_reason'] for x in out)),
        source_quota_grid_plans=810,existing_arm_checks=120,new_llm_calls=0,new_local_encodings=r.matcher().new,
        qualification='Post-hoc label-based upper envelope for this frozen selector; never claim these quotas are predicted or deployable. Primary outcomes unchanged.')
    r.save(OUT/'results.json',out);r.save(OUT/'summary.json',summary);print(json.dumps(summary))
if __name__=='__main__':main()
