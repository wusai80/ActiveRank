"""Evaluate sealed factorial/MMR plans, never tune policies from labels."""
from pathlib import Path
import gzip,hashlib,json,sys,tarfile
from collections import Counter
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts'),'/private/tmp/activerank-wide-eval-deps-20261124']
from finalize_ease_results_20261204 import paired

OUT=ROOT/'outputs/ease-attribution400-20261204'
load=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(name,d):(OUT/name).write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')

def main():
    target=OUT/'mmr';target.mkdir(exist_ok=True)
    with tarfile.open(OUT/'mmr-results.tar.gz') as tar:
        for m in tar.getmembers():assert m.name in ['protocol.json','selection-lock.json','summary.json','selections'] or (m.name.startswith('selections/') and '..' not in m.name)
        tar.extractall(target,filter='data')
    lock=load(OUT/'selection-lock.json');mlock=load(target/'selection-lock.json')
    assert sha(OUT/'protocol.json')==lock['protocol_sha256']
    assert sha(target/'protocol.json')==mlock['protocol_sha256']
    assert load(target/'protocol.json')['script_sha256']==sha(ROOT/'scripts/run_ease_mmr_cached_20261204.py')
    rows=[]
    for name,h in lock['files'].items():
        f=OUT/'selections'/name;assert sha(f)==h;rows.append(load(f))
    rows.sort(key=lambda r:r['index']);assert len(rows)==400 and len({r['qid'] for r in rows})==400
    mmr={}
    for name,h in mlock['files'].items():
        f=target/'selections'/name;assert sha(f)==h;r=load(f);mmr[r['qid']]=r
    assert set(mmr)=={r['qid'] for r in rows}
    gdir=ROOT/'outputs/mmqa-gme-common400-h800-20261204';glock=load(gdir/'selection-lock.json')
    assert sha(gdir/'all-selections.json')==glock['sha256']
    reference={r['qid']:r for r in load(gdir/'all-selections.json')}
    groups={}
    for c in ('old100-common400','validation300'):groups.update(load(ROOT/f'outputs/mmqa-{c}-run-20261130/evaluation-contract.json')['table_groups'])
    # All decisions have been sealed and verified before loading labels.
    with gzip.open(ROOT/'data/mmqa/MMQA_train.jsonl.gz','rt') as f:
        gold={q['qid']:{s:{e['doc_id'] for e in q['supporting_context'] if e['doc_part']==s} for s in ('text','image')}
              for line in f if (q:=json.loads(line))['qid'] in mmr}
    results=[]
    for r in rows:
        g=gold[r['qid']];methods={}
        allplans=dict(r['methods'])
        allplans.update({'gme_mmr_'+l:m for l,m in mmr[r['qid']]['methods'].items()})
        for m in ('gme','ease'):
            v=reference[r['qid']]['arms']['800'][m];allplans[m+'_reference']=dict(docs=v['strict_docs'],paid=v['paid'])
        for name,m in allplans.items():
            ds={s:set(v) for s,v in m['docs'].items()};assert sum(len(v) for v in m['docs'].values())==m['paid']
            methods[name]=dict(complete=all(g[s]<=ds[s] for s in g),recall=sum(len(g[s]&ds[s]) for s in g)/sum(map(len,g.values())),
                paid=m['paid'],source_counts={s:len(v) for s,v in m['docs'].items()},metadata_scanned=sum(m.get('scans',{}).values()))
        results.append(dict(qid=r['qid'],index=r['index'],cohort=r['cohort'],initial_valid=r['initial_valid'],quota_normalized=r['quota_normalized'],quota_differs_from_equal=r['quotas']['llm']!=r['quotas']['equal'],metrics=methods))
    def aggregate(rs):
        return {m:dict(n=len(rs),complete=sum(r['metrics'][m]['complete'] for r in rs),coverage_percent=100*sum(r['metrics'][m]['complete'] for r in rs)/len(rs),
                       recall_percent=100*sum(r['metrics'][m]['recall'] for r in rs)/len(rs),mean_records=sum(r['metrics'][m]['paid'] for r in rs)/len(rs),
                       mean_scanned=sum(r['metrics'][m]['metadata_scanned'] for r in rs)/len(rs)) for m in rs[0]['metrics']}
    contrasts=[('quota_effect_prefix','llm_prefix_needs','equal_prefix_needs'),('quota_effect_jump','llm_jump_needs','equal_jump_needs'),
        ('jump_effect_equal','equal_jump_needs','equal_prefix_needs'),('jump_effect_llm','llm_jump_needs','llm_prefix_needs'),
        ('needs_effect_equal_jump','equal_jump_needs','equal_jump_query'),('needs_effect_llm_jump','llm_jump_needs','llm_jump_query'),
        ('quota_effect_query_jump','llm_jump_query','equal_jump_query'),('initial_llm_vs_no_llm','llm_jump_needs','equal_jump_query'),
        ('full_reference_vs_no_llm','ease_reference','equal_jump_query'),('full_reference_vs_initial','ease_reference','llm_jump_needs'),
        ('no_llm_vs_gme','equal_jump_query','gme_reference'),('full_reference_vs_mmr','ease_reference','gme_mmr_0.5')]
    contrasts += [(f'mmr_{l}_vs_gme','gme_mmr_'+l,'gme_reference') for l in ('0.5','0.75','0.9')]
    def comparisons(rs):
        return {name:dict(a=a,b=b,**paired([r['metrics'][a]['complete'] for r in rs],[r['metrics'][b]['complete'] for r in rs],[groups[r['qid']] for r in rs])) for name,a,b in contrasts}
    matched=[r for r in results if not r['quota_normalized']]
    affected=[r for r in results if r['quota_differs_from_equal']]
    assert len(matched)==378
    primary=comparisons(results)
    # Family is declared in the script, and all contrasts are retained.
    previous=0.
    for i,name in enumerate(sorted(primary,key=lambda k:primary[k]['mcnemar_exact_two_sided_p'])):
        previous=max(previous,min(1.,(len(primary)-i)*primary[name]['mcnemar_exact_two_sided_p']))
        primary[name]['holm_p_declared_contrasts']=previous
    summary=dict(n=400,budget=30,horizon=800,methods=aggregate(results),comparisons=primary,
        original_total30_subset=dict(n=len(matched),methods=aggregate(matched),comparisons=comparisons(matched)),
        non_equal_quota_subset=dict(n=len(affected),methods=aggregate(affected),comparisons=comparisons(affected)),
        cohorts={c:aggregate([r for r in results if r['cohort']==c]) for c in ('old100-common400','validation300')},
        quota_normalized=sum(r['quota_normalized'] for r in results),initial_semantic_failures=sum(not r['initial_valid'] for r in results),
        underfilled={m:sum(r['metrics'][m]['paid']<30 for r in results) for m in results[0]['metrics']},
        new_llm_calls=0,local_execution=load(OUT/'execution.json'),mmr_execution=load(target/'summary.json'),
        qualification='Previously exposed400; fixed cached initial semantic state, no new feedback or answers. Reference EASE250 uses its historical checkpoint/stops, so its difference to the initial-only factorial is not a pure feedback ablation. Query-only equal controls use no LLM-derived inputs. All MMR lambdas reported,0.5 declared primary before scoring.')
    save('results400.json',results);save('summary.json',summary)
    save('verification.json',dict(questions=400,method_question_metrics=400*len(results[0]['metrics']),
         seal_before_gold=True,selection_lock_sha256=sha(OUT/'selection-lock.json'),mmr_selection_lock_sha256=sha(target/'selection-lock.json'),
         evaluator_sha256=sha(__file__),new_generation_calls=0,mmr_lambda1_checks=400,mmr_query_score_checks=640000,
         original_total30_subset=378,quota_normalized=22,underfilled=summary['underfilled']))
    print(json.dumps(dict(methods=summary['methods'],comparisons={k:{f:v for f,v in p.items() if f in ['delta_pp','wins','losses','table_cluster_bootstrap95_pp','mcnemar_exact_two_sided_p']} for k,p in primary.items()},quota_normalized=summary['quota_normalized'],initial_semantic_failures=summary['initial_semantic_failures']),indent=2))

if __name__=='__main__':main()
