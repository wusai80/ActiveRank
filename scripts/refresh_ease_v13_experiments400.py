"""Refresh v13's experiment suite from frozen400 outputs; no model calls.

Replays B10/B20/B30 with original anchors; keeps H36 feedback and H200
initial-policy results distinct. Does not alter problem definition or Figure1.
"""
from pathlib import Path
from collections import Counter
import gzip
import hashlib
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from replay_mmqa_budget_10_20_30 import proportional_prefix,credited_docs
PAPER=ROOT/'paper/sigir'
OUT=ROOT/'outputs/mmqa-v13-experiment-refresh400-20261202'
load=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
SOURCES=('text','image')
H36_METHODS=('equal_fixed_prefix','llm_initial_fixed_prefix','joint_dynamic','gme_raw_fixed_top30')
H200_METHODS=('equal_filtered_prefix','initial_filtered_prefix','initial_jump')


def write(p,value):p.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')


def table(file,caption,label,headers,rows,align,wide=False):
    env='table*' if wide else 'table'
    t='\n'.join([r'\begin{'+env+'}[t]',r'\centering',r'\small',r'\caption{'+caption+'}',r'\label{'+label+'}',
        r'\begin{tabular}{@{}'+align+r'@{}}',r'\toprule',' & '.join(headers)+r' \\',r'\midrule']+
        [' & '.join(map(str,r))+r' \\' for r in rows]+[r'\bottomrule',r'\end{tabular}',r'\end{'+env+'}'])
    (PAPER/'generated'/file).write_text(t+'\n')


def main():
    OUT.mkdir(exist_ok=True)
    olddir=ROOT/'outputs/mmqa-common400-results-20261130'
    hdir=ROOT/'outputs/mmqa-common400-deeper-initial-20261202'
    bdir=ROOT/'outputs/mmqa-common400-h200-b40-20261202'
    old=load(olddir/'summary.json');oldrows=load(olddir/'results400.json');byqid={r['qid']:r for r in oldrows}
    bs=load(bdir/'summary.json');br={r['qid']:r for r in load(bdir/'results400.json')}
    pins={};initial=Counter();total=Counter();allplans=[];checks=0
    def read(p):pins[str(p.relative_to(ROOT))]=sha(p);return load(p)
    for p in [olddir/'summary.json',olddir/'results400.json',hdir/'summary.json',bdir/'summary.json',bdir/'results400.json',Path(__file__)]:
        pins[str(p.relative_to(ROOT))]=sha(p)
    for cohort,stem in [('original100_reconciled','old100-common400'),('fresh300','validation300')]:
        run=ROOT/f'outputs/mmqa-{stem}-run-20261130';gme=ROOT/f'outputs/mmqa-{stem}-gme-20261130'
        sums=read(run/'summary.json');initial.update(sums['initial_usage']);total.update(sums['usage'])
        selection_lock=read(run/'all-selection-lock.json');gme_lock=read(gme/'remote-results/encoder-summary.json')['terminal_hashes']
        for q in read(run/'protocol.json')['questions']:
            filename=q['qid']+'.json';ap=run/'all-selections'/filename
            assert sha(ap)==selection_lock[filename]
            archived=read(ap);terminal=read(run/'terminal'/filename);comp=read(run/'comparator-plans'/filename)
            sp=gme/'remote-results/terminal'/f"P{q['index']:03}.json";assert sha(sp)==gme_lock[sp.name]
            scored=read(sp);assert scored['qid']==q['qid']
            ordered=sorted(scored['scores'],key=lambda r:(-r['score'],r['id']))
            timeline=comp['timeline'];full={m:{s:archived['methods'][m]['details'][s]['read_ids'] for s in SOURCES} for m in H36_METHODS}
            anchors={s:full['llm_initial_fixed_prefix'][s][:2] for s in SOURCES}
            cp=terminal['checkpoint_paid'] or anchors
            hsource=read(hdir/'selections'/filename);high=read(bdir/'selections'/filename)['budgets']['30']['methods'];ht=hsource['timeline']
            per={}
            for budget in (10,20,30):
                low_plans=dict(equal_fixed_prefix={s:[r['id'] for r in timeline[s] if r['action']=='read'][:budget//2] for s in SOURCES},
                    llm_initial_fixed_prefix=proportional_prefix(full['llm_initial_fixed_prefix'],anchors,budget),
                    joint_dynamic=proportional_prefix(full['joint_dynamic'],cp,budget),
                    gme_raw_fixed_top30={s:[r['id'] for r in ordered[:budget] if r['library']==s] for s in SOURCES})
                high_plans={}
                for m in H200_METHODS:
                    if m=='equal_filtered_prefix': high_plans[m]={s:[r['id'] for r in ht[s] if r['action']=='read'][:budget//2] for s in SOURCES}
                    else:
                        f={s:high[m]['details'][s]['read_ids'] for s in SOURCES}
                        high_plans[m]=proportional_prefix(f,{s:f[s][:2] for s in SOURCES},budget)
                per[str(budget)]={}
                for horizon,plans,ts,reference in [(36,low_plans,timeline,archived['methods']),(200,high_plans,ht,high)]:
                    packed={}
                    for m,sel in plans.items():
                        assert sum(map(len,sel.values()))<=budget
                        docs=credited_docs(ts,sel,raw=m=='gme_raw_fixed_top30')
                        if budget==30:
                            assert all(sel[s]==reference[m]['details'][s]['read_ids'] for s in SOURCES),(q['qid'],m,'IDs')
                            assert all(set(docs[s])==set(reference[m]['selected_doc_ids'][s]) for s in SOURCES),(q['qid'],m,'aliases')
                            checks+=1
                        packed[m]=dict(ids=sel,docs=docs,count=sum(map(len,sel.values())))
                    per[str(budget)][str(horizon)]=packed
            for l,h in [(10,20),(20,30)]:
                for horizon in ('36','200'):
                    for m in per[str(l)][horizon]:
                        assert all(set(per[str(l)][horizon][m]['ids'][s])<=set(per[str(h)][horizon][m]['ids'][s]) for s in SOURCES)
            allplans.append(dict(qid=q['qid'],cohort=cohort,budgets=per))
    assert len(allplans)==400 and checks==2800
    write(OUT/'selections.json',allplans)
    write(OUT/'selection-lock.json',dict(selections_sha256=sha(OUT/'selections.json'),input_hashes=pins))
    # Only the scoring phase reads official evidence annotations.
    wanted={r['qid'] for r in allplans}
    with gzip.open(ROOT/'data/mmqa/MMQA_train.jsonl.gz','rt') as f:
        gold={q['qid']:{s:{e['doc_id'] for e in q['supporting_context'] if e['doc_part']==s} for s in SOURCES}
              for line in f if (q:=json.loads(line))['qid'] in wanted}
    results=[]
    for r in allplans:
        g=gold[r['qid']]
        for budget,scopes in r['budgets'].items():
            for horizon,methods in scopes.items():
                for m,sel in methods.items():
                    covered=all(g[s]<=set(sel['docs'][s]) for s in SOURCES)
                    recall=sum(len(g[s]&set(sel['docs'][s])) for s in SOURCES)/sum(map(len,g.values()))
                    if budget=='30':
                        expected=byqid[r['qid']]['details'][m] if horizon=='36' else br[r['qid']]['budgets']['30'][m]
                        assert covered==expected.get('covered',expected.get('complete'))
                        assert abs(recall-expected['recall'])<1e-12
                    results.append(dict(qid=r['qid'],cohort=r['cohort'],horizon=int(horizon),budget=int(budget),method=m,covered=covered,recall=recall,selected_count=sel['count']))
    write(OUT/'budget-results.json',results)
    stats=[]
    for horizon,methods in [(36,H36_METHODS),(200,H200_METHODS)]:
        for budget in (10,20,30):
            for m in methods:
                x=[r for r in results if r['horizon']==horizon and r['budget']==budget and r['method']==m]
                assert len(x)==400
                stats.append(dict(horizon=horizon,budget=budget,method=m,questions=400,covered=sum(r['covered'] for r in x),
                    coverage_percent=sum(r['covered'] for r in x)/4,macro_recall_percent=sum(r['recall'] for r in x)/4,
                    mean_selected=sum(r['selected_count'] for r in x)/400))
    ablation=[]
    chain=['llm_initial_fixed_prefix','static_jump','candidate_only','candidate_stop','joint_dynamic']
    for before,after in zip(chain,chain[1:]):
        a=[r['details'][before] for r in oldrows];b=[r['details'][after] for r in oldrows]
        ablation.append(dict(before=before,after=after,
            wins=sum(y['covered'] and not x['covered'] for x,y in zip(a,b)),losses=sum(x['covered'] and not y['covered'] for x,y in zip(a,b)),
            recall_improves=sum(y['recall']>x['recall']+1e-12 for x,y in zip(a,b)),recall_declines=sum(y['recall']<x['recall']-1e-12 for x,y in zip(a,b)),
            fewer_records=sum(y['selected_count']<x['selected_count'] for x,y in zip(a,b)),more_records=sum(y['selected_count']>x['selected_count'] for x,y in zip(a,b)),
            record_delta=sum(y['selected_count']-x['selected_count'] for x,y in zip(a,b)),
            quota_changed=sum(y['selected_source_counts']!=x['selected_source_counts'] for x,y in zip(a,b))))
    newdata=dict(questions=400,stats=stats,ablation=ablation,h36=old,h200=bs,
        horizons_fixed_original_quotas=read(hdir/'summary.json')['overall']['horizons'],
        initial_usage=dict(initial),total_usage=dict(total),incremental_llm_calls=0,
        b30_exact_reproduction_checks=checks,all_selections_nested=True,
        qualification='H36 full feedback and global controls; H200 initial-policy replay only. Same v13 proportional merge, frozen decisions; no new budget-conditioned inference.')
    write(OUT/'summary.json',newdata);write(PAPER/'generated/v13-refresh400.json',newdata)
    budgetdata=dict(questions=400,budgets=[10,20,30],stats=[r for r in stats if r['horizon']==36],incremental_llm_calls=0,
        b30_exact_per_question_reproduction=True,all_checkpoint_evidence_retained=True,nested_selections=True,qualification=newdata['qualification'])
    write(PAPER/'generated/budget-replay-summary.json',budgetdata)
    tokendata=load(PAPER/'generated/records-per-token-summary.json')
    tokenrows=tokendata['rows']
    for r in tokenrows:
        m=r['method'];tokens=(total if m in ('candidate_only','candidate_stop','joint_dynamic') else initial)
        cost=0 if m.startswith('gme_raw_') else tokens['input_tokens']+tokens['output_tokens']
        r.update(controller_tokens=cost,selected_records=old['stats'][m]['selected_total'],
                 records_per_1k_tokens=1000*old['stats'][m]['selected_total']/cost if cost else None)
        if 'selected_total' in r:r['selected_total']=old['stats'][m]['selected_total']
    tokendata.update(questions=400,rows=tokenrows,qualification='H36 full v13 method suite on400; H200 initial-policy throughput reported separately in text.')
    write(PAPER/'generated/records-per-token-summary.json',tokendata)
    # Preserve the same baseline lineup and J/P/S/Q ablation table as v13.
    names=[('equal_fixed_prefix','Equal fixed quotas'),('best_global_fixed_prefix','Calibrated fixed quotas'),('llm_initial_fixed_prefix','Initial-LLM fixed prefixes'),('gme_fixed_top30','GME Top-30 (filtered)'),('gme_adaptive_k',r'Adaptive-$k$ (filtered)'),('joint_dynamic','Full method'),('gme_raw_fixed_top30','GME Top-30 (raw)'),('gme_raw_adaptive_k',r'Adaptive-$k$ (raw)')]
    table('results_table.tex',r'400 shared-corpus questions, $B=30$, $H=36$. Same full-policy and baseline lineup as v13; raw GME controls omit LLM filtering. Coverage and recall are percentages. H200 replay is reported separately.','tab:results',['Method','Cov.','Recall',r'$|C|$'],
        [[label,f"{100*old['stats'][m]['coverage']:.2f}",f"{100*old['stats'][m]['macro_evidence_recall']:.2f}",f"{old['stats'][m]['mean_selected']:.2f}"] for m,label in names],'lrrr')
    names=['Initial fixed prefixes','+ Cheap jumping','+ Candidate feedback','+ Stop decision','+ Dynamic quotas (full)']
    rows=[]
    for i,(m,label) in enumerate(zip(chain,names)):
        x=old['stats'][m];rows.append([label]+[int(j<i) for j in range(4)]+[f"{100*x['coverage']:.2f}",f"{100*x['macro_evidence_recall']:.2f}",f"{x['mean_selected']:.2f}",'--' if i==0 else f"{ablation[i-1]['wins']}/{ablation[i-1]['losses']}"])
    table('ablation_table.tex',r'Cumulative ablation on400 shared-corpus questions, $B=30$, $H=36$. $J$: jumping; $P$: candidate priorities; $S$: stopping; $Q$: quota revision. Feedback variants share a checkpoint and model response. W/L compares with the preceding row. This is not an H200 feedback rerun.','tab:ablation',
        ['Variant',r'$J$',r'$P$',r'$S$',r'$Q$','Cov.','Recall',r'$|C|$','W/L'],rows,'lccccrrrr',True)
    table('h200_replay_table.tex',r'Wider-access initial-policy replay on the same400 questions, $B=30$, $H=200$. Cached semantic judgments are reused and local initial quotas recomputed. Feedback and GME have not been rerun at this horizon.','tab:h200-replay',
        ['Method','Cov.','Recall',r'$|C|$'],[[label,f"{bs['overall']['stats']['30'][m]['coverage_percent']:.2f}",f"{bs['overall']['stats']['30'][m]['macro_recall_percent']:.2f}",f"{bs['overall']['stats']['30'][m]['mean_selected']:.2f}"] for m,label in [('equal_filtered_prefix','Equal eligible prefixes'),('initial_filtered_prefix','Initial-LLM prefixes'),('initial_jump','EASE initial policy')]],'lrrr')
    table('h200_budget_table.tex',r'Additional H200 B10/B20/B30 truncation of the initial-policy replay. Entries are complete-coverage counts out of400; no new budget-conditioned judgments are made.','tab:h200-budget',
        ['Method','B10','B20','B30'],[[label]+[next(r['covered'] for r in stats if r['horizon']==200 and r['budget']==b and r['method']==m) for b in (10,20,30)] for m,label in [('equal_filtered_prefix','Equal eligible prefixes'),('initial_filtered_prefix','Initial-LLM replay'),('initial_jump','EASE initial replay')]],'lrrr')
    print(json.dumps(dict(ablation=ablation,budget_stats=stats,initial_tokens=initial['input_tokens']+initial['output_tokens'],total_tokens=total['input_tokens']+total['output_tokens']),indent=2))


if __name__=='__main__':main()
