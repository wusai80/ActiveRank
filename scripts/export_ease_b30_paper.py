"""Export the current B30/H200 paper data from frozen question-level results."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from evaluate_gme_baseline131 import paired
PAPER=ROOT/'paper/sigir'
OUT=ROOT/'outputs/mmqa-common400-b30-main-20261202'
load=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    bdir=ROOT/'outputs/mmqa-common400-h200-b40-20261202'
    hdir=ROOT/'outputs/mmqa-common400-deeper-initial-20261202'
    old=ROOT/'outputs/mmqa-common400-results-20261130'
    b=load(bdir/'summary.json');rs=load(bdir/'results400.json');hs=load(hdir/'summary.json');os=load(old/'summary.json')
    groups={};usage=Counter();initial_calls=0
    for stem in ('old100-common400','validation300'):
        run=ROOT/f'outputs/mmqa-{stem}-run-20261130'
        groups.update(load(run/'evaluation-contract.json')['table_groups'])
        summary=load(run/'summary.json');usage.update(summary['initial_usage'])
    assert len(rs)==len({r['qid'] for r in rs})==400
    initial_tokens=usage['input_tokens']+usage['output_tokens']
    assert initial_tokens==13062181
    # Existing paired helper reads only outcomes and table-group identities.
    paired_rows=[dict(qid=r['qid'],outcomes={m:v['complete'] for m,v in r['budgets']['30'].items()}) for r in rs]
    comparisons=[paired(paired_rows,'initial_jump',m,[groups[r['qid']] for r in rs]) for m in ('equal_filtered_prefix','initial_filtered_prefix')]
    stats=b['overall']['stats']['30']
    rows=[]
    for method,label in [('equal_filtered_prefix','Equal quotas'),('initial_filtered_prefix','Initial quotas + prefix'),('initial_jump','EASE')]:
        s=stats[method];total=sum(r['budgets']['30'][method]['selected'] for r in rs)
        rows.append(dict(method=method,label=label,**s,selected_total=total,controller_tokens=initial_tokens,
            records_per_1k_tokens=1000*total/initial_tokens))
    horizon=[dict(horizon=int(h),complete=v['methods']['initial_jump']['complete'],raw=v['raw_complete'],eligible=v['eligible_complete']) for h,v in hs['overall']['horizons'].items()]
    data=dict(questions=400,budget=30,horizon=200,rows=rows,comparisons=comparisons,
        cohorts={c:dict(questions=v['questions'],stats=v['stats']['30']) for c,v in b['cohorts'].items()},
        horizon_fixed_initial_quota=horizon,b40=b['overall']['stats']['40'],b40_paired=b['overall']['b40_vs_b30'],
        historical_h36=dict(coverage=os['coverage'],stats=os['stats'],paired=os['paired']),
        initial_usage=dict(usage),initial_tokens=initial_tokens,new_llm_calls=0,
        distinction='Main180 recalculates local initial quotas atH200. Fixed-quota horizon diagnostic179 retains the originalH36-derived quotas.',
        h200_gme_status='not_tested',h200_feedback_status='not_tested',
        h36_exact_allocator_replays=394,h36_exact_selector_replays=400,
        main_interpretation='Exploratory offline policy replay on previously evaluated official-train questions; no final-reader accuracy or token saving measured.')
    pins=[bdir/n for n in ('summary.json','results400.json','protocol.json','verification.json')]+[hdir/'summary.json',old/'summary.json',Path(__file__)]
    pins += [ROOT/f'outputs/mmqa-{stem}-run-20261130'/name
             for stem in ('old100-common400','validation300')
             for name in ('summary.json','evaluation-contract.json')]
    data['provenance']={str(p.relative_to(ROOT)):sha(p) for p in pins}
    OUT.mkdir(exist_ok=True)
    for p in (OUT/'summary.json',PAPER/'generated/b30-h200-main.json'):
        p.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
    (OUT/'results400.json').write_text(json.dumps([dict(qid=r['qid'],cohort=r['cohort'],methods=r['budgets']['30']) for r in rs],indent=2)+'\n')
    lines=['Current main experiment: B30, H200,400 questions.','EASE = cached LLM initial semantics + locally recomputed quotas + non-prefix selection.','']
    for r in rows:lines.append(f"{r['label']}: {r['complete']}/400 ({r['coverage_percent']:.2f}%), recall {r['macro_recall_percent']:.2f}%, mean records {r['mean_selected']:.3f}")
    lines+=['','B30 primary result180 supersedes179 only as the chosen MAIN setting;179 remains the fixed-original-quota horizon ablation.',data['main_interpretation'],'GME H200 and feedback H200: pending. New LLM calls:0.']
    (OUT/'report.txt').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(comparisons=comparisons,initial_tokens=initial_tokens,rows=rows),indent=2))


if __name__=='__main__':main()
