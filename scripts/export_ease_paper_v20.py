"""Export one-cohort quality/cost tables and cached B10/B20/B30 diagnostics."""
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import mean

from replay_mmqa_budget_10_20_30 import proportional_prefix

ROOT=Path(__file__).resolve().parents[1]
PAPER=ROOT/'paper/sigir'
RUN=ROOT/'outputs/ease-independent100-run-20261205'
EVAL=ROOT/'outputs/ease-independent100-evaluation-20261206'
FIF=ROOT/'outputs/fif-b30-independent100-20261206'
PILOT=ROOT/'outputs/fif-b30-pilot-20261206'
OUT=ROOT/'outputs/ease-paper-unified100-20261208'
SOURCES=('text','image')
load=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
LABELS={'A_equal_prefix':'Equal quotas + eligible prefixes',
        'B_initial_prefix':'Initial-LLM quotas + eligible prefixes',
        'C_equal_jump':'Equal quotas + non-prefix selection',
        'D_initial_jump':'Initial-LLM quotas + non-prefix selection',
        'E_ease':r'\textbf{EASE: checkpoint feedback}',
        'GME_raw_top30':'Original GME Top-30',
        'GME_raw_adaptive_k':r'Adaptive-$k$ + GME',
        'GME_needs_eligible_top30':'GME + needs and screening (adapted)',
        'FiF_final':'FiF-B30 (native retained output)',
        'FiF_acquired':r'FiF-B30 (all observed records)$^{\dagger}$'}

def save(p,d):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')

def table(name,caption,label,header,spec,rows,wide=False):
    env='table*' if wide else 'table'
    text=[f'\\begin{{{env}}}[t]',r'\centering\small',f'\\caption{{{caption}}}',f'\\label{{{label}}}',
          '\\begin{tabular}{@{}'+spec+'@{}}',r'\toprule',' & '.join(header)+r' \\',r'\midrule']
    text += [' & '.join(map(str,row))+r' \\' for row in rows]
    text += [r'\bottomrule',r'\end{tabular}',f'\\end{{{env}}}']
    (PAPER/'generated'/name).write_text('\n'.join(text)+'\n')

def metrics(selected,gold):
    hits=len(selected&gold);p=hits/len(selected) if selected else 0;r=hits/len(gold)
    return dict(complete=gold<=selected,precision=p,recall=r,f1=2*hits/(len(selected)+len(gold)),records=len(selected))

def aggregate(rows):
    return dict(complete=sum(r['complete'] for r in rows),**{k:mean(r[k] for r in rows) for k in ['precision','recall','f1','records']})

def main():
    OUT.mkdir(exist_ok=True)
    seals=load(EVAL/'all-selection-lock.json')['files']
    for name,h in seals.items():assert sha(EVAL/'selections'/name)==h
    sels=sorted([load(EVAL/'selections'/n) for n in seals],key=lambda r:r['index'])
    plans=[]
    for sel in sels:
        qid,index=sel['qid'],sel['index'];t=load(RUN/'terminal'/f'{qid}.json')
        anchors=t['checkpoint_paid'] or dict(text=['T01','T02'],image=['I01','I02'])
        raw=load(ROOT/'outputs/ease-independent100-gme-20261205/remote-results/terminal'/f'P{index:03}.json')
        lookup={r['id']:r['library']+':'+r['doc_id'] for r in raw['scores']}
        bs={}
        for b in (10,20,30):
            arms={}
            for method in ['A_equal_prefix','B_initial_prefix','E_ease']:
                full=sel['methods'][method]['selected']
                if method=='A_equal_prefix': ids={s:full[s][:b//2] for s in SOURCES}
                else:
                    a=anchors if method=='E_ease' else dict(text=['T01','T02'],image=['I01','I02'])
                    ids=proportional_prefix(full,a,b)
                arms[method]=[lookup[e] for s in SOURCES for e in ids[s]]
            arms['GME_raw_top30']=[r['library']+':'+r['doc_id'] for r in sorted(raw['scores'],key=lambda r:(-r['score'],r['id']))[:b]]
            for method,keys in arms.items():
                assert len(keys)==len(set(keys))<=b
                if b==30: assert set(keys)=={s+':'+i for s,ids in sel['methods'][method]['docs'].items() for i in ids}
            bs[str(b)]=arms
        for method in bs['10']:
            assert set(bs['10'][method])<=set(bs['20'][method])<=set(bs['30'][method])
        plans.append(dict(qid=qid,index=index,budgets=bs))
    save(OUT/'budget-plans.json',plans)
    save(OUT/'budget-selection-lock.json',dict(sha256=sha(OUT/'budget-plans.json'),new_llm_calls=0,
         protocol='Post-hoc truncation of B30 plans; preserve actual checkpoint and stopping; proportional source merge; no new budget-conditioned decisions'))
    prior={r['qid']:r for r in load(EVAL/'results100.json')}
    allmetrics={m:[] for m in LABELS};budgetmetrics={str(b):{m:[] for m in plans[0]['budgets'][str(b)]} for b in (10,20,30)}
    for sel,plan in zip(sels,plans):
        qid,index=sel['qid'],sel['index']; gold={s+':'+i for s,ids in prior[qid]['support_ids'].items() for i in ids}
        for m,v in sel['methods'].items():
            keys={s+':'+i for s,ids in v['docs'].items() for i in ids}
            allmetrics[m].append(metrics(keys,gold))
        base=PILOT if index<=2 else FIF
        terminal=load(base/'terminal'/f'P{index:03}.json');native=load(base/'native/details'/f'{index}.json')
        final={cid.replace('_',':',1) for (_,cid),score in native['retrieved_nids']}
        allmetrics['FiF_acquired'].append(metrics(set(terminal['acquired']),gold))
        allmetrics['FiF_final'].append(metrics(final,gold))
        for b,arms in plan['budgets'].items():
            for m,keys in arms.items():budgetmetrics[b][m].append(metrics(set(keys),gold))
    stats={m:aggregate(rs) for m,rs in allmetrics.items()}
    budgets={b:{m:aggregate(rs) for m,rs in arms.items()} for b,arms in budgetmetrics.items()}
    es=load(EVAL/'summary.json');fs=load(FIF/'summary100.json');audit=load(FIF/'llm-audit/summary.json')
    initial=es['initial_usage']['input_tokens']+es['initial_usage']['output_tokens'];et=es['usage']['input_tokens']+es['usage']['output_tokens']
    ft=fs['usage_including_reused_pilot']['input_tokens']+fs['usage_including_reused_pilot']['output_tokens']
    costs={}
    for m in LABELS:
        tokens,calls,observed=(0,0,0) if m.startswith('GME_raw') else (initial,198,400)
        if m=='E_ease': tokens,calls,observed=et,293,780
        if m.startswith('FiF'): tokens,calls,observed=ft,716,2166
        costs[m]=dict(tokens=tokens,calls=calls,mean_observed=observed/100,
          covered_per_million_tokens=stats[m]['complete']*1e6/tokens if tokens else None,
          covered_per_100_calls=stats[m]['complete']*100/calls if calls else None)
    result=dict(questions=100,quality=stats,costs=costs,budget_replay=budgets,
      incremental_llm_calls=0,source_hashes={str(p.relative_to(ROOT)):sha(p) for p in [EVAL/'results100.json',EVAL/'summary.json',FIF/'summary100.json',FIF/'selection-lock.json',FIF/'llm-audit/summary.json']})
    save(OUT/'summary.json',result);save(PAPER/'generated/unified100-results.json',result)
    table('unified100-main.tex',r'All approaches on the same 100 MMQA questions, H800 per source and B30. Precision, recall, and F1 are macro averages over annotated evidence IDs, not answer metrics. Records is mean context size. $\dagger$The acquired-union row also counts records FiF later discards; it is an observation-coverage diagnostic, not a second final-output method. FiF uses different observations and adaptive GME retrieval, so its rows are system comparisons.',
      'tab:results',['Method','Complete (\\%)','P (\\%)','R (\\%)','F1 (\\%)','Records'],'lrrrrr',
      [[LABELS[m],s['complete'],*[f"{100*s[k]:.2f}" for k in ['precision','recall','f1']],f"{s['records']:.2f}"] for m,s in stats.items()],True)
    table('unified100-cost.tex',r'Controller cost on the same 100 questions. Tokens/q includes input and output, in thousands; Obs./q counts distinct text/image records actually supplied to the LLM. $Y_T$ and $Y_L$ are completely covered questions per million tokens and per 100 calls. Initial-only controls share the same 198 calls. Raw GME and Adaptive-$k$ have no generative controller calls; encoder cost is not zero and their yields are undefined. FiF observation budgets and input rendering are not matched to EASE.',
      'tab:cost',['Method','Tokens/q (k)','Calls/q','Obs./q',r'$Y_T$',r'$Y_L$'],'lrrrrr',
      [[LABELS[m],f"{c['tokens']/100000:.2f}",f"{c['calls']/100:.2f}",f"{c['mean_observed']:.2f}",
        f"{c['covered_per_million_tokens']:.2f}" if c['tokens'] else '--',f"{c['covered_per_100_calls']:.2f}" if c['calls'] else '--'] for m,c in costs.items()],True)
    pairs=[('C_equal_jump','A_equal_prefix','Non-prefix, equal quotas'),('D_initial_jump','B_initial_prefix','Non-prefix, initial quotas'),('B_initial_prefix','A_equal_prefix','Initial quotas, prefixes'),('D_initial_jump','C_equal_jump','Initial quotas, non-prefix'),('E_ease','D_initial_jump','Checkpoint priorities/stopping')]
    lookup={(p['first'],p['second']):p for p in es['paired']}
    table('unified100-ablation.tex',r'Paired mechanism controls on the same 100 questions. Counts show complete coverage before and after the change. W/L gives paired wins/losses; intervals resample shared-table clusters. Feedback changes priorities and stopping jointly, not source quotas.',
       'tab:ablation',['Change','Before/after','W/L',r'$\Delta$ (pp)'],'lrrr',
       [[name,f"{stats[b]['complete']}/{stats[a]['complete']}",f"{lookup[a,b]['wins']}/{lookup[a,b]['losses']}",f"{lookup[a,b]['difference_pp']:+.0f}"] for a,b,name in pairs])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,'ps.fonttype':42})
    fig,ax=plt.subplots(figsize=(6.7,2.65),layout='constrained');x=np.arange(3);width=.19
    series=[('A_equal_prefix','Equal prefix','#999999'),('B_initial_prefix','Initial-LLM prefix','#c3c3c3'),('GME_raw_top30','GME Top-B','#d69142'),('E_ease','EASE replay','#447b9d')]
    for i,(m,label,col) in enumerate(series):
        vals=[budgets[str(b)][m]['complete'] for b in (10,20,30)]
        bars=ax.bar(x+(i-1.5)*width,vals,width,label=label,color=col,edgecolor='white');ax.bar_label(bars,padding=2,fontsize=8)
    ax.set(xticks=x,xticklabels=['10','20','30'],xlabel='Selected-record cap B',ylabel='Complete evidence coverage (%)',ylim=(0,78))
    ax.legend(ncol=2,frameon=False,loc='upper left',fontsize=8);ax.spines[['top','right']].set_visible(False)
    fig.savefig(PAPER/'figures/unified100-budget.pdf');fig.savefig(PAPER/'figures/unified100-budget.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(3.35,2.65),layout='constrained')
    points=[('GME_raw_adaptive_k','Adaptive-k',(5,-9),'#999999'),('GME_raw_top30','GME Top-30',(5,-10),'#d69142'),('D_initial_jump','Initial non-prefix',(4,5),'#888888'),('E_ease','EASE',(-17,8),'#447b9d'),('FiF_final','FiF final',(-41,-16),'#945a8a')]
    for m,label,off,col in points:
        xx=costs[m]['tokens']/100000; yy=stats[m]['complete'];ax.scatter(xx,yy,s=32,color=col,zorder=3);ax.annotate(label,(xx,yy),xytext=off,textcoords='offset points',fontsize=8)
    ax.scatter(ft/100000,66,marker='o',facecolors='none',edgecolors='#945a8a',s=32,zorder=3)
    ax.annotate('FiF observed union',(ft/100000,66),xytext=(-72,8),textcoords='offset points',fontsize=7.4)
    ax.set(xlabel='Controller tokens per question (thousands)',ylabel='Complete evidence coverage (%)',xlim=(-8,150),ylim=(5,78))
    ax.spines[['top','right']].set_visible(False);ax.grid(alpha=.15)
    fig.savefig(PAPER/'figures/unified100-quality-cost.pdf');fig.savefig(PAPER/'figures/unified100-quality-cost.png',dpi=180);plt.close(fig)
    print(json.dumps(dict(quality=stats,budget_replay=budgets),indent=2))

if __name__=='__main__':main()
