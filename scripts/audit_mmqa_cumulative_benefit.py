"""Replay depth-completion curves; no new LLM calls or quota changes.

The LLM supplied only probabilities at depth2 and depth8. Intermediate depths
are an explicit statistical interpolation, not additional LLM observations.
"""
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from inspect_mmqa_library_structure import sha
from mmqa_need_guided import save

SOURCE=ROOT/'outputs/mmqa-text-image-budget-20261117'
CAL=ROOT/'outputs/mmqa-recovery-calibration-v2-20261117'
OUT=ROOT/'outputs/mmqa-cumulative-benefit-20261117'
ARMS=('statistical_prior','raw_llm_endpoints','calibrated_head','calibrated_head_and_tail')


def load(p):return json.loads(Path(p).read_text())


def compose(s,r,prior):
    prior=np.array(prior,dtype=float)
    head=prior[:2]/prior[:2].sum()
    tail=prior[2:8]/prior[2:8].sum()
    p=np.concatenate([s*head,(1-s)*r*tail,[(1-s)*(1-r)]])
    f=np.concatenate([[0.],np.cumsum(p[:8])])
    t=np.concatenate([[0.,0.,0.],r*np.cumsum(tail)])
    assert len(p)==9 and len(f)==len(t)==9
    assert min(p)>=0 and np.isclose(p.sum(),1)
    assert np.all(np.diff(f)>=-1e-12) and np.all(np.diff(t)>=-1e-12)
    assert np.isclose(f[2],s) and np.isclose(f[8],s+(1-s)*r) and np.isclose(t[8],r)
    return {'depth_distribution':p.tolist(),'completion_cdf_0_to_8':f.tolist(),
            'conditional_recovery_cdf_0_to_8':t.tolist()}


def main():
    assert not OUT.exists()
    for root in [SOURCE,CAL]:
        for name,digest in load(root/'delivery-manifest.json').items():assert sha(root/name)==digest,name
    save(OUT/'protocol.json',{
        'scope':'Exploratory cumulative evidence-completion forecast audit on the existing84 exposed dev queries. No new inference, quota algorithm, reader calls, or information-theoretic success claim.',
        'endpoints':'s=P(all source support by2); r=P(all source support by8 | not by2). The original LLM forecast supplies only these endpoints, not the exact useful document rank.',
        'interpolation':'Conditional depth shapes within1..2 and3..8 are the original smoothed empirical depth prior fitted on other4 document-group folds. Replace only head/tail masses with LLM or previously calibrated endpoint probabilities. This is an assumption of shared conditional shape, not a query-specific depth forecast.',
        'formula':'F(k)=s*H(k) for k<=2; F(k)=s+(1-s)*r*T(k) for2<k<=8. H and T are historical conditional CDFs. Given true head insufficiency, recovery CDF is r*T(k).',
        'arms':list(ARMS),
        'calibration':'Reuse previous fixed-penalty offsets: fit on other document groups within the SAME original fold. Parent priors exclude that entire fold. No fitting or hyperparameter selection here.',
        'primary':'Conditional recovery integrated Brier over depths3..8, scored only where true source depth>2; separate text31 and image51 cohorts. Each query contributes one mean loss, not six independent observations.',
        'secondary':['All84 source-completion integrated Brier at depths1..8','Anchor forecasts at2,4,6,8 and conditional4,6,8','Conditional block completion masses3..4,5..6,7..8'],
        'uncertainty':'5000 connected-document-group bootstrap paired mean-loss differences vs statistical prior; fixed predictions, no fitting within bootstrap. Exploratory only.',
        'identifiability':'Endpoints alone only constrain F(k) between F(2) and F(8) for2<k<8. Linear, front-loaded and back-loaded shapes can share the same endpoints. Monotonicity bounds are NOT confidence intervals.',
        'joint_decision':'Do not multiply independent source curves or replace the LLM final quota choice. Separate curves cannot by themselves establish cross-source synergy or answer utility.',
        'limits':['All-support annotation is a proxy, not minimal semantic sufficiency or answer accuracy.',
                  'Population-average calibration does not show which individual question benefits.',
                  'This cohort has already influenced method design; no confirmatory generalization claim.',
                  'Current gains/costs are record-depth proxies, not tokens, money, entropy bits or actual reader loss.'],
        'inputs':{str(p):sha(p) for p in [SOURCE/'delivery-manifest.json',CAL/'delivery-manifest.json',CAL/'predictions.json',CAL/'fits-audit.json',SOURCE/'statistical-reference-audit.json',Path(__file__)]}})
    endpoints=load(CAL/'predictions.json');priors=load(SOURCE/'statistical-reference-audit.json')['priors']
    rows=[]
    for r in endpoints:
        prior=priors[str(r['fold'])][r['library']]
        sp=r['head']['statistical_prior'];rp=r['tail']['statistical_prior']
        sl=r['head']['raw_llm'];rl=r['tail']['raw_llm']
        sc=r['head']['head_and_tail_offsets'];rc=r['tail']['head_and_tail_offsets']
        states={'statistical_prior':(sp,rp),'raw_llm_endpoints':(sl,rl),
                'calibrated_head':(sc,rl),'calibrated_head_and_tail':(sc,rc)}
        curves={a:compose(s,t,prior) for a,(s,t) in states.items()}
        assert np.allclose(curves['statistical_prior']['depth_distribution'],prior,atol=1e-12)
        rows.append({'qid':r['qid'],'group':r['group'],'fold':r['fold'],'library':r['library'],
                     'depth_audit_only':r['depth_audit_only'],'curves':curves,
                     'endpoint_only_monotonicity_bounds_for_depths3_to7':{a:[c['completion_cdf_0_to_8'][2],c['completion_cdf_0_to_8'][8]] for a,c in curves.items()}})
    save(OUT/'curves-audit.json',rows)
    losses=[];summary={'questions':84,'new_llm_calls':0,'quotas_changed':False,'libraries':{}}
    for lib in ['text','image']:
        rs=[r for r in rows if r['library']==lib];tail=[r for r in rs if r['depth_audit_only']>2]
        summary['libraries'][lib]={}
        for arm in ARMS:
            full_losses=[];tail_losses=[]
            for r in rs:
                depth=r['depth_audit_only'];f=r['curves'][arm]['completion_cdf_0_to_8']
                loss=float(np.mean([(f[k]-int(depth<=k))**2 for k in range(1,9)]));full_losses.append(loss)
                item={'qid':r['qid'],'group':r['group'],'library':lib,'arm':arm,'full_curve_loss':loss,'conditional_tail_loss':None}
                if depth>2:
                    t=r['curves'][arm]['conditional_recovery_cdf_0_to_8']
                    tl=float(np.mean([(t[k]-int(depth<=k))**2 for k in range(3,9)]))
                    tail_losses.append(tl);item['conditional_tail_loss']=tl
                losses.append(item)
            def anchors(rr,key,ks):
                return {str(k):{'mean_predicted':float(np.mean([r['curves'][arm][key][k] for r in rr])),
                               'actual_complete':sum(r['depth_audit_only']<=k for r in rr),
                               'n':len(rr),'brier':float(np.mean([(r['curves'][arm][key][k]-int(r['depth_audit_only']<=k))**2 for r in rr]))} for k in ks}
            summary['libraries'][lib][arm]={'full_integrated_brier':float(np.mean(full_losses)),
                'conditional_tail_integrated_brier':float(np.mean(tail_losses)),
                'full_anchors':anchors(rs,'completion_cdf_0_to_8',[2,4,6,8]),
                'conditional_tail_anchors':anchors(tail,'conditional_recovery_cdf_0_to_8',[4,6,8]),
                'conditional_block_gains':[{'ranks':[lo+1,hi],
                    'mean_predicted':float(np.mean([r['curves'][arm]['conditional_recovery_cdf_0_to_8'][hi]-r['curves'][arm]['conditional_recovery_cdf_0_to_8'][lo] for r in tail])),
                    'actual_newly_complete':sum(lo<r['depth_audit_only']<=hi for r in tail),'n':len(tail)} for lo,hi in [(2,4),(4,6),(6,8)]]}
    save(OUT/'losses.json',losses);save(OUT/'summary.json',summary)
    rng=np.random.default_rng(20261117);uncertainty={}
    for lib in ['text','image']:
        uncertainty[lib]={}
        for scope in ['full_curve_loss','conditional_tail_loss']:
            eligible=[r for r in losses if r['library']==lib and r['arm']=='statistical_prior' and r[scope] is not None]
            groups=sorted({r['group'] for r in eligible});counts=np.array([sum(r['group']==g for r in eligible) for g in groups])
            draws=rng.integers(0,len(groups),size=(5000,len(groups)))
            base={r['qid']:r[scope] for r in eligible}
            uncertainty[lib][scope]={}
            for arm in ARMS[1:]:
                rr=[r for r in losses if r['library']==lib and r['arm']==arm and r[scope] is not None]
                sums=np.array([sum(r[scope]-base[r['qid']] for r in rr if r['group']==g) for g in groups])
                samples=sums[draws].sum(axis=1)/counts[draws].sum(axis=1)
                uncertainty[lib][scope][arm]={'loss_difference_vs_prior_negative_is_better':float(sums.sum()/len(rr)),
                    'group_bootstrap_percentile95':np.quantile(samples,[.025,.975]).tolist()}
    save(OUT/'uncertainty.json',uncertainty)
    save(OUT/'manifest.json',{str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file()})
    print(json.dumps({'complete':True,'output':str(OUT),'scores':{lib:{a:{k:v for k,v in x.items() if k.endswith('brier')} for a,x in arms.items()} for lib,arms in summary['libraries'].items()}}))


if __name__=='__main__':main()
