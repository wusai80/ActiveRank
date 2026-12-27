"""Offline recovery calibration on cached forecasts, with inherited-prior leakage audit.

Does not reallocate records or call a model. Original quotas remain unchanged.
"""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from inspect_mmqa_library_structure import records, DEV, sha
from mmqa_need_guided import save

SOURCE = ROOT/'outputs/mmqa-text-image-budget-20261117'
OUT = ROOT/'outputs/mmqa-recovery-calibration-v2-20261117'
LIBS = ('text', 'image')
STATES = ('sufficient_now', 'recoverable_within_horizon', 'outside_horizon')
ARMS = ('raw_llm', 'statistical_prior', 'llm_head_prior_tail', 'tail_offset', 'head_and_tail_offsets')
EPS = 1e-6
PENALTY = 1.0


def load(p):
    return json.loads(Path(p).read_text())


def split(p):
    s, recover, outside = p
    # Conditional prediction at an event assigned probability zero is undefined.
    # Use .5 only as an explicitly recorded computational fallback.
    return float(s), float(recover/(recover+outside)) if recover+outside else .5


def combine(s, r):
    return [float(s), float((1-s)*r), float((1-s)*(1-r))]


def offset_fit(p, y):
    if not len(y):
        return 0.0
    z = logit(np.clip(p, EPS, 1-EPS))
    # Fixed slope1 odds calibration, regularized toward no change. No tuning.
    gradient = lambda d: float((expit(z+d)-y).sum() + PENALTY*d)
    return float(brentq(gradient, -100, 100, xtol=1e-12))


def adjusted(p, delta):
    return float(expit(logit(np.clip(p, EPS, 1-EPS))+delta))


def binary_metrics(pred, true):
    p = np.array(pred); y = np.array(true, dtype=int)
    if not len(y):
        return {'n': 0}
    return {'n': len(y), 'positive': int(y.sum()), 'observed_rate': float(y.mean()),
            'mean_forecast': float(p.mean()), 'brier': float(((p-y)**2).mean()),
            'log_loss': float(-(y*np.log(np.clip(p, EPS, 1))+(1-y)*np.log(np.clip(1-p, EPS, 1))).mean()),
            'auc': float(roc_auc_score(y,np.round(p,12))) if len(set(y)) == 2 else None,
            'reliability_fixed_bins': [{'lower': lo, 'upper': hi, 'n': int(mask.sum()),
                'forecast': float(p[mask].mean()) if mask.any() else None,
                'observed': float(y[mask].mean()) if mask.any() else None}
                for lo,hi in zip([0,.25,.5,.75],[.25,.5,.75,1])
                for mask in [(p>=lo)&((p<hi) if hi<1 else (p<=hi))]]}


def three_metrics(pred, true):
    p = np.array(pred); y = np.array(true); yh=p.argmax(axis=1)
    return {'n': len(y), 'brier_sum': float(((p-np.eye(3)[y])**2).sum(axis=1).mean()),
            'log_loss': float(-np.log(np.clip(p[np.arange(len(y)), y], EPS, 1)).mean()),
            'accuracy': float((yh==y).mean()),
            'confusion_true_rows_predicted_columns': [[int(((y==i)&(yh==j)).sum()) for j in range(3)] for i in range(3)]}


def main():
    assert not OUT.exists(), 'Immutable analysis: choose a new output path'
    for name,digest in load(SOURCE/'delivery-manifest.json').items():
        assert sha(SOURCE/name)==digest, name
    save(OUT/'protocol.json', {
        'scope': 'Posthoc exploratory probability diagnosis on all84 cached text/image forecasts; no model calls, no quota changes, no new efficacy claim.',
        'factorization': 's=P(complete by2); r=P(complete by8 | not complete by2); states=[s,(1-s)*r,(1-s)*(1-r)].',
        'inherited_prior_issue': 'Each original fold used priors fitted on other4 folds. A standard new cross-fit over cached outputs would let target labels influence calibration features through those old priors.',
        'leakage_control': 'For each held-out connected document group, fit calibration ONLY on other groups within the SAME original fold. All those LLM prompts used priors excluding this entire fold. No support doc overlaps groups/folds. All target-group labels excluded from fitting.',
        'fit': 'Separate text/image and head/tail intercept-only logistic calibration with fixed slope1; L2 penalty1 on offset. Tail fit uses only calibration rows with true depth>2. Empty training subset returns zero offset. No hyperparameter search.',
        'arms': list(ARMS),
        'numerical_correction': 'Preserve s and r directly instead of recomputing them from products, which creates floating-point pseudo-differences between identical priors. For AUC only, round probability scores to12 decimals to preserve intended ties. Fits/losses/arms unchanged; original run preserved.',
        'previous_numerical_run_manifest_sha256': sha(ROOT/'outputs/mmqa-recovery-calibration-20261117/manifest.json'),
        'primary_diagnosis': 'Conditional tail binary Brier/log-loss/AUC on actual depth>2, by library. Score head sufficiency separately on all84. Report three-state reconstruction separately.',
        'truth_at_inference': 'Each arm predicts s,r for EVERY query without seeing its true insufficiency. Depth>2 filtering is only training-label use and conditional evaluation, never an inference gate.',
        'uncertainty': '5000 shared-document-group bootstrap draws of paired tail Brier differences; fitted predictions held fixed, no refit. Exploratory intervals only.',
        'limits': ['Method chosen after inspecting the original84 outcomes; this is not a fresh confirmatory test.',
                   'Same-fold calibration has small sample sizes; report fit sizes and empty subsets.',
                   'Cached model forecasters have previously seen their own valid out-of-fold statistical prior. This audit explicitly follows that dependency.',
                   'No claim of better LLM quotas: it would need to consume updated probabilities and choose quotas in a later frozen experiment.',
                   'Annotated-support coverage is a proxy; alternative unannotated evidence can be sufficient.',
                   'Highest-probability outside class does not mean recovery probability is zero.'],
        'inputs': {str(p):sha(p) for p in [SOURCE/'delivery-manifest.json',SOURCE/'evaluation/results.json',SOURCE/'statistical-reference-audit.json',DEV,Path(__file__)]}})
    data=load(SOURCE/'evaluation/results.json')
    refs=load(SOURCE/'statistical-reference-audit.json')['priors']
    gold={q['qid']:{s['doc_id'] for s in q['supporting_context']} for q in records(DEV)}
    assert len(data)==84
    fits={}; predictions=[]
    for row in data:
        train=[r for r in data if r['fold']==row['fold'] and r['group']!=row['group']]
        target_group=[r for r in data if r['group']==row['group']]
        target_docs=set().union(*(gold[r['qid']] for r in target_group))
        train_docs=set().union(*(gold[r['qid']] for r in train))
        prior_rows=[r for r in data if r['fold']!=row['fold']]
        assert not target_docs & train_docs
        assert not target_docs & set().union(*(gold[r['qid']] for r in prior_rows))
        for i,lib in enumerate(LIBS):
            key=f"{row['group']}:{lib}"
            if key not in fits:
                head=[(split([r['response']['sources'][lib]['state_probabilities'][s] for s in STATES])[0],r['depths'][i]<=2) for r in train]
                tail=[(split([r['response']['sources'][lib]['state_probabilities'][s] for s in STATES])[1],r['depths'][i]<=8) for r in train if r['depths'][i]>2]
                fits[key]={'group':row['group'],'fold':row['fold'],'library':lib,
                    'calibration_qids':[r['qid'] for r in train], 'prior_training_qids':[r['qid'] for r in prior_rows],
                    'head_n':len(head),'tail_n':len(tail),
                    'head_offset':offset_fit(np.array([p for p,y in head]),np.array([y for p,y in head])),
                    'tail_offset':offset_fit(np.array([p for p,y in tail]),np.array([y for p,y in tail]))}
            fit=fits[key]
            raw=[row['response']['sources'][lib]['state_probabilities'][s] for s in STATES]
            s,r=split(raw)
            prior_depth=np.array(refs[str(row['fold'])][lib])
            prior=[float(prior_depth[:2].sum()),float(prior_depth[2:8].sum()),float(prior_depth[8])]
            ps,pr=split(prior)
            cs,cr=adjusted(s,fit['head_offset']),adjusted(r,fit['tail_offset'])
            arms={'raw_llm':raw,'statistical_prior':prior,'llm_head_prior_tail':combine(s,pr),
                  'tail_offset':combine(s,cr),'head_and_tail_offsets':combine(cs,cr)}
            assert np.allclose(raw,combine(s,r))
            assert all(np.isclose(sum(p),1) and min(p)>=0 for p in arms.values())
            predictions.append({'qid':row['qid'],'group':row['group'],'fold':row['fold'],'library':lib,
                'depth_audit_only':row['depths'][i], 'fit_key':key, 'raw_conditional_undefined':raw[1]+raw[2]==0,
                'states':arms,
                'head':{'raw_llm':s,'statistical_prior':ps,'llm_head_prior_tail':s,'tail_offset':s,'head_and_tail_offsets':cs},
                'tail':{'raw_llm':r,'statistical_prior':pr,'llm_head_prior_tail':pr,'tail_offset':cr,'head_and_tail_offsets':cr}})
    save(OUT/'fits-audit.json',fits)
    save(OUT/'predictions.json',predictions)
    summary={'questions':84,'new_model_calls':0,'original_quotas_unchanged':True,'libraries':{},
        'fit_sizes':{lib:{'head_min':min(v['head_n'] for v in fits.values() if v['library']==lib),
            'head_max':max(v['head_n'] for v in fits.values() if v['library']==lib),
            'tail_min':min(v['tail_n'] for v in fits.values() if v['library']==lib),
            'tail_max':max(v['tail_n'] for v in fits.values() if v['library']==lib),
            'empty_tail_fits':sum(v['tail_n']==0 for v in fits.values() if v['library']==lib)} for lib in LIBS},
        'undefined_raw_conditional_rows':sum(r['raw_conditional_undefined'] for r in predictions)}
    for lib in LIBS:
        rs=[r for r in predictions if r['library']==lib]
        tail=[r for r in rs if r['depth_audit_only']>2]
        summary['libraries'][lib]={a:{'head':binary_metrics([r['head'][a] for r in rs],[r['depth_audit_only']<=2 for r in rs]),
            'conditional_tail':binary_metrics([r['tail'][a] for r in tail],[r['depth_audit_only']<=8 for r in tail]),
            'three_state':three_metrics([r['states'][a] for r in rs],[0 if r['depth_audit_only']<=2 else 1 if r['depth_audit_only']<=8 else 2 for r in rs])} for a in ARMS}
    save(OUT/'summary.json',summary)
    bootstrap={}
    rng=np.random.default_rng(20261117)
    for lib in LIBS:
        rs=[r for r in predictions if r['library']==lib and r['depth_audit_only']>2]
        groups=sorted({r['group'] for r in rs})
        draws=rng.integers(0,len(groups),size=(5000,len(groups)))
        ns=np.array([sum(r['group']==g for r in rs) for g in groups])
        bootstrap[lib]={}
        for arm in ['statistical_prior','tail_offset']:
            sums=np.array([sum((r['tail'][arm]-(r['depth_audit_only']<=8))**2-(r['tail']['raw_llm']-(r['depth_audit_only']<=8))**2 for r in rs if r['group']==g) for g in groups])
            sample=sums[draws].sum(axis=1)/ns[draws].sum(axis=1)
            bootstrap[lib][arm]={'brier_difference_vs_raw_negative_is_better':float(sums.sum()/len(rs)),
                'group_bootstrap_percentile95':np.quantile(sample,[.025,.975]).tolist(),'groups':len(groups)}
    save(OUT/'uncertainty.json',bootstrap)
    save(OUT/'manifest.json',{str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file()})
    print(json.dumps({'complete':True,'output':str(OUT),'fit_sizes':summary['fit_sizes'],'new_calls':0}))


if __name__=='__main__':
    main()
