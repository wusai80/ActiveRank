"""Test query-score gaps and image-image similarity as tail recovery signals.

All feature extraction is label-free, using frozen ordinary CLIP assets. No LLM
calls, threshold tuning, or changes to original budget decisions.
"""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

sys.path.insert(0, '/private/tmp/activerank-mmqa-v16-deps')
from audit_mmqa_allocation_suitability import module, CLIP, WEIGHTS, VIS
from inspect_mmqa_library_structure import sha, records, DEV
from mmqa_need_guided import save

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'outputs/mmqa-text-image-budget-20261117'
RANKS=ROOT/'outputs/mmqa-allocation-suitability-20261117/rankings.json'
OUT=ROOT/'outputs/mmqa-image-score-gaps-20261117'
FEATURES=['score1','gap12','gap28','head_image_similarity','tail_novelty_mean']
ARMS={'score_shape':FEATURES[:3], 'score_and_diversity':FEATURES}


def load(p):
    return json.loads(Path(p).read_text())


def auc(y,p):
    return float(roc_auc_score(y,np.round(p,12)))


def extract(questions):
    import torch
    torch.set_num_threads(2)
    cached=load(VIS/'image-embeddings.json')
    assert cached['checkpoint_sha256']==sha(WEIGHTS)
    ids=cached['image_ids'];matrix=np.array(cached['image_embeddings'],dtype=np.float32)
    assert np.allclose(np.linalg.norm(matrix,axis=1),1,atol=1e-5)
    index={d:i for i,d in enumerate(ids)}
    build=module('official_clip_model',CLIP/'model.py').build_model
    tokenizer=module('official_clip_tokenizer',CLIP/'simple_tokenizer.py').SimpleTokenizer()
    checkpoint=torch.jit.load(str(WEIGHTS),map_location='cpu').eval()
    model=build(checkpoint.state_dict()).float().eval();del checkpoint
    original=load(RANKS);features=[];pairs=[];truncated=[]
    with torch.no_grad():
        for start in range(0,len(questions),32):
            batch=questions[start:start+32];tokens=torch.zeros(len(batch),77,dtype=torch.int)
            for i,q in enumerate(batch):
                t=[tokenizer.encoder['<|startoftext|>']]+tokenizer.encode(q['question'])+[tokenizer.encoder['<|endoftext|>']]
                if len(t)>77:
                    truncated.append(q['qid']);t=t[:77];t[-1]=tokenizer.encoder['<|endoftext|>']
                tokens[i,:len(t)]=torch.tensor(t)
            vectors=model.encode_text(tokens).float();vectors=vectors/vectors.norm(dim=-1,keepdim=True)
            scores=vectors.cpu().numpy()@matrix.T
            for q,ss in zip(batch,scores):
                score=dict(zip(ids,ss.tolist()));order=sorted(ids,key=lambda d:(-score[d],d))
                assert order==original[q['qid']]['image_clip'],q['qid']
                ds=order[:8];s=np.array([score[d] for d in ds]);v=matrix[[index[d] for d in ds]].astype(float)
                v/=np.linalg.norm(v,axis=1,keepdims=True);similarity=v@v.T
                novelty=1-similarity[2:,:2].max(axis=1)
                f={'score1':float(s[0]),'gap12':float(s[0]-s[1]),'gap23':float(s[1]-s[2]),
                   'gap28':float(s[1]-s[7]),'gap18':float(s[0]-s[7]),
                   'head_image_similarity':float(similarity[0,1]),'tail_novelty_mean':float(novelty.mean()),
                   'tail_novelty_max':float(novelty.max())}
                features.append({'qid':q['qid'],'question':q['question'],'features':f,
                                 'top8':[{'doc_id':d,'query_score':score[d]} for d in ds],
                                 'adjacent_score_gaps':(s[:-1]-s[1:]).tolist(),
                                 'pairwise_image_cosines':similarity.tolist()})
                for a in range(8):
                    for b in range(a+1,8):
                        pairs.append({'qid':q['qid'],'ranks':[a+1,b+1],'doc_ids':[ds[a],ds[b]],
                                      'query_score_gap':float(s[a]-s[b]),'image_similarity':float(similarity[a,b])})
            print(json.dumps({'queries_scored':min(start+32,len(questions))}),flush=True)
    return features,pairs,truncated


def metrics(y,p):
    y=np.array(y);p=np.array(p)
    return {'n':len(y),'positive':int(y.sum()),'auc':auc(y,p),'brier':float(((p-y)**2).mean()),
            'mean_probability':float(p.mean()),'observed_rate':float(y.mean()),
            'log_loss':float(-(y*np.log(np.clip(p,1e-6,1))+(1-y)*np.log(np.clip(1-p,1e-6,1))).mean())}


def main():
    assert not OUT.exists()
    for name,digest in load(SOURCE/'delivery-manifest.json').items():
        assert sha(SOURCE/name)==digest,name
    save(OUT/'protocol.json',{
        'population':'All84 existing native text+image dev queries. Primary tail analysis conditional on annotated image depth>2:51 queries,18 recoverable by8 and33 outside8.',
        'hypotheses':['Larger query-score gaps predict recovery; report signed AUC, never flip direction after inspection.',
                      'Small query-score gaps mean image-image similarity; test separately with frozen image-vector cosine, a proxy not human semantic identity.'],
        'features':FEATURES,'univariate_diagnostics':['gap12','gap23','gap28','gap18','head_image_similarity','tail_novelty_mean'],
        'information_boundary':'Original query and scores/vectors of top8 available from the ordinary index, no LLM inspection of unseen images. This uses more numerical index information than a first2-only visual preview.',
        'models':ARMS,'fit':'StandardScaler plus existing sklearn L2 logistic regression C1, unweighted, no hyperparameter/feature search. Original5 connected-support-document folds; fit only other-fold examples with true image depth>2; predict for ALL held-out queries without an insufficiency label.',
        'leakage':'No LLM output or prior probability is a model feature. Unlike calibrating cached LLM outputs, ordinary feature fitting can use other folds without inheriting prior-label leakage.',
        'diagnostics':'Quartile boundaries on all84 unlabeled feature values, recovery rates evaluated on51; illustrative pair examples are posthoc illustrations only.',
        'limits':['Exploratory already-audited dev population, not a fresh confirmatory test.',
                  'Cosine scores are not probabilities; score proximity does not mathematically imply vector proximity.',
                  'Image-vector diversity is not task-specific information gain.',
                  'Conditional recovery requires all annotated supports by8, not just any potentially useful image.',
                  'No quotas changed or new LLM inference; prediction improvement alone would not prove better fusion.'],
        'inputs':{str(p):sha(p) for p in [SOURCE/'delivery-manifest.json',SOURCE/'evaluation/results.json',RANKS,VIS/'image-embeddings.json',WEIGHTS,CLIP/'model.py',CLIP/'simple_tokenizer.py',Path(__file__)]}})
    data=load(SOURCE/'evaluation/results.json')
    questions=[{'qid':r['qid'],'question':r['question']} for r in data]
    features,pair_rows,truncated=extract(questions)
    save(OUT/'features-label-free.json',features);save(OUT/'image-pairs-label-free.json',pair_rows)
    save(OUT/'feature-lock.json',{'features_sha256':sha(OUT/'features-label-free.json'),'pair_sha256':sha(OUT/'image-pairs-label-free.json'),
                                  'all84_full_rankings_replayed_exactly':True,'query_truncations':truncated})
    byid={r['qid']:r for r in features};gold={q['qid']:{s['doc_id'] for s in q['supporting_context']} for q in records(DEV)}
    results=[{'qid':r['qid'],'fold':r['fold'],'group':r['group'],'image_depth':r['depths'][1],
              'features':byid[r['qid']]['features'],'predictions':{}} for r in data]
    fits=[]
    for fold in range(5):
        train=[r for r in results if r['fold']!=fold and r['image_depth']>2]
        test=[r for r in results if r['fold']==fold]
        assert not set().union(*(gold[r['qid']] for r in train)) & set().union(*(gold[r['qid']] for r in test))
        y=[int(r['image_depth']<=8) for r in train]
        prior=(sum(y)+.5)/(len(y)+1)
        for r in test:r['predictions']['training_prevalence']=prior
        for arm,names in ARMS.items():
            model=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=2000,random_state=0))
            model.fit([[r['features'][n] for n in names] for r in train],y)
            pred=model.predict_proba([[r['features'][n] for n in names] for r in test])[:,1]
            for r,p in zip(test,pred):r['predictions'][arm]=float(p)
            fits.append({'fold':fold,'arm':arm,'features':names,'training_qids':[r['qid'] for r in train],
                         'coef':model[-1].coef_.tolist(),'intercept':model[-1].intercept_.tolist(),
                         'mean':model[0].mean_.tolist(),'scale':model[0].scale_.tolist()})
    tail=[r for r in results if r['image_depth']>2];y=[int(r['image_depth']<=8) for r in tail]
    summary={'questions':84,'tail_questions':len(tail),'recoverable':sum(y),'new_llm_calls':0,'quotas_unchanged':True,
             'univariate':{},'out_of_fold_models':{arm:metrics(y,[r['predictions'][arm] for r in tail]) for arm in ['training_prevalence',*ARMS]}}
    for name in ['gap12','gap23','gap28','gap18','head_image_similarity','tail_novelty_mean']:
        all_values=np.array([r['features'][name] for r in results]);edges=np.quantile(all_values,[.25,.5,.75])
        bins=[]
        for i in range(4):
            rr=[r for r in tail if np.searchsorted(edges,r['features'][name],side='right')==i]
            bins.append({'quartile':i+1,'n':len(rr),'recovered':sum(r['image_depth']<=8 for r in rr),
                         'recovery_rate':sum(r['image_depth']<=8 for r in rr)/len(rr) if rr else None})
        summary['univariate'][name]={'auc_larger_predicts_tail_recovery':auc(y,[r['features'][name] for r in tail]),
            'auc_larger_predicts_head_sufficiency_all84':auc([r['image_depth']<=2 for r in results],all_values),
            'median_recoverable':float(np.median([r['features'][name] for r in tail if r['image_depth']<=8])),
            'median_outside8':float(np.median([r['features'][name] for r in tail if r['image_depth']>8])),
            'quartile_boundaries_unlabeled_all84':edges.tolist(),'tail_quartile_rates':bins}
    within=[]
    for r in results:
        ps=[p for p in pair_rows if p['qid']==r['qid']]
        within.append(float(spearmanr([p['query_score_gap'] for p in ps],[p['image_similarity'] for p in ps]).statistic))
    close=[p for p in pair_rows if p['query_score_gap']<=.001]
    summary['score_gap_vs_image_similarity']={'pairs':len(pair_rows),'within_query_spearman_median':float(np.median(within)),
        'note':'Pairs share queries/images, so no IID pairwise significance test.',
        'gap_at_most_0_001_pairs':len(close),'similarity_quantiles_for_close_scores':np.quantile([p['image_similarity'] for p in close],[0,.25,.5,.75,1]).tolist(),
        'close_score_low_similarity_examples':sorted(close,key=lambda p:p['image_similarity'])[:3],
        'close_score_high_similarity_examples':sorted(close,key=lambda p:-p['image_similarity'])[:3]}
    save(OUT/'fits.json',fits);save(OUT/'predictions-audit.json',results);save(OUT/'summary.json',summary)
    groups=sorted({r['group'] for r in tail});gi=np.array([groups.index(r['group']) for r in tail]);yy=np.array(y,dtype=bool)
    rng=np.random.default_rng(20261117);draws=rng.integers(0,len(groups),size=(5000,len(groups)))
    uncertainty={}
    for arm in ['gap12','gap28',*ARMS]:
        pp=np.round([r['features'][arm] if arm in FEATURES else r['predictions'][arm] for r in tail],12)
        pair=(pp[yy,None]>pp[~yy]).astype(float)+.5*(pp[yy,None]==pp[~yy]);values=[]
        for draw in draws:
            weight=np.bincount(draw,minlength=len(groups))[gi];a,b=weight[yy],weight[~yy];den=a.sum()*b.sum()
            if den:values.append(float(a@pair@b/den))
        uncertainty[arm]={'auc_group_bootstrap_percentile95':np.quantile(values,[.025,.975]).tolist(),'valid_draws':len(values)}
    save(OUT/'uncertainty.json',{'method':'5000 connected-document-group draws; fixed out-of-fold scores, no refitting; exploratory only.','results':uncertainty})
    save(OUT/'manifest.json',{str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file()})
    print(json.dumps({'complete':True,'output':str(OUT),'models':summary['out_of_fold_models']}),flush=True)


if __name__=='__main__':main()
