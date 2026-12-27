#!/usr/bin/env python3
"""Fixed-denominator paired bounds, independent judges and explicit missingness."""
from collections import Counter,defaultdict
from fractions import Fraction as F
from pathlib import Path
import json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.native_context_v12_run import OUT as PHASE1,MODELS,MODES,JUDGES,read,write,sha,lockcheck
from scripts.native_context_v12_revision_prepare import DEST as PREP
from scripts.native_context_v12_stage2 import OUT
ORDINARY=['bm25','rank','semantic','layout']


def interval(terms,values):
    """Cancel shared unknown outcomes BEFORE applying unit-interval bounds."""
    coeff=defaultdict(F)
    for key,weight in terms:coeff[key]+=F(weight)
    low=F(0);high=F(0);unknown=[]
    for key,w in coeff.items():
        if not w:continue
        value=values.get(key)
        if value is None:
            low+=min(F(0),w);high+=max(F(0),w);unknown.append(key)
        else:low+=w*value;high+=w*value
    return {'lower':float(low),'upper':float(high),'point':float(low) if low==high else None,
            'unknown_outcome_count_after_cancellation':len(unknown)}


def aggregate(groups,values):
    n=len(groups);terms=[(k,w/F(n)) for g in groups for k,w in g]
    complete=[sum(w*values[k] for k,w in g) for g in groups if all(values.get(k) is not None for k,w in g)]
    return dict(interval(terms,values),planned_pairs=n,fully_graded_pairs=len(complete),
                complete_pair_mean=float(sum(complete)/len(complete)) if complete else None)


def resolve(mapping,cid,target,mode,method):
    row=mapping.get((cid,target,mode))
    if method=='self':method='selector_'+target
    if method=='external':method='selector_'+('B' if target=='A' else 'A')
    if row:
        if method=='blank':return row['blank_control']
        if method=='full':return row['full_pool_reference']
        if method in row['method_to_branch']:return row['method_to_branch'][method]
    return ':'.join(['missing',cid,target,mode,method])


def contrasts(mapping,cases,mode,left,right):
    return [[(resolve(mapping,c,t,mode,left),F(1)),(resolve(mapping,c,t,mode,right),F(-1))] for c in cases for t in MODELS]


def summarize(mapping,cases,values):
    result={'self_vs_external':{},'self_vs_baselines':{},'absolute_values':{}}
    for mode in MODES:
        groups=contrasts(mapping,cases,mode,'self','external')
        result['self_vs_external'][mode]=aggregate(groups,values)
        result['self_vs_external'][mode]['by_target']={t:aggregate(groups[i::2],values) for i,t in enumerate(MODELS)}
        result['self_vs_baselines'][mode]={m:aggregate(contrasts(mapping,cases,mode,'self',m),values) for m in ORDINARY+['blank','full']}
        result['absolute_values'][mode]={m:aggregate([[(resolve(mapping,c,t,mode,m),F(1))] for c in cases for t in MODELS],values) for m in ['self','external']+ORDINARY+['blank','full']}
    raw=contrasts(mapping,cases,'pixels','self','external');ocr=contrasts(mapping,cases,'ocr','self','external')
    result['native_increment_self_match']=aggregate([a+[(k,-w) for k,w in b] for a,b in zip(raw,ocr)],values)
    return result


def main():
    lockcheck(OUT/'grade-lock.json')
    assert read(OUT/'execution-audit.json')['passed']
    rubric=read(PHASE1/'rubric.json');primary=rubric['primary_case_ids'];all_cases=[c['case_id'] for c in rubric['cases']]
    mapping={(r['case_id'],r['target'],r['mode']):r for r in read(PREP/'method-map.json') if r['status']=='prepared'}
    packets=read(OUT/'grading-preparation/packets.json');private=read(OUT/'grading-preparation/private-map.json')
    grades=read(OUT/'grades.json');judge_results={};profiles={};case_rows=[]
    for judge in JUDGES:
        q={};errors={};profiles[judge]={};status={}
        for cid in all_cases:
            r=grades['grade-'+cid+'-'+judge]
            if r['status']!='ok':status[cid]='grading_failed';continue
            v=r['value'];status[cid]=v['reference_status']
            for g in v['grades']:
                name=private[cid+':'+g['answer_id']]
                if v['reference_status']=='scorable' and g['credits']:
                    q[name]=sum(F(str(x)) for x in g['credits'].values())/len(g['credits'])
                    errors[name]=F(bool(g['extra_material_errors']))
                else:q[name]=None;errors[name]=None
                profiles[judge][name]={'credits':g['credits'],'extra_error':bool(g['extra_material_errors']),'reference_status':v['reference_status']}
        primary_q=summarize(mapping,primary,q);primary_e=summarize(mapping,primary,errors)
        judge_results[judge]={'primary_quality':primary_q,'primary_extra_error_rate':primary_e,
                             'all24_quality_bounds':summarize(mapping,all_cases,q),
                             'reference_status_by_case':status,'primary_case_count':len(primary),'fixed_target_pairs':2*len(primary),
                             'full24_case_count':len(all_cases),'claim_scope':'exposed development cases, one revision per set, requested model aliases'}
        for cid in all_cases:
            row={'judge':judge,'case_id':cid,'primary':cid in primary,'reference_status':status[cid],'modes':{}}
            for mode in MODES:
                row['modes'][mode]={'self_match_quality':aggregate(contrasts(mapping,[cid],mode,'self','external'),q),
                     'self_match_extra_error':aggregate(contrasts(mapping,[cid],mode,'self','external'),errors),
                     'by_target':{t:{m:{'branch':resolve(mapping,cid,t,mode,m),
                         'Q':None if q.get(resolve(mapping,cid,t,mode,m)) is None else float(q[resolve(mapping,cid,t,mode,m)]),
                         'extra_error':None if errors.get(resolve(mapping,cid,t,mode,m)) is None else int(errors[resolve(mapping,cid,t,mode,m)])}
                         for m in ['self','external']+ORDINARY+['blank','full']} for t in MODELS}}
            case_rows.append(row)
    paired=sorted(set(profiles['J1'])&set(profiles['J2']))
    disagreement=[n for n in paired if profiles['J1'][n]!=profiles['J2'][n]]
    result={'judges':judge_results,'agreement':{'paired_answers':len(paired),'identical_profiles':len(paired)-len(disagreement),
             'different_profiles':len(disagreement),'different_answer_names':disagreement,
             'reference_status_disagreements':[c for c in all_cases if judge_results['J1']['reference_status_by_case'][c]!=judge_results['J2']['reference_status_by_case'][c]]},
             'case_results':case_rows,'definitions':{'Q':'mean frozen required-unit credits','extra_error':'binary presence of independent extra material errors',
             'bounds':'fixed denominator, unknown scores in [0,1], shared-branch coefficients cancel first',
             'complete_pair_mean':'descriptive only, not replacement for fixed-denominator bounds','sampling_uncertainty_included':False}}
    write(OUT/'analysis.json',result)
    brief={j:{'Q_self_minus_external':judge_results[j]['primary_quality']['self_vs_external'],
              'native_increment':judge_results[j]['primary_quality']['native_increment_self_match'],
              'self_minus_bm25':{m:judge_results[j]['primary_quality']['self_vs_baselines'][m]['bm25'] for m in MODES}}
           for j in JUDGES}
    print(json.dumps(brief,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
