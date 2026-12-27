#!/usr/bin/env python3
"""Release masked real answers after reference locks, then compare two judges."""
from collections import defaultdict
from copy import deepcopy
import argparse
import json
from pathlib import Path
import random
import shutil
import statistics
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from activeprobe.utility_atomic_review import validate
from activeprobe.utility_measurement import write_new,digest
from activeprobe.data import sha256
from scripts.utility_p0_run_readouts import verify_lock
from scripts.utility_p0_real_calibration import OUT,revision_payload


def read(p):return json.loads(p.read_text())
def lines(p):return [json.loads(s) for s in p.read_text().splitlines()]


def packet():
    verify_lock(OUT,'preparation-lock.json');run=OUT/'run';verify_lock(run,'run-lock.json')
    summary=read(run/'summary.json')
    if summary['status']!='complete' or summary['valid_answers']!=57:raise ValueError('only complete frozen run can release this packet')
    states={s['q_id']:s for s in read(OUT/'states.json')}
    references=read(OUT/'references.json');refmap={r['q_id']:r['reference_id'] for r in references}
    rows=[]
    for q,s in states.items():
        rows.append(({'reference_id':refmap[q],'question':s['question'],'available_observations':s['observations'],'answer':s['initial_answer']},{'q_id':q,'kind':'initial','job_id':None,'added_ids':[],'repeat':None}))
    for r in lines(run/'responses.jsonl'):
        s=states[r['q_id']];p=revision_payload(s,r['added_ids'])
        rows.append(({'reference_id':refmap[r['q_id']],'question':s['question'],'available_observations':p['observations']+p['additional_evidence'],'answer':r['answer']},{k:r[k] for k in ['q_id','job_id','added_ids','repeat']}|{'kind':'control' if not r['added_ids'] else 'pair' if len(r['added_ids'])>1 else 'singleton'}))
    random.Random(2026111105).shuffle(rows)
    public=[];assignments=[]
    for i,(a,b) in enumerate(rows,1):
        iid=f'trial_{i:03d}';public.append({'item_id':iid,**a});assignments.append({'item_id':iid,**b})
    dest=OUT/'judging';dest.mkdir()
    write_new(dest/'answers.json',public);write_new(dest/'private-assignments.json',assignments)
    write_new(dest/'packet-lock.json',{p.name:sha256(p) for p in dest.iterdir() if p.is_file()})
    print('Masked packet prepared:',len(public),'items; predictions and branch labels withheld')


def release(tag):
    verify_lock(OUT/'judging','packet-lock.json')
    p=ROOT/f'outputs/utility-p0-cursor-review-{tag}-v1/real-v4'
    verify_lock(p,'reference-input-lock.json')
    checked=read(p/'reference-check.json');refs=read(p/'references.json')
    if checked.get('completed') is not True:raise ValueError('reference review pending')
    byref={r['reference_id']:r for r in refs};rows=checked['references']
    if len(rows)!=len(byref) or {r['reference_id'] for r in rows}!=set(byref):raise ValueError('missing references')
    for r in rows:
        if r['status'] not in ['scorable','reference_uncertain']:raise ValueError('wrong status enum')
        if r['status']=='scorable' and r['units_acceptable'] is not True:raise ValueError('unaccepted scoring units')
    write_new(p/'reference-before-answers-lock.json',{'reference-check.json':sha256(p/'reference-check.json')})
    shutil.copyfile(OUT/'judging/answers.json',p/'answers.json')
    write_new(p/'answer-release-lock.json',{n:sha256(p/n) for n in ['answers.json','references.json','RUBRIC.md','reference-check.json','reference-before-answers-lock.json']})
    answers=read(p/'answers.json')
    template={'schema':'atomic-v4-real-calibration','reviewer_identity':{'kind':'model','id':f'cursor-real-{tag}-v4','service':'Cursor desktop','model':'grok-4.7' if tag=='a' else 'claude-opus-5.5'},'completed':False,'reference_first_attested':False,'source_packet_sha256':sha256(p/'answer-release-lock.json'),'items':[{'item_id':a['item_id'],'reference_status':'pending','units':[{'unit_id':u['unit_id'],'credit':None,'error_tags':[],'reason':None} for u in byref[a['reference_id']]['required_units']],'extraneous_material_error':None,'reason':None} for a in answers],'rubric_issues':[]}
    write_new(p/'grade-template.json',template)
    write_new(p/'grading-input-lock.json',{n:sha256(p/n) for n in ['answer-release-lock.json','grade-template.json']})
    print(tag,'reference locked before releasing',len(answers),'real answers')


def validate_v4(review,answers,refs,hash_value):
    if review.get('schema')!='atomic-v4-real-calibration':raise ValueError('incorrect real-answer rubric version')
    # Only the version tag is adapted for the unchanged, sealed v3 arithmetic validator.
    adapted=deepcopy(review);adapted['schema']='atomic-v3-candidate'
    return validate(adapted,answers,refs,hash_value)


def complete_stats(values):
    if any(v is None for v in values) or not values:return {'mean':None,'sample_variance':None,'values':values}
    return {'mean':statistics.mean(values),'sample_variance':statistics.variance(values) if len(values)>1 else None,'values':values}


def analyze(dest):
    for name,h in read(OUT/'analysis-code-lock.json').items():
        if sha256(ROOT/name)!=h:raise ValueError('analysis source changed')
    verify_lock(OUT,'preparation-lock.json');verify_lock(OUT/'judging','packet-lock.json');verify_lock(OUT/'run','run-lock.json')
    answers=read(OUT/'judging/answers.json');refs=read(OUT/'references.json');assign=read(OUT/'judging/private-assignments.json')
    scores=[];profiles=[];keys=[];filehash={}
    for tag in 'ab':
        p=ROOT/f'outputs/utility-p0-cursor-review-{tag}-v1/real-v4'
        for name in ['reference-input-lock.json','reference-before-answers-lock.json','answer-release-lock.json','grading-input-lock.json']:verify_lock(p,name)
        if (p/'answers.json').read_bytes()!=(OUT/'judging/answers.json').read_bytes():raise ValueError('answer packets differ')
        k,q,profile=validate_v4(read(p/'grades.json'),answers,refs,sha256(p/'answer-release-lock.json'))
        keys.append(k);scores.append(q);profiles.append(profile);filehash[tag]=sha256(p/'grades.json')
    if keys[0]==keys[1]:raise ValueError('duplicate reviewer')
    rows=[];differences=[];status_agree=True
    for a in answers:
        i=a['item_id'];qa,qb=scores[0][i],scores[1][i]
        same_status=profiles[0][i][0]==profiles[1][i][0];status_agree &= same_status
        if qa is not None and qb is not None:differences.append(abs(qa-qb))
        rows.append({'item_id':i,'reference_id':a['reference_id'],'q_a':qa,'q_b':qb,'same_reference_status':same_status,'same_scoring_profile':profiles[0][i]==profiles[1][i],'final_quality':None})
    exact=sum(r['same_scoring_profile'] for r in rows)/len(rows);mae=statistics.mean(differences) if differences else None;coverage=len(differences)/len(rows)
    gate=read(OUT/'design.json')['gate']
    passed=status_agree and exact>=gate['exact_scoring_profile_agreement_at_least'] and mae is not None and mae<=gate['MAE_on_mutually_scorable_at_most'] and coverage>=gate['scorable_coverage_at_least']
    grouped=defaultdict(list)
    for a in assign:grouped[(a['q_id'],a['kind'],tuple(a['added_ids']))].append(a)
    utilities=[]
    for (qid,kind,ids),items in sorted(grouped.items()):
        if kind not in ('singleton','pair'):continue
        row={'q_id':qid,'kind':kind,'added_ids':list(ids),'reviewers':{}}
        for tag,score in zip('ab',scores):
            control=complete_stats([score[r['item_id']] for r in grouped[(qid,'control',())]])
            branch=complete_stats([score[r['item_id']] for r in items])
            initial=score[grouped[(qid,'initial',())][0]['item_id']]
            b,c=branch['mean'],control['mean']
            row['reviewers'][tag]={'initial_Q':initial,'control':control,'branch':branch,'increment_over_control':None if b is None or c is None else b-c,'control_change_from_A0':None if c is None or initial is None else c-initial}
        av,bv=row['reviewers']['a'],row['reviewers']['b']
        means=[av['branch']['mean'],bv['branch']['mean'],av['control']['mean'],bv['control']['mean']]
        row['reviewer_envelope_not_confidence_interval']=None if any(x is None for x in means) else [min(means[:2])-max(means[2:]),max(means[:2])-min(means[2:])]
        utilities.append(row)
    duplicates=defaultdict(list)
    for a in answers:duplicates[digest({k:v for k,v in a.items() if k!='item_id'})].append(a['item_id'])
    duplicate_checks=[{'items':ids,'a_profiles_consistent':len({profiles[0][i] for i in ids})==1,'b_profiles_consistent':len({profiles[1][i] for i in ids})==1} for ids in duplicates.values() if len(ids)>1]
    result={'phase':'P0_real_answer_calibration','item_count':len(rows),'profile_agreement_count':sum(r['same_scoring_profile'] for r in rows),'exact_profile_agreement':exact,'mutually_scorable':len(differences),'MAE':mae,'reference_status_agreement':status_agree,'scorable_coverage':coverage,'prespecified_quality_gate_pass':passed,'unique_answer_evidence_contexts':len(duplicates),'duplicate_context_checks':duplicate_checks,'items':rows,'branch_utilities_by_reviewer':utilities,'review_file_hashes':filehash,'design_sha256':sha256(OUT/'design.json'),'analysis_code_lock_sha256':sha256(OUT/'analysis-code-lock.json'),'ready_for_H1':False,'final_truth_created':False,'utility_scope':'Hand-selected exposed branches; descriptive calibration only. No pooled H1 effect, p-value, unbiased strategy ranking or40-question sample-size claim.'}
    write_new(dest,result)
    print(json.dumps({k:v for k,v in result.items() if k not in ['items','branch_utilities_by_reviewer','duplicate_context_checks','review_file_hashes']},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['packet','release','analyze']);p.add_argument('--reviewer',choices=['a','b']);p.add_argument('--out',type=Path);a=p.parse_args()
    if a.action=='packet':packet()
    elif a.action=='release':release(a.reviewer)
    else:analyze(a.out)
