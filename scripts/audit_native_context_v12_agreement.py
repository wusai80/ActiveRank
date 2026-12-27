#!/usr/bin/env python3
"""Descriptive agreement breakdown; do not inflate reliability with empty-unit cases."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.native_context_v12_run import OUT as PHASE1,read,write,lockcheck,JUDGES
from scripts.native_context_v12_stage2 import OUT


def main():
    lockcheck(OUT/'grade-lock.json')
    grades=read(OUT/'grades.json');private=read(OUT/'grading-preparation/private-map.json')
    primary=set(read(PHASE1/'rubric.json')['primary_case_ids']);profiles={j:{} for j in JUDGES}
    for name,r in grades.items():
        if r['status']!='ok':continue
        _,cid,j=name.split('-');v=r['value']
        for g in v['grades']:
            profiles[j][cid+':'+g['answer_id']]={'credits':g['credits'],'extra_error':bool(g['extra_material_errors']),'reference_status':v['reference_status']}
    paired=set(profiles['J1'])&set(profiles['J2'])
    groups={'all':paired,'fixed_primary_cases':{k for k in paired if k.split(':')[0] in primary},
            'preexisting_unresolved_cases':{k for k in paired if k.split(':')[0] not in primary},
            'both_judges_scorable':{k for k in paired if all(profiles[j][k]['reference_status']=='scorable' for j in JUDGES)}}
    summaries={}
    for label,keys in groups.items():
        summaries[label]={'paired_answers':len(keys),'identical_profiles':sum(profiles['J1'][k]==profiles['J2'][k] for k in keys),
                         'same_extra_error_flag':sum(profiles['J1'][k]['extra_error']==profiles['J2'][k]['extra_error'] for k in keys)}
    differences=[]
    for k in sorted(paired):
        a,b=profiles['J1'][k],profiles['J2'][k]
        if a!=b:
            def q(r):
                credits=r['credits']
                return sum(credits.values())/len(credits) if credits and all(v is not None for v in credits.values()) else None
            qa,qb=q(a),q(b)
            differences.append({'case_id':k.split(':')[0],'answer_id':k.split(':')[1],'private_answer':private[k],
                'primary':k.split(':')[0] in primary,'J1':a,'J2':b,'Q_J1':qa,'Q_J2':qb,
                'absolute_Q_gap':None if qa is None or qb is None else abs(qa-qb)})
    differences.sort(key=lambda r:-(r['absolute_Q_gap'] if r['absolute_Q_gap'] is not None else -1))
    result={'purpose':'descriptive audit only; no score replacement, adjudication or case removal',
            'expected_answers_per_judge':len(private),'groups':summaries,'disagreements':differences,
            'interpretation':'Preexisting unresolved cases have no required-unit credits. Report primary/scorable agreement separately; answers are clustered within cases, not independent samples.'}
    write(OUT/'agreement-audit.json',result)
    print(summaries)


if __name__=='__main__':main()
