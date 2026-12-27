#!/usr/bin/env python3
"""Seal a completed reference review, then release the frozen answer probes."""
from pathlib import Path
import argparse
import json
import shutil
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.utility_p0_prepare_atomic import ROOT, OUT, sha, save


def verify(folder, name):
    lock=json.loads((folder/name).read_text())
    for path,value in lock.items():
        if sha(folder/path)!=value:raise ValueError('changed input: '+path)


def release(tag):
    verify(OUT,'design-lock.json')
    p=ROOT/f'outputs/utility-p0-cursor-review-{tag}-v1/atomic-v3'
    verify(p,'reference-input-lock.json')
    ref=json.loads((p/'reference-check.json').read_text())
    refs=json.loads((p/'references.json').read_text())
    if ref.get('completed') is not True:raise ValueError('reference check incomplete')
    expected_ids={r['reference_id'] for r in refs}
    rows=ref['references']
    if len(rows)!=len(expected_ids) or {r['reference_id'] for r in rows}!=expected_ids:raise ValueError('reference coverage mismatch')
    for row in rows:
        if row['status'] not in ('reference_ok','scorable','reference_uncertain'):raise ValueError('unknown reference status')
        if not isinstance(row['reason'],str) or not row['reason'].strip():raise ValueError('missing source rationale')
        if row['status']!='reference_uncertain' and row['units_acceptable'] is not True:raise ValueError('reference units not accepted')
    save(p/'reference-before-answers-lock.json',{'reference-check.json':sha(p/'reference-check.json')})
    shutil.copyfile(OUT/'private/answers-to-release.json',p/'answers.json')
    save(p/'answer-release-lock.json',{n:sha(p/n) for n in ['answers.json','references.json','RUBRIC.md','reference-before-answers-lock.json','reference-check.json']})
    answers=json.loads((p/'answers.json').read_text());byref={r['reference_id']:r for r in refs}
    template={'schema':'atomic-v3-candidate','reviewer_identity':{'kind':'model','id':f'cursor-atomic-{tag}-v3','service':'Cursor desktop','model':'grok-4.7' if tag=='a' else 'claude-opus-5.5'},'completed':False,'reference_first_attested':False,'source_packet_sha256':sha(p/'answer-release-lock.json'),'items':[{'item_id':a['item_id'],'reference_status':'pending','units':[{'unit_id':u['unit_id'],'credit':None,'error_tags':[],'reason':None} for u in byref[a['reference_id']]['required_units']],'extraneous_material_error':None,'reason':None} for a in answers],'rubric_issues':[]}
    save(p/'grade-template.json',template)
    save(p/'grading-input-lock.json',{'answer-release-lock.json':sha(p/'answer-release-lock.json'),'grade-template.json':sha(p/'grade-template.json')})
    print(tag,'reference review locked;24 answers released, expected labels withheld')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('reviewer',choices=['a','b']);args=parser.parse_args();release(args.reviewer)
