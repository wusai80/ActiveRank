#!/usr/bin/env python3
"""Validate two external anchor reviews and compare to sealed coordinator expectations."""
from pathlib import Path
import argparse
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from activeprobe.utility_atomic_review import compare
from scripts.utility_p0_prepare_atomic import OUT,sha,save
from scripts.utility_p0_release_atomic import verify


def analyze(destination):
    verify(OUT,'design-lock.json')
    source_lock=json.loads((OUT/'code-lock.json').read_text())
    for name,digest in source_lock.items():
        if sha(ROOT/name)!=digest:raise ValueError('analysis code changed since lock')
    refs=json.loads((OUT/'references.json').read_text())
    answers=json.loads((OUT/'private/answers-to-release.json').read_text())
    expectations=json.loads((OUT/'private/coordinator-expectations.json').read_text())
    reviews=[];hashes=[];provenance={}
    for tag in 'ab':
        p=ROOT/f'outputs/utility-p0-cursor-review-{tag}-v1/atomic-v3'
        for lock in ['reference-input-lock.json','reference-before-answers-lock.json','answer-release-lock.json','grading-input-lock.json']:
            verify(p,lock)
        if (p/'answers.json').read_bytes()!=(OUT/'private/answers-to-release.json').read_bytes():raise ValueError('answer release differs')
        if (p/'references.json').read_bytes()!=(OUT/'references.json').read_bytes():raise ValueError('reference release differs')
        reviews.append(json.loads((p/'grades.json').read_text()))
        hashes.append(sha(p/'answer-release-lock.json'))
        provenance[tag]={n:sha(p/n) for n in ['reference-check.json','grades.json','answer-release-lock.json','grading-input-lock.json']}
    result=compare(*reviews,answers,refs,hashes,expectations)
    result['provenance']=provenance
    result['design_lock_sha256']=sha(OUT/'design-lock.json')
    result['code_lock_sha256']=sha(OUT/'code-lock.json')
    save(destination,result)
    print(json.dumps({k:v for k,v in result.items() if k not in ['items','provenance']},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);args=p.parse_args();analyze(args.out)
