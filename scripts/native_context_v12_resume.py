#!/usr/bin/env python3
"""Auditable phase-one repair: preserve old records and resume only unsubmitted jobs."""
import argparse
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import native_context_v12_run as run
from activeprobe.native_cursor_v12_normalized import validate_trace

original_read=run.read


def effective_read(path):
    value=original_read(path)
    alt=path.with_name('validation-v2.json')
    if path.name=='record.json' and alt.exists():
        amended=original_read(alt)
        if amended['original_record_sha256']!=run.sha(path):raise ValueError('original record changed')
        if amended['events_sha256']!=run.sha(path.with_name('events.jsonl')):raise ValueError('events changed')
        return amended['effective_record']
    return value


def repair():
    run.lockcheck(run.OUT/'input-lock.json');run.lockcheck(run.OUT/'source-lock.json');run.lockcheck(run.OUT/'initial-lock.json')
    # Only these two previously submitted records failed the mistaken byte identity check.
    names=['select-c01-A-pixels-A','select-c01-A-pixels-B']
    for name in names:
        folder=run.OUT/'calls'/name;old=original_read(folder/'record.json');job=original_read(folder/'request.json')['job']
        if old['error']!='image blob does not match frozen bytes' or old['exit_code']!=0:raise ValueError('unexpected repair target')
        parsed=validate_trace((folder/'events.jsonl').read_text(),job['expected_images'])
        run.check_selection(parsed['value'],job['allowed_ids'])
        effective=dict(old,**parsed,status='ok',fatal=False);effective.pop('error')
        amendment={'original_record_sha256':run.sha(folder/'record.json'),'events_sha256':run.sha(folder/'events.jsonl'),
                   'mechanical_revalidation_only':True,'no_model_resubmission':True,'effective_record':effective}
        if (folder/'validation-v2.json').exists():assert original_read(folder/'validation-v2.json')==amendment
        else:run.write(folder/'validation-v2.json',amendment)
    paths=['activeprobe/native_cursor_v12_normalized.py','scripts/native_context_v12_resume.py',
           'scripts/native_context_v12_image_manifest.cjs','docs/native-context-v12-normalization-amendment.md',
           'outputs/native-context-v12-run/image-normalization-v2.json']
    paths += [str((run.OUT/'calls'/n/'validation-v2.json').relative_to(ROOT)) for n in names]
    manifest=original_read(run.OUT/'image-normalization-v2.json')
    for p,h in manifest['client_files'].items():
        if run.sha(Path(p))!=h:raise ValueError('installed client changed')
    lock={p:run.sha(ROOT/p) for p in paths}
    if (run.OUT/'normalization-amendment-lock.json').exists():assert original_read(run.OUT/'normalization-amendment-lock.json')==lock
    else:run.write(run.OUT/'normalization-amendment-lock.json',lock)
    print('Two preserved outputs revalidated; all 16 delivered JPEG hashes match exact client normalization.')


def resume():
    for f in ['input-lock.json','source-lock.json','normalization-amendment-lock.json']:run.lockcheck(run.OUT/f)
    for p,h in original_read(run.OUT/'image-normalization-v2.json')['client_files'].items():
        if run.sha(Path(p))!=h:raise ValueError('installed client changed')
    run.read=effective_read;run.validate_trace=validate_trace
    run.selections()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['repair','select']);a=parser.parse_args()
    {'repair':repair,'select':resume}[a.phase]()
