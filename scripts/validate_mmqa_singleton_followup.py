"""Post-hoc two-call diagnostic, separate from the sealed 30-call screen."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil

import m3doc_grok_comparison as transport
from inspect_mmqa_library_structure import sha, records, DEV
from m3doc_grok_evaluate import metric_functions

ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / 'outputs/mmqa-two-library-validation-20261117'
OUT = ROOT / 'outputs/mmqa-two-library-singleton-followup-20261117'
WORK = Path('/private/tmp/activerank-mmqa-two-library-singleton-followup-20261117')
QID = '9caddb0fae096610af12f087659a7d08'


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.write('\n')


def prepare():
    assert not OUT.exists()
    parent_protocol = json.loads((PARENT / 'protocol.json').read_text())
    jobs = json.loads((PARENT / 'jobs.json').read_text())
    oracle = next(j for j in jobs if j['qid'] == QID and j['arm'] == 'oracle_support')
    source = Path('/private/tmp/activerank-mmqa-two-library-validation-20261117') / oracle['job_id'] / 'input.json'
    assert sha(source) == oracle['input_sha256']
    original = json.loads(source.read_text())
    newjobs = []
    for kind in ['table', 'text']:
        docs = [d for d in original['documents'] if d['library'] == kind]
        assert len(docs) == 1
        jobid = 'singleton-' + kind + '-' + QID[:12]
        save(WORK / jobid / 'input.json', {'question': original['question'], 'documents': [dict(docs[0], id='E01')]})
        newjobs.append({'job_id': jobid, 'arm': kind, 'input_sha256': sha(WORK / jobid / 'input.json')})
    save(OUT / 'protocol.json', {
        'purpose': 'Check whether the one remaining specific-location candidate requires both oracle documents.',
        'selection': 'POST-HOC after all 30 screen outputs were scored; not an independent confirmation sample.',
        'qid': QID, 'prompt': parent_protocol['prompt'], 'model': parent_protocol['model'],
        'call_cap': 2, 'repeats': 1, 'fresh_sessions': True, 'oracle_parent_job': oracle['job_id'],
        'parent_manifest_sha256': sha(PARENT / 'manifest.json'), 'script_sha256': sha(Path(__file__)),
        'auditor_sha256': sha(Path(transport.__file__)), 'jobs': newjobs,
        'decision': 'If either singleton answers the specific location correctly, do not label this question both-library-necessary for this reader.',
        'limits': 'Gold-selected context and one replicate. Success does not establish independently supported identification of the film or a retrieval/fusion advantage.'})
    shutil.copy2(__file__, OUT / 'driver-snapshot.py')
    print('Frozen two follow-up singleton inputs; original prompt and document content unchanged.')


def run():
    p = json.loads((OUT / 'protocol.json').read_text())
    assert sha(Path(__file__)) == p['script_sha256']
    assert sha(Path(transport.__file__)) == p['auditor_sha256']
    assert sha(PARENT / 'manifest.json') == p['parent_manifest_sha256']
    transport.OUT = OUT
    def one(j):
        workspace = WORK / j['job_id']
        assert sha(workspace / 'input.json') == j['input_sha256']
        r = transport.call(j['job_id'], workspace, p['prompt'], reader=True)
        assert set(r['response']['evidence_ids']) <= {'E01'}
        return dict(j, call=r)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(one, p['jobs']))
    gold = next([str(a['answer']) for a in q['answers']] for q in records(DEV) if q['qid'] == QID)
    m = metric_functions()
    for r in results:
        r['scores'] = {k: float(m[k](r['call']['response']['answers'], gold)) for k in ['list_em', 'list_f1']}
    save(OUT / 'results.json', results)
    save(OUT / 'manifest.json', {str(f.relative_to(OUT)): sha(f) for f in OUT.rglob('*') if f.is_file()})
    print(json.dumps([{'arm': r['arm'], 'response': r['call']['response'], 'scores': r['scores']} for r in results], ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['prepare', 'run'])
    globals()[parser.parse_args().command]()
