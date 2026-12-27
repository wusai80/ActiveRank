"""Separate technical replay for black transparent previews; original scores kept."""
import argparse
import hashlib
from pathlib import Path
import shutil
from PIL import Image

import mmqa_exploration_transfer as parent
from inspect_mmqa_library_structure import sha, records, DEV
from mmqa_need_guided import save

OUT = parent.ROOT / 'outputs/mmqa-exploration-visibility-20261117'
WORK = Path('/private/tmp/activerank-mmqa-exploration-visibility-20261117')


def prepare():
    assert not OUT.exists()
    assert parent.load(parent.OUT / 'status.json')['phase'] == 'completed'
    parent.verify()
    jobs = []
    for old in parent.load(parent.OUT / 'estimator-jobs.json'):
        payload = parent.load(parent.OUT / 'inputs' / (old['job_id'] + '.json'))
        flags = []
        for image in payload['images']:
            path = parent.WORK / old['job_id'] / image['file']
            with Image.open(path) as im:
                if ('A' in im.getbands() and im.getchannel('A').getextrema() == (0, 255)
                        and im.convert('RGB').getextrema() == ((0, 0), (0, 0), (0, 0))):
                    flags.append(image['file'])
        if not flags:
            continue
        job = hashlib.sha256(('visibility-white-v1:' + old['job_id']).encode()).hexdigest()[:20]
        workspace = WORK / job
        workspace.mkdir(parents=True, exist_ok=False)
        for image in payload['images']:
            path = parent.WORK / old['job_id'] / image['file']
            if image['file'] in flags:
                with Image.open(path) as im:
                    rgba = im.convert('RGBA')
                    white = Image.new('RGBA', rgba.size, (255, 255, 255, 255))
                    Image.alpha_composite(white, rgba).convert('RGB').save(workspace / image['file'])
            else:
                shutil.copy2(path, workspace / image['file'])
        save(workspace / 'input.json', payload)
        assert sha(workspace / 'input.json') == old['workspace_files']['input.json']
        save(OUT / 'inputs' / (job + '.json'), payload)
        jobs.append(dict(old, original_job_id=old['job_id'], job_id=job, corrected_images=flags,
                         workspace_files={p.name: sha(p) for p in workspace.iterdir()}))
    assert len(jobs) == 1, 'Unexpected visibility scope; review before calls'
    save(OUT / 'jobs.json', jobs)
    save(OUT / 'protocol.json', {
        'purpose': 'Technical sensitivity check after observing solid-black display of a native black transparent pictogram. Original9 calls and primary score remain unchanged.',
        'criterion': 'Apply to every parent preview with variable0..255 alpha and identically zero RGB. Exactly1 job qualifies; selection uses pixel statistics, not success/failure labels.',
        'change': 'Alpha-composite the original PNG on opaque white, preserving dimensions and geometry. Input JSON, question, table excerpt, image title, model, prompt, and allocator unchanged.',
        'interpretation': 'Single technical replay after the original response. Both rendering and stochastic rerun can change the judgment; no causal effect size or replacement primary score.',
        'call_cap': 1, 'model': parent.transport.MODEL,
        'inputs': {str(p): sha(p) for p in [parent.OUT / 'manifest.json', parent.OUT / 'protocol.json', parent.OUT / 'evaluation/results.json']},
        'code': {str(p): sha(p) for p in [Path(__file__).resolve(), Path(parent.policy.__file__), Path(parent.transport.__file__)]}})
    save(OUT / 'prepared-manifest.json', {str(p.relative_to(OUT)): sha(p) for p in OUT.rglob('*') if p.is_file()})
    print({'prepared': len(jobs), 'preview': str(WORK / jobs[0]['job_id'] / jobs[0]['corrected_images'][0])}, flush=True)


def run():
    protocol = parent.load(OUT / 'protocol.json')
    for name, digest in {**protocol['inputs'], **protocol['code']}.items():
        assert sha(name) == digest
    for name, digest in parent.load(OUT / 'prepared-manifest.json').items():
        assert sha(OUT / name) == digest
    parent.transport.OUT = OUT
    for job in parent.load(OUT / 'jobs.json'):
        workspace = WORK / job['job_id']
        assert {p.name: sha(p) for p in workspace.iterdir()} == job['workspace_files']
        call = parent.transport.call(job['job_id'], workspace, parent.prompt(job['preview_x']), reader=True)
        result = call['response']
        assert result['answers'] == [] and result['insufficient_evidence'] is True
        payload = parent.load(workspace / 'input.json')
        solution = parent.allocate(result, payload, {'table': 7, 'image': 7}, budget=7)
        old = parent.load(parent.OUT / 'decisions' / (job['original_job_id'] + '.json'))
        pools = parent.load(parent.OUT / 'pools.json')[job['qid']]
        support = next({(s['doc_part'], s['doc_id']) for s in q['supporting_context']}
                       for q in records(DEV) if q['qid'] == job['qid'])
        def covered(quotas):
            return support <= {(lib, did) for lib, ids in pools.items() for did in ids[:quotas[lib]]}
        report = {'qid': job['qid'], 'original_quotas': old['allocation']['quotas'],
                  'normalized_quotas': solution['quotas'], 'original_all_support': covered(old['allocation']['quotas']),
                  'normalized_all_support': covered(solution['quotas']), 'normalized_response': result,
                  'allocation': solution, 'primary_result_replaced': False, 'call_id': job['job_id'],
                  'limitation': protocol['interpretation']}
        replay = parent.transport.validate_trace(OUT / 'calls' / job['job_id'] / 'stdout.jsonl', workspace, True)
        assert replay['response'] == result and replay['opened_images'] == job['preview_x']
        save(OUT / 'result.json', report)
        print({k: v for k, v in report.items() if k not in ('normalized_response', 'allocation')}, flush=True)
    save(OUT / 'manifest.json', {str(p.relative_to(OUT)): sha(p) for p in OUT.rglob('*') if p.is_file()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['prepare', 'run'])
    globals()[parser.parse_args().command]()
