"""Three bounded native GPT acquisitions at identical historical checkpoints.

This is a development pilot on selected cases, not an on-policy dynamic run.
The full actual checkpoint evidence is supplied and charged for both arms.
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import mmqa_gpt_native_transport as native

SOURCE = ROOT / 'outputs/mmqa-gpt-b30-h36-screened26-20261123'
OUT = ROOT / 'outputs/mmqa-conditional-acquisition-pilot3-20261124'
PROMPT = ROOT / 'prompts/conditional-acquisition-v1.txt'
CASES = (14, 20, 22)
BASE_COMMAND = native.command
HTTP_FLAGS = {'model_provider': 'openai_https', 'model_providers.openai_https.name': 'OpenAI HTTPS',
    'model_providers.openai_https.base_url': 'https://chatgpt.com/backend-api/codex',
    'model_providers.openai_https.wire_api': 'responses', 'model_providers.openai_https.supports_websockets': False,
    'model_providers.openai_https.request_max_retries': 0, 'model_providers.openai_https.stream_max_retries': 0,
    'model_providers.openai_https.requires_openai_auth': True}


def load(p):
    return json.loads(p.read_text())


def command(workspace, images):
    args = BASE_COMMAND(workspace, images)
    extras = []
    for key, value in HTTP_FLAGS.items():
        extras += ['-c', key + '=' + json.dumps(value)]
    return args[:-1] + extras + args[-1:]


def prepare():
    OUT.mkdir(exist_ok=False)
    protocol = load(SOURCE / 'protocol.json')
    qs = {q['index']: q for q in protocol['questions']}
    ranks = load(SOURCE / 'rankings.json')
    jobs = []
    for index in CASES:
        job = f'B30H36S{index:02d}D1'
        request = load(SOURCE / 'calls' / job / 'request.json')
        original = json.loads(request['input_text'])
        update = load(SOURCE / 'updates' / (job + '.json'))
        allocation = update['gate']['allocation']
        assert allocation['state']['observed_prefix_depths'] == original['observed_prefix_depths']
        data = {k: original[k] for k in ('question', 'documents', 'images', 'frozen_requirements')}
        data.update(current_hypotheses=allocation['state']['hypotheses'], current_parameters=allocation['parameters'],
                    observed_paid_counts=allocation['state']['observed_prefix_depths'], total_paid_budget=30)
        target = OUT / 'inputs' / f'S{index:02d}'
        target.mkdir(parents=True)
        native.write(target / 'input.json', data)
        for image in data['images']:
            did = ranks[qs[index]['qid']]['image_clip'][image['rank']-1]
            src = SOURCE / 'canonical-images' / (did + '.png')
            assert native.sha(src) == request['image_hashes'][image['file']]
            shutil.copyfile(src, target / image['file'])
        native.write(target / 'checkpoint.json', allocation)
        jobs.append(dict(**qs[index], job=f'S{index:02d}', workspace=str(target),
                         input_hashes={p.name: native.sha(p) for p in target.iterdir()}))
    native.write(OUT / 'protocol.json', dict(model=native.MODEL, effort=native.EFFORT, max_calls=3,
        no_automatic_retry=True, min_request_spacing_seconds=90, cases=jobs,
        prompt_sha256=native.sha(PROMPT), code_sha256=native.sha(Path(__file__)),
        scope='Selected development cases at first historical feedback checkpoint. Not full fresh-policy replay. No labels or answers sent; no frozen need/status changes.',
        known_exposure='Cases14/22 are near misses,20 is a prior regression. Results cannot be generalized as independent validation.'))
    print('Prepared3 frozen inputs, no model calls yet.')


def run(index):
    p = load(OUT / 'protocol.json')
    assert native.sha(PROMPT) == p['prompt_sha256']
    assert native.sha(Path(__file__)) == p['code_sha256']
    q = next(q for q in p['cases'] if q['index'] == index)
    workspace = Path(q['workspace'])
    for name, digest in q['input_hashes'].items():
        assert native.sha(workspace / name) == digest
    previous = list((OUT / 'calls').glob('*/started.json'))
    if not (OUT / 'calls' / q['job'] / 'started.json').exists():
        assert len(previous) < p['max_calls']
        if previous:
            wait = max(load(f)['started_unix'] for f in previous) + 90 - time.time()
            assert wait <= 0, f'Request spacing: wait {wait:.0f}s before starting'
    native.OUT = OUT
    native.command = command
    result = native.call(q['job'], workspace, PROMPT.read_text(), False)
    from activeprobe.conditional_acquisition import validate_acquisition
    validated = validate_acquisition(load(workspace / 'checkpoint.json')['state'],
        load(workspace / 'checkpoint.json')['parameters'], load(workspace / 'input.json'), result['response'])
    native.write(OUT / 'annotations' / (q['job'] + '.json'), validated)
    print(json.dumps(dict(index=index, acquisition_valid=True, entries=validated['acquisition']), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['prepare', 'run'])
    parser.add_argument('--index', type=int)
    args = parser.parse_args()
    prepare() if args.action == 'prepare' else run(args.index)
