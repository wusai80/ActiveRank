"""Prepare a blinded reader-only retest; no labels, prior answers or model calls."""
import json
from pathlib import Path
import sys
import hashlib
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from activeprobe.atomic_reader_v18 import make_request, prompt
from activeprobe.context_fusion_v17 import digest

PREV = ROOT / 'outputs/context-fusion-v17-kimi'
SOURCE = ROOT / 'outputs/context-fusion-v17'
OUT = ROOT / 'outputs/atomic-reader-v18'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as stream:
        stream.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def prepare():
    if OUT.exists():
        raise FileExistsError('Use a new version; do not overwrite frozen preparation.')
    verified = {}
    for folder in (PREV, SOURCE):
        seal = read(folder / 'delivery-seal.json')
        for name, expected in seal['artifact_files'].items():
            if sha(ROOT / name) != expected:
                raise ValueError('source seal changed: ' + name)
        verified[folder.name] = len(seal['artifact_files'])
    config = read(PREV / 'app-pilot/config.json')
    jobs, mapping = {}, []
    # The seal check hashes old artifacts; no old answer/interpretation or label
    # content is parsed or used to construct these requests.
    for qid in config['qids']:
        for arm in ['ordinary'] + config['variants']:
            context_path = (SOURCE / 'ordinary-reader-inputs' / qid / 'context.json' if arm == 'ordinary'
                            else PREV / 'app-pilot' / qid / ('reader_' + arm) / 'context.json')
            context = read(context_path)
            request = make_request(context)
            key = digest(context)  # Preserve evidence order, question, table and qid.
            task_id = 'r-' + key
            job = jobs.setdefault(task_id, {'task_id': task_id, 'request': request,
                                           'source_context_digest': key})
            if job['request'] != request:
                raise ValueError('deduplication collision')
            for c in request['evidence']:
                if c['modality'] == 'image' and sha(Path(c['image_path'])) != c['image_sha256']:
                    raise ValueError('image changed')
            mapping.append({'qid': qid, 'arm': arm, 'task_id': task_id,
                            'source_context_path': str(context_path),
                            'source_context_sha256': sha(context_path)})
    for task_id, job in jobs.items():
        folder = OUT / 'jobs' / task_id
        write(folder / 'request.json', job['request'])
        (folder / 'input.txt').write_text(prompt(job['request']))
        write(folder / 'images.json', [{'path': c['image_path'], 'sha256': c['image_sha256']}
                                     for c in job['request']['evidence'] if c['modality'] == 'image'])
    order = sorted(jobs, key=lambda t: hashlib.sha256(('atomic-reader-v18|' + t).encode()).hexdigest())
    write(OUT / 'arm-map.json', mapping)  # Offline coordinator only; never sent to readers.
    write(OUT / 'tasks.json', [{'task_id': t, 'status': 'not_submitted',
                              'request_id': jobs[t]['request']['request_id']} for t in order])
    write(OUT / 'manifest.json', {
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'status': 'prepared_not_executed', 'questions': len(config['qids']),
        'arm_question_pairs': len(mapping), 'unique_ordered_contexts': len(jobs),
        'planned_top_level_reader_tasks': len(jobs), 'new_selector_tasks': 0,
        'model_tasks_submitted': 0, 'source_seals_verified': verified,
        'source_seal_sha256': sha(PREV / 'delivery-seal.json'),
        'planned_provider': 'same Kimi App K3 进阶',
        'reader_contract': 'Atomic short answers; exact yes/no; no rewriting using gold.',
        'deduplication': 'One new answer per exactly identical ordered context, reused across matching arms; arms are not independent replicates.',
        'blinding': 'Opaque task IDs and no arm/score/selection-note fields in model inputs. Source image paths remain unchanged.',
        'retry_policy': 'No automatic retry or correction. Invalid outputs are recorded as failures, not silently replaced.',
        'measurement_limit': 'Semantic atomicity is not fully machine-verifiable; schema success is not correctness or transport certification.',
        'development_exposure': 'Six cases and prior outcomes already inspected; this is a reader-format development retest, not a fresh confirmation set.',
        'changes_from_v17': ['short-answer instructions', 'identical-context answer reuse', 'opaque condition paths'],
        'call_scope': 'Previous 42-task authorization was consumed; this preparation makes the additional 15-task reader-only scope concrete.'})
    print(json.dumps({'prepared_jobs': len(jobs), 'mapped_pairs': len(mapping), 'new_model_tasks': 0}))


if __name__ == '__main__':
    prepare()
