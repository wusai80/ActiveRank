"""Collect reader-only retest artifacts; score only after all 15 pass and lock."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from activeprobe.atomic_reader_v18 import validate_answer

PREP = ROOT / 'outputs/atomic-reader-v18'
RUN = ROOT / 'outputs/atomic-reader-v18-run'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def collect():
    seal = read(PREP / 'delivery-seal.json')
    for filename, expected in seal['artifact_files'].items():
        if sha(ROOT / filename) != expected:
            raise ValueError('preparation changed: ' + filename)
    status = []
    for task in read(PREP / 'tasks.json'):
        task_id = task['task_id']
        result = RUN / 'results' / (task_id + '.json')
        record = {'task_id': task_id, 'status': 'no_result'}
        if result.exists():
            record['raw_sha256'] = sha(result)
            try:
                request = read(PREP / 'jobs' / task_id / 'request.json')
                value = validate_answer(request, read(result))
                target = RUN / 'validated' / (task_id + '.json')
                if target.exists() and read(target) != value:
                    raise ValueError('answer changed after validation')
                write(target, value)
                record['status'] = 'schema_valid'
            except (ValueError, TypeError, KeyError) as error:
                record.update(status='invalid', error=str(error))
        status.append(record)
    write(RUN / 'collection-status.json', status)
    return status


def score(status):
    if len(status) != 15 or any(r['status'] != 'schema_valid' for r in status):
        raise ValueError('All 15 unique outputs must validate before opening labels; failures remain explicit.')
    lock = {r['task_id']: r['raw_sha256'] for r in status}
    lockfile = RUN / 'pre-score-output-lock.json'
    if lockfile.exists():
        if read(lockfile)['raw_result_sha256'] != lock:
            raise ValueError('raw results changed after scoring lock')
    else:
        write(lockfile, {'locked_utc': datetime.now(timezone.utc).isoformat(),
                         'raw_result_sha256': lock})
    sys.path[:0] = [str(ROOT / 'upstream/multimodalqa-v16'),
                   '/private/tmp/activerank-mmqa-v16-deps']
    from evaluate import list_em, list_f1
    rows = []
    for item in read(PREP / 'arm-map.json'):
        value = read(RUN / 'validated' / (item['task_id'] + '.json'))
        labels = read(ROOT / 'outputs/mmqa-fusion-v16/labels' / (item['qid'] + '.json'))
        reference = [str(a['answer']) for a in labels['answers']]
        rows.append({'qid': item['qid'], 'arm': item['arm'], 'task_id': item['task_id'],
                     'answer': value['answer'], 'reference': reference,
                     'em': list_em(value['answer'], reference), 'f1': list_f1(value['answer'], reference)})
    summary = {}
    for arm in sorted({r['arm'] for r in rows}):
        selected = [r for r in rows if r['arm'] == arm]
        summary[arm] = {'questions': len(selected),
                        'em_percent': 100 * sum(r['em'] for r in selected) / len(selected),
                        'f1_percent': 100 * sum(r['f1'] for r in selected) / len(selected)}
    write(RUN / 'results.json', {
        'status': 'reader_only_development_retest', 'unique_reader_results': len(status),
        'mapped_arm_question_pairs': len(rows), 'summary': summary, 'rows': rows,
        'no_new_selections': True, 'answers_shared_for_identical_ordered_contexts': True,
        'limits': ['Reused six exposed development questions; no new confirmation sample.',
                   'Reader prompt, deduplication and condition masking changed together.',
                   'Schema validation does not certify semantic atomicity or pixel delivery.',
                   'Native App transport limits and v17 selection protocol deviations persist.',
                   'No post-hoc answer normalization, reference-based repair or replacement.']})
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--score', action='store_true')
    args = parser.parse_args()
    records = collect()
    print(json.dumps({'unique_tasks': len(records),
                      'valid': sum(r['status'] == 'schema_valid' for r in records),
                      'invalid': sum(r['status'] == 'invalid' for r in records)}))
    if args.score:
        print(json.dumps(score(records), indent=2))
