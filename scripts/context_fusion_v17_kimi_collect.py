"""Validate App-written outputs and prepare source-only fresh reader inputs.

This is not a transport validator. App observations are weaker than API traces.
No labels are accessed and no inference is fabricated or retried here.
"""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from activeprobe.context_fusion_v17 import materialize, reader_prompt, digest

OUT = ROOT / 'outputs/context-fusion-v17-kimi/app-pilot'
SOURCE = ROOT / 'outputs/context-fusion-v17'


def read(path):
    return json.loads(path.read_text())


def frozen_write(path, value):
    text = json.dumps(value, ensure_ascii=False, indent=2) + '\n'
    if path.exists():
        if path.read_text() != text:
            raise ValueError('Previously recorded artifact changed: ' + str(path))
    else:
        path.write_text(text)


def check_answer(answer, context):
    if not isinstance(answer, dict) or set(answer) != {'answer', 'citations', 'unresolved'}:
        raise ValueError('Invalid answer fields')
    for field in answer:
        if not isinstance(answer[field], list) or any(not isinstance(x, str) for x in answer[field]):
            raise ValueError('Invalid answer field type')
    allowed = {c['id'] for c in context['evidence']}
    if context['common_table'] is not None:
        allowed.add('TABLE')
    if not set(answer['citations']) <= allowed:
        raise ValueError('Citation outside reader context')


def main():
    config = read(OUT / 'config.json')
    status = []
    for qid in config['qids']:
        for arm in config['variants']:
            folder = OUT / qid / arm
            result = folder / 'result.json'
            record = {'qid': qid, 'arm': arm, 'kind': 'selector', 'status': 'pending'}
            if result.exists():
                try:
                    request = read(SOURCE / 'selector-inputs' / arm / qid / 'request.json')
                    decision = read(result)
                    context, delta = materialize(request, decision)
                    reader = OUT / qid / ('reader_' + arm)
                    reader.mkdir(exist_ok=True)
                    frozen_write(reader / 'context.json', context)
                    frozen_write(folder / 'validated-decision.json', decision)
                    frozen_write(folder / 'delta.json', delta)
                    original = reader_prompt(context)
                    instruction, _ = original.rsplit('\n', 1)
                    text = instruction + '\n' + json.dumps(context, ensure_ascii=False, indent=2) + '\n'
                    path = reader / 'input-readable.txt'
                    if path.exists() and path.read_text() != text:
                        raise ValueError('Reader input changed')
                    path.write_text(text)
                    record.update(status='schema_valid', selected_ids=decision['selected_ids'],
                                  result_digest=digest(decision), reader_input=str(path))
                except (ValueError, TypeError, KeyError) as exc:
                    record.update(status='invalid', error=str(exc))
            status.append(record)
        for arm in ['ordinary'] + ['reader_' + a for a in config['variants']]:
            folder = OUT / qid / arm
            result = folder / 'result.json'
            record = {'qid': qid, 'arm': arm, 'kind': 'reader', 'status': 'pending'}
            if result.exists():
                try:
                    context_path = (SOURCE / 'ordinary-reader-inputs' / qid / 'context.json'
                                    if arm == 'ordinary' else folder / 'context.json')
                    context = read(context_path)
                    answer = read(result)
                    check_answer(answer, context)
                    frozen_write(folder / 'validated-answer.json', answer)
                    record.update(status='schema_valid', answer=answer['answer'],
                                  result_digest=digest(answer))
                except (ValueError, TypeError, KeyError) as exc:
                    record.update(status='invalid', error=str(exc))
            status.append(record)
    (OUT / 'collection-status.json').write_text(json.dumps(status, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps([r for r in status if r['status'] != 'pending'], ensure_ascii=False, indent=2))
    print('Completed:', sum(r['status'] == 'schema_valid' for r in status), '/', len(status))


if __name__ == '__main__':
    main()
