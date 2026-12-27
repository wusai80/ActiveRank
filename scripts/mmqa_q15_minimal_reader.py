"""One same-model reader test of existing2+2 evidence plus common table."""
import argparse
import gzip
import json
import shutil
from pathlib import Path
import mmqa_gpt_native_transport as native
from mmqa_conditional_acquisition_pilot import command

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'outputs/mmqa-gpt-b30-h36-screened26-20261123'
POOL = ROOT / 'outputs/mmqa-scale36-pool-20261122'
OUT = ROOT / 'outputs/mmqa-q15-minimal-reader-20261124'


def load(p): return json.loads(p.read_text())


def prepare():
    OUT.mkdir(exist_ok=False)
    q = next(q for q in load(SOURCE / 'protocol.json')['questions'] if q['index'] == 15)
    ranks = load(SOURCE / 'rankings.json')[q['qid']]
    table = load(SOURCE / 'common-tables.json')[q['qid']]
    cats = {s: {r['id']: r for r in load(POOL / (s + '-catalog.json'))} for s in ('text', 'image')}
    data = dict(question=q['question'], documents=[], images=[])
    workspace = OUT / 'input'
    workspace.mkdir()
    for k, did in enumerate(ranks['text'][:2], 1):
        data['documents'].append(dict(id=f'T{k:02d}', library='text', title=cats['text'][did]['title'], rank=k, content=cats['text'][did]['text']))
    text = '\n'.join([table['title'], table['table_name'], ' | '.join(table['header'])] + [' | '.join(row) for row in table['rows']])
    data['documents'].append(dict(id='C01', library='table', title=table['title'], content=text))
    for k, did in enumerate(ranks['image_clip'][:2], 1):
        name = f'I{k:02d}.png'
        shutil.copyfile(SOURCE / 'canonical-images' / (did + '.png'), workspace / name)
        data['images'].append(dict(id=f'I{k:02d}', library='image', title=cats['image'][did]['title'], rank=k, file=name))
    native.write(workspace / 'input.json', data)
    prompt = load(SOURCE / 'protocol.json')['prompt'].split('Separate final reader contract:\n', 1)[1].split('\nOBSERVED-EVIDENCE UPDATE:', 1)[0]
    native.write(OUT / 'protocol.json', dict(question=q, max_calls=1, no_automatic_retry=True,
        model=native.MODEL, effort=native.EFFORT, reader_prompt=prompt, raw_evidence_budget=4,
        common_table_separate=True, code_sha256=native.sha(Path(__file__)),
        input_hashes={f.name: native.sha(f) for f in workspace.iterdir()},
        scope='Exposed-case diagnostic of alternate evidence, not retrieval coverage improvement. Reader sees no planner notes, proposed answer, labels, or future evidence.'))
    print('Prepared exact2+2 reader input.')


def run():
    p = load(OUT / 'protocol.json')
    assert native.sha(Path(__file__)) == p['code_sha256']
    for name, h in p['input_hashes'].items(): assert native.sha(OUT / 'input' / name) == h
    native.OUT = OUT
    native.command = command
    result = native.call('reader', OUT / 'input', p['reader_prompt'], True)
    # Only now load official answer and support labels.
    with gzip.open(ROOT / 'data/mmqa/MMQA_train.jsonl.gz', 'rt') as stream:
        gold = next(q for line in stream if (q := json.loads(line))['qid'] == p['question']['qid'])
    answer_objects = gold['answers']
    answers = [x['answer'] if isinstance(x, dict) else x for x in answer_objects]
    predicted = result['response']['answers']
    normalize = lambda text: ' '.join(str(text).casefold().split())
    exact = sorted(map(normalize, predicted)) == sorted(map(normalize, answers))
    native.write(OUT / 'evaluation.json', dict(response=result['response'], gold_answers=answers,
        simple_normalized_exact_match=exact, standard_mmqa_metric=False,
        note='Exact case/whitespace-normalized answer comparison; not a new dataset-wide reader accuracy.',
        new_llm_calls=1, usage=result['usage'], image_count=result['opened_images']))
    print(json.dumps(dict(response=result['response'], exact_match=exact, usage=result['usage']), ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('action', choices=['prepare', 'run'])
    prepare() if parser.parse_args().action == 'prepare' else run()
