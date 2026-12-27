"""Select and seal new native text/image queries using metadata, never outcomes."""
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from inspect_mmqa_library_structure import entity_key

OUT = ROOT / 'outputs/mmqa-expanded-pool-20261122'
DATA = ROOT / 'data/mmqa'


def load(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def records(p):
    with gzip.open(p, 'rt') as f:
        yield from map(json.loads, f)


def write(name, data):
    with (OUT / name).open('x') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write('\n')


def resources(q):
    m = q['metadata']
    return ({'table:' + m['table_id']} |
            {'text:' + x for x in m['text_doc_ids']} |
            {'image:' + x for x in m['image_doc_ids']})


def main():
    policy = load(OUT / 'preregistration.json')
    assert not (OUT / 'sample-lock.json').exists()
    sizes = {'train': 11698210, 'images': 2649609, 'texts': 45851194}
    provenance = {}
    for name, size in sizes.items():
        raw = Path('/private/tmp') / f'activerank-mmqa-{name}-20261122.jsonl.gz'
        assert raw.stat().st_size == size
        target = DATA / f'MMQA_{name}.jsonl.gz'
        if target.exists():
            assert sha(target) == sha(raw)
        else:
            shutil.copyfile(raw, target)
        provenance[name] = {'path': str(target), 'sha256': sha(target), 'bytes': size,
            'url': f'https://raw.githubusercontent.com/allenai/multimodalqa/{policy["official_revision"]}/dataset/MMQA_{name}.jsonl.gz'}
    dev = list(records(DATA / 'MMQA_dev.jsonl.gz'))
    old_resources = set().union(*(resources(q) for q in dev))
    old_ids = {q['qid'] for q in dev}
    train = list(records(DATA / 'MMQA_train.jsonl.gz'))
    candidates = [q for q in train if set(q['metadata']['modalities']) == {'text', 'image'}]
    eligible = {q['qid']: q for q in candidates
                if q['qid'] not in old_ids and not resources(q) & old_resources}
    # Metadata-only connected components, including candidate distractors.
    parent = {qid: qid for qid in eligible}

    def find(q):
        while parent[q] != q:
            parent[q] = parent[parent[q]]
            q = parent[q]
        return q

    first = {}
    for qid in sorted(eligible):
        for resource in sorted(resources(eligible[qid])):
            if resource in first:
                a, b = find(qid), find(first[resource])
                parent[max(a, b)] = min(a, b)
            else:
                first[resource] = qid
    groups = {}
    for qid in eligible:
        groups.setdefault(find(qid), []).append(qid)
    key = lambda x: hashlib.sha256((policy['seed'] + ':' + x).encode()).hexdigest()
    group_ids = sorted(groups, key=key)[:policy['target_resource_groups']]
    selected = [min(groups[g], key=key) for g in group_ids]
    calibration_n = len(selected) // 4
    split = {q: 'calibration' if i < calibration_n else 'evaluation'
             for i, q in enumerate(selected)}
    assert len(set(selected)) == len(selected)
    all_selected_resources = set()
    for q in selected:
        rs = resources(eligible[q])
        assert not rs & (old_resources | all_selected_resources)
        all_selected_resources |= rs
    # No support labels or answers are used above or in the corpus below.
    write('sample-lock.json', {'qids': selected, 'splits': split, 'selected_group_ids': group_ids,
        'all_eligible_groups': {g: sorted(v) for g, v in sorted(groups.items())},
        'train_questions': len(train), 'native_text_image_questions': len(candidates),
        'eligible_questions': len(eligible), 'eligible_groups': len(groups),
        'selected': len(selected), 'calibration': calibration_n,
        'evaluation': len(selected) - calibration_n, 'uses_outcome_filtering': False,
        'exclusion_scope': 'ALL official dev metadata context IDs, not just previous method samples',
        'preregistration_sha256': sha(OUT / 'preregistration.json')})
    write('questions.json', [{'qid': q, 'question': eligible[q]['question'],
                             'split': split[q], 'metadata': {k: eligible[q]['metadata'][k]
                             for k in ('table_id', 'text_doc_ids', 'image_doc_ids', 'modalities', 'type')}}
                            for q in selected])
    old_texts = [d for d in load(ROOT / 'outputs/mmqa-need-guided-20261117/catalog.json') if d['library'] == 'text']
    old_images = load(ROOT / 'outputs/mmqa-visual-quota-retrieval-20261117/image-catalog.json')
    text_ids = {x['id'] for x in old_texts} | {x for q in selected for x in eligible[q]['metadata']['text_doc_ids']}
    image_ids = {x['id'] for x in old_images} | {x for q in selected for x in eligible[q]['metadata']['image_doc_ids']}
    text_catalog = {d['id']: d for d in old_texts}
    for d in records(DATA / 'MMQA_texts.jsonl.gz'):
        if d['id'] in text_ids and d['id'] not in text_catalog:
            text_catalog[d['id']] = dict(d, library='text', text=d['title'] + '\n' + d['text'],
                                          entity_key=entity_key(d['title'], d['url']))
    images = {d['id']: d for d in records(DATA / 'MMQA_images.jsonl.gz') if d['id'] in image_ids}
    assert set(text_catalog) == text_ids and set(images) == image_ids
    write('text-catalog.json', [text_catalog[k] for k in sorted(text_catalog)])
    write('image-catalog.json', [images[k] for k in sorted(images)])
    table_ids = {eligible[q]['metadata']['table_id'] for q in selected}
    tables = [t for t in records(Path('/private/tmp/activerank-mmqa-tables.jsonl.gz')) if t['id'] in table_ids]
    assert {t['id'] for t in tables} == table_ids
    write('common-tables.json', tables)
    image_dir = OUT / 'original-images'
    write('image-download-plan.json', {d['id']: {'path': d['path'],
        'output_path': str(image_dir / (d['id'] + Path(d['path']).suffix))} for d in images.values()})
    shutil.copyfile(ROOT / 'outputs/mmqa-visual-quota-retrieval-20261117/zip-index.json', OUT / 'zip-index.json')
    write('source-manifest.json', provenance)
    write('corpus-lock.json', {'text_count': len(text_catalog), 'image_count': len(images),
        'old_text_distractors': len(old_texts), 'old_image_distractors': len(old_images),
        'support_labels_used_to_build_corpus': False,
        'hashes': {name: sha(OUT / name) for name in ('sample-lock.json', 'questions.json',
            'text-catalog.json', 'image-catalog.json', 'common-tables.json', 'image-download-plan.json')},
        'script_sha256': sha(Path(__file__))})
    print(json.dumps({k: load(OUT / 'sample-lock.json')[k] for k in ('train_questions',
        'native_text_image_questions', 'eligible_questions', 'eligible_groups', 'selected', 'calibration', 'evaluation')}))
    print(json.dumps({'text_count': len(text_catalog), 'image_count': len(images)}))


if __name__ == '__main__':
    main()
