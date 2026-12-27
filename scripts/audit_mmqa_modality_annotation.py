"""Aggregate annotation-field discrepancy; do not expose new question content."""
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/mmqa-library-inspection-20261117'
DEV = Path('/private/tmp/activerank-mmqa-dev.jsonl.gz')
TABLES = Path('/private/tmp/activerank-mmqa-tables.jsonl.gz')
CORPUS = ROOT / 'outputs/m3doc-retrieval-probe-20261115/corpus-doc-ids.json'


def records(path):
    with gzip.open(path, 'rt') as f:
        for line in f:
            yield json.loads(line)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    # Verify the original sealed audit before adding a separate addendum.
    manifest = json.loads((OUT / 'manifest.json').read_text())
    for name, digest in manifest['outputs'].items():
        assert sha(OUT / name) == digest, name
    for name, digest in manifest['inputs'].items():
        assert sha(name) == digest, name
    assert sha(ROOT / 'scripts/inspect_mmqa_library_structure.py') == manifest['script_sha256']
    table_ids = {x['id'] for x in records(TABLES)}
    corpus_ids = set(json.loads(CORPUS.read_text()))
    counts, typed, differences = Counter(), Counter(), 0
    target_type = 'Compare(Compose(TableQ,ImageQ),Compose(TableQ,TextQ))'
    for x in records(DEV):
        m = x['metadata']
        modalities = set(m['modalities'])
        support_modalities = {s['doc_part'] for s in x['supporting_context']}
        counts['+'.join(sorted(modalities))] += 1
        differences += modalities != support_modalities
        if m['type'] == target_type:
            tid = m.get('table_id')
            typed['queries'] += 1
            typed['table_id_in_native_catalog'] += tid in table_ids
            typed['table_id_in_current_corpus'] += tid in corpus_ids
            typed['table_id_in_support'] += any(s['doc_id'] == tid for s in x['supporting_context'])
            typed['image_text_only_metadata_and_support'] += modalities == support_modalities == {'image', 'text'}
    result = {
        'metadata_modality_counts': dict(counts),
        'metadata_vs_support_modality_disagreements': differences,
        'three_modality_generation_type': {'type': target_type, **dict(typed)},
        'interpretation': [
            '980 queries have two-library annotated support; annotations do not establish necessity.',
            'No query has three modalities in metadata.modalities or supporting_context.',
            '15 generation types mention table, image, and text, but final modality and support fields include only image and text.',
            'All 15 reference a native table; only 9 such table IDs belong to the current PDF corpus. This alone does not establish missing required evidence.',
            'Do not claim absence of three-library reasoning or presence of 15 verified three-library tasks without auditing construction and evidence necessity.',
        ],
        'provenance': {str(p): sha(p) for p in [DEV, TABLES, CORPUS, OUT / 'manifest.json', Path(__file__)]},
    }
    target = OUT / 'modality-annotation-addendum.json'
    with target.open('x') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
        f.write('\n')
    print(json.dumps({'original_manifest_verified': True, 'addendum': str(target),
                      'sha256': sha(target), 'generation_type_counts': dict(typed)}))


if __name__ == '__main__':
    main()
