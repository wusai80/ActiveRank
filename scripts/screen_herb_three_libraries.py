"""Citation-level census and reproducible, stratified semantic review packets.

This is label-aware dataset suitability screening, not retrieval evaluation.
No model calls; literal answer mentions never establish semantic necessity.
"""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from herb_fusion_v14 import artifact_text, RAW_SOURCES

RAW = ROOT / 'data/herb-fixed-db3bf9b3'
OUT = ROOT / 'outputs/herb-three-library-screen-20261125'
SEED = 'herb-three-library-screen-20261125-v1'
EXPOSED = {'SupportForce:0', 'ActionGenie:2', 'MonitorForce:0', 'WorkFlowGenie:1'}


def write(name, value):
    path = OUT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.write('\n')


def main():
    assert not OUT.exists()
    manifest = json.loads((ROOT / 'outputs/herb-fusion-v14/manifest.json').read_text())
    inventory, packets, hashes = [], {}, {}
    for path in sorted((RAW / 'data/products').glob('*.json')):
        rel = str(path.relative_to(RAW))
        hashes[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
        assert hashes[rel] == manifest['source_files'][rel]
        data = json.loads(path.read_text())
        artifacts, byid = [], defaultdict(list)
        for source in RAW_SOURCES:
            library = 'meetings' if source.startswith('meeting_') else source
            for occurrence, a in enumerate(data[source]):
                row = dict(id=a['id'], occurrence=occurrence, library=library, source=source,
                           text=artifact_text(path.stem, source, a), raw=a)
                artifacts.append(row)
                byid[a['id']].append(row)
        for i, q in enumerate(data['answerable_questions']):
            qid = f'{path.stem}:{i}'
            assert all(c in byid for c in q['citations'])
            cited = [r for c in q['citations'] for r in byid[c]]
            libraries = sorted({r['library'] for r in cited})
            if len(libraries) < 3:
                continue
            if 'authors and key reviewers' in q['question']:
                group = 'document_authors_reviewers'
            elif q['type'] == 'person':
                group = 'pr_engineer_aggregation'
            elif q['type'] == 'pr':
                group = 'pr_links'
            else:
                group = 'feature_content'
            answer = q['ground_truth']
            literal = {}
            if isinstance(answer, list):
                for lib in libraries:
                    # Diagnostic ONLY: presence of an ID/link is not proof of
                    # the requested role, topic, status or completeness.
                    literal[lib] = {str(item): [r['id'] for r in cited
                        if r['library'] == lib and str(item) in r['text']] for item in answer}
            row = dict(qid=qid, product=path.stem, question=q['question'], type=q['type'],
                group=group, libraries=libraries, citation_counts=dict(Counter(r['library'] for r in cited)),
                ground_truth=answer, citation_ids=q['citations'],
                cited_literal_answer_mentions=literal, semantic_three_way_necessity='not_established')
            inventory.append(row)
            packets[qid] = dict(question=row, cited_artifacts=cited)
    assert len(inventory) == 294
    groups = defaultdict(list)
    for row in inventory:
        if len(row['libraries']) == 3 and row['qid'] not in EXPOSED:
            groups[row['group']].append(row)
    selected = []
    for group, rows in sorted(groups.items()):
        selected.extend(sorted(rows, key=lambda r: hashlib.sha256(
            f"{SEED}|{r['qid']}".encode()).hexdigest())[:2])
    write('protocol.json', dict(seed=SEED, external_model_calls=0,
        benchmark_commit=manifest['benchmark_commit'], input_hashes=hashes,
        scope='Full citation census; two hash-selected cases per structural question family for direct assistant semantic inspection. Label-aware development screening, not independent evaluation.',
        necessity_rule='For every proposed indispensable library, identify a required answer fact and inspect alternatives in the other libraries. Citation membership and literal answer presence are not sufficient.',
        alternative_search_scope='Full same-product artifacts across all six raw sources; identity directory allowed only as explicit shared metadata. Absence in cited material does not prove corpus-wide absence.',
        prior_direct_answer_cases_excluded=sorted(EXPOSED),
        selection=[dict(qid=r['qid'], group=r['group']) for r in selected]))
    write('inventory.json', inventory)
    for r in selected:
        write(f"packets/{r['qid']}.json", packets[r['qid']])
    summary = dict(total_answerable=815, exactly_three_libraries=293, four_libraries=1,
        by_family=dict(Counter(r['group'] for r in inventory if len(r['libraries']) == 3)),
        library_combinations=dict(Counter('+'.join(r['libraries']) for r in inventory)),
        selected=[dict(qid=r['qid'], question=r['question'], group=r['group'],
            citation_counts=r['citation_counts']) for r in selected],
        external_model_calls=0, semantic_review_status='pending',
        caution='All counts here concern cited sources; no three-way necessity inferred.')
    write('census.json', summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
