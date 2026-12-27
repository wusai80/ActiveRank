"""Inventory native MMQA libraries and their static entity links; no model calls.

Only aggregate annotations from dev; print question content solely for already
exposed diagnostic cases. Do not use support labels to construct library edges.
"""
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
from urllib.parse import unquote, urlparse

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/mmqa-library-inspection-20261117'
FILES = {k: Path('/private/tmp') / f'activerank-mmqa-{v}.jsonl.gz'
         for k, v in [('text', 'texts'), ('table', 'tables'), ('image', 'images')]}
DEV = Path('/private/tmp/activerank-mmqa-dev.jsonl.gz')
CORPUS = ROOT / 'outputs/m3doc-retrieval-probe-20261115/corpus-doc-ids.json'
EXAMPLES = {
    '3a0601e3f6eb5c24d63a6b4c4dd127bc': 'film_identification_and_years',
    '871e09ce0d6dd22c33e2abc5e070ded3': 'film_identity_and_cast',
    'eb292e02d2bf514866014b4aab480af3': 'castle_table_and_images',
    'de367b46c7a85e3dd1c1faabcdbaa475': 'single_library_transfer_table_control',
    'bf9ceb53d6cd876e29ecb40a865cc664': 'single_library_actor_text_control',
}


def entity_key(title='', url=''):
    parsed = urlparse(url or '')
    if '/wiki/' in parsed.path:
        title = unquote(parsed.path.split('/wiki/', 1)[1])
    return ' '.join((title or '').replace('_', ' ').split()).casefold()


def records(path):
    with gzip.open(path, 'rt') as f:
        for line in f:
            yield json.loads(line)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def main():
    catalogs = {}
    for kind, path in FILES.items():
        catalog = {}
        for x in records(path):
            assert x['id'] not in catalog, ('duplicate ID', kind, x['id'])
            r = {k: x[k] for k in ('id', 'title', 'url')}
            r['entity_key'] = entity_key(x['title'], x['url'])
            if kind == 'table':
                t = x['table']
                r.update({'table_name': t['table_name'], 'rows': len(t['table_rows']),
                    'columns': [c['column_name'] for c in t['header']],
                    'linked_entity_keys': sorted({entity_key(link.get('wiki_title', ''), link.get('url', ''))
                        for row in t['table_rows'] for cell in row for link in cell.get('links', [])
                        if link.get('wiki_title') or '/wiki/' in link.get('url', '')})})
            elif kind == 'text':
                r['characters'] = len(x['text'])
            else:
                r['declared_path'] = x['path']
            catalog[x['id']] = r
        catalogs[kind] = catalog
    corpus_ids = set(json.loads(CORPUS.read_text()))
    subsets = {k: {i: r for i, r in c.items() if i in corpus_ids} for k, c in catalogs.items()}

    def describe(cats):
        by_key = {k: set(x['entity_key'] for x in c.values()) for k, c in cats.items()}
        table_links = {}
        for target in ('text', 'image'):
            edges = set()
            linked_tables = set()
            foreign_tables = set()
            for tid, table in cats['table'].items():
                matched = set(table['linked_entity_keys']) & by_key[target]
                edges.update((tid, key) for key in matched)
                if matched:
                    linked_tables.add(tid)
                if matched - {table['entity_key']}:
                    foreign_tables.add(tid)
            table_links[target] = {'tables_linking_to_target_library': len(linked_tables),
                'tables_linking_to_other_entities': len(foreign_tables),
                'unique_table_entity_edges': len(edges)}
        return {'libraries': {k: {'records': len(c), 'unique_article_entities': len(by_key[k]),
                    'url_hosts': dict(Counter(urlparse(x['url']).hostname for x in c.values()))}
                    for k, c in cats.items()},
                'same_article_entity_overlap': {f'{a}+{b}': len(by_key[a] & by_key[b])
                    for a, b in [('text', 'table'), ('text', 'image'), ('table', 'image')]},
                'table_cell_links_to_libraries': table_links,
                'id_overlap_across_library_pairs': {f'{a}+{b}': len(set(cats[a]) & set(cats[b]))
                    for a, b in [('text', 'table'), ('text', 'image'), ('table', 'image')]}}

    inventory = {'native_full_catalog': describe(catalogs),
                 'current_m3doc_dev_corpus': describe(subsets),
                 'dev_corpus_ids': len(corpus_ids),
                 'dev_corpus_ids_missing_from_native_catalog': sorted(corpus_ids - set().union(*(set(c) for c in catalogs.values())))}
    query_types = Counter()
    modality_counts = Counter()
    link_checks = defaultdict(Counter)
    missing_support = Counter()
    examples = []
    n = 0
    for q in records(DEV):
        n += 1
        supports = {(x['doc_part'], x['doc_id']) for x in q['supporting_context']}
        modalities = sorted({x[0] for x in supports})
        modality_counts['+'.join(modalities)] += 1
        query_types[q['metadata']['type']] += 1
        known = defaultdict(list)
        for kind, did in supports:
            if did not in catalogs.get(kind, {}):
                missing_support[kind] += 1
            else:
                known[kind].append(catalogs[kind][did])
        for target in ('text', 'image'):
            if not known['table'] or not known[target]:
                continue
            group = f'table+{target}'
            link_checks[group]['queries'] += 1
            target_keys = {x['entity_key'] for x in known[target]}
            owner_matches = any(t['entity_key'] in target_keys for t in known['table'])
            linked = any(set(t['linked_entity_keys']) & target_keys for t in known['table'])
            foreign = any((set(t['linked_entity_keys']) - {t['entity_key']}) & target_keys for t in known['table'])
            link_checks[group]['same_article_owner_match'] += owner_matches
            link_checks[group]['table_cell_entity_link_match'] += linked
            link_checks[group]['table_cell_link_to_other_entity_match'] += foreign
        if q['qid'] in EXAMPLES:
            examples.append({'case': EXAMPLES[q['qid']], 'qid': q['qid'], 'question': q['question'],
                             'annotated_support_libraries': modalities,
                             'support_records': {k: [{a: v for a, v in row.items() if a != 'linked_entity_keys'}
                                                     for row in rows] for k, rows in known.items() if rows},
                             'explicit_table_links_to_support_entities': [
                                 {'table_id': t['id'], 'table_title': t['title'], 'target_library': kind,
                                  'target_id': row['id'], 'target_title': row['title']}
                                 for t in known['table'] for kind in ('text', 'image') for row in known[kind]
                                 if row['entity_key'] in t['linked_entity_keys']]})
    assert n == 2441 and len(examples) == 5
    qa = {'dev_queries': n, 'annotated_support_library_combinations': dict(modality_counts),
          'question_types': dict(query_types), 'annotated_cross_library_link_checks': dict(link_checks),
          'support_records_missing_from_native_catalog': dict(missing_support),
          'interpretation': 'Support annotations establish designed cross-library questions, not causal necessity after alternate evidence or model prior knowledge.',
          'exposure': 'Only already exposed cases printed; remaining dev question text and answers are not exported.'}
    cache = Path('/private/tmp/activerank-mmqa-v16-upstream/images')
    cached_ids = {p.stem for p in cache.iterdir() if p.is_file()} if cache.exists() else set()
    assets = {'known_native_image_cache': str(cache), 'known_cached_image_ids_in_full_catalog': len(cached_ids & set(catalogs['image'])),
              'known_cached_image_ids_in_dev_corpus': len(cached_ids & set(subsets['image'])),
              'caveat': 'Counts only this known native-image cache. Full PDF renders are not native image files; other caches not audited.'}
    OUT.mkdir(exist_ok=True)
    for name, value in [('inventory.json', inventory), ('query-structure.json', qa), ('exposed-examples.json', examples), ('native-image-cache.json', assets)]:
        with (OUT / name).open('x') as f:
            json.dump(value, f, ensure_ascii=False, indent=2)
            f.write('\n')
    manifest = {'inputs': {str(p): sha(p) for p in [*FILES.values(), DEV, CORPUS]},
                'script_sha256': sha(__file__),
                'outputs': {p.name: sha(p) for p in OUT.iterdir() if p.is_file()}}
    with (OUT / 'manifest.json').open('x') as f:
        json.dump(manifest, f, indent=2)
    print(json.dumps({'inventory': inventory, 'query_structure': qa, 'image_cache': assets}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
