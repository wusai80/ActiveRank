"""Question-disjoint expansion, fixed hash order, no outcome-based selection."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from inspect_mmqa_library_structure import entity_key

OUT = ROOT / 'outputs/mmqa-offline256-pool-20261125'
SOURCE = ROOT / 'outputs/mmqa-wide64-pool-20261124'
SEED = 'activerank-offline256-question-disjoint-20261125-v1'


def load(p): return json.loads(Path(p).read_text())
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p, x):
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('x') as f: json.dump(x, f, ensure_ascii=False, indent=2); f.write('\n')
def records(p):
    with gzip.open(p, 'rt') as f: yield from map(json.loads, f)
def norm(s): return re.sub(r'\W+', ' ', unicodedata.normalize('NFKC', s).casefold()).strip()
def resources(q):
    m = q['metadata']
    return {'table:' + m['table_id']} | {'text:' + x for x in m['text_doc_ids']} | {'image:' + x for x in m['image_doc_ids']}


def inventory():
    ids, texts, hashes = set(), set(), {}
    paths = set()
    for name in ('protocol.json', 'sample-lock.json', 'questions.json', 'exposure-registry.json'):
        paths.update((ROOT / 'outputs').rglob(name))
    paths.update((ROOT / 'outputs').glob('*/inputs/*.json'))
    paths.update((ROOT / 'outputs').glob('*/inputs/*/input.json'))
    paths.update((ROOT / 'outputs').glob('*/jobs/*/input.json'))
    paths.update((ROOT / 'outputs').glob('*/requests/*.json'))
    def walk(x):
        if isinstance(x, dict):
            if isinstance(x.get('qid'), str): ids.add(x['qid'])
            if isinstance(x.get('question'), str): texts.add(norm(x['question']))
            for k, v in x.items():
                if k in ('qids', 'seen_qids') and isinstance(v, list): ids.update(y for y in v if isinstance(y, str))
                elif isinstance(v, (dict, list)): walk(v)
        elif isinstance(x, list):
            for v in x: walk(v)
    for p in sorted(paths):
        if OUT in p.parents: continue
        before = (len(ids), len(texts)); walk(load(p))
        if before != (len(ids), len(texts)): hashes[str(p)] = sha(p)
    return ids, texts, hashes


def prepare():
    assert not OUT.exists()
    seen, texts, hashes = inventory()
    # No answer/support fields enter selection memory.
    train = [dict(qid=q['qid'], question=q['question'], metadata={k:q['metadata'][k]
             for k in ('table_id','text_doc_ids','image_doc_ids','modalities','type')})
             for q in records(ROOT / 'data/mmqa/MMQA_train.jsonl.gz')]
    texts |= {norm(q['question']) for q in train if q['qid'] in seen}
    old_resources = set().union(*(resources(q) for q in train if q['qid'] in seen))
    eligible = [q for q in train if set(q['metadata']['modalities']) == {'text', 'image'}
                and q['metadata']['text_doc_ids'] and q['metadata']['image_doc_ids']
                and q['qid'] not in seen and norm(q['question']) not in texts]
    eligible.sort(key=lambda q: hashlib.sha256((SEED + ':' + q['qid']).encode()).hexdigest())
    chosen, selected_texts = [], set()
    for q in eligible:
        key = norm(q['question'])
        if key in selected_texts: continue
        chosen.append(dict(q, index=len(chosen) + 1)); selected_texts.add(key)
        if len(chosen) == 256: break
    assert len(chosen) == 256
    assert not seen & {q['qid'] for q in chosen}
    write(OUT / 'exposure-registry.json', {'seen_qids': sorted(seen), 'normalized_questions': sorted(texts), 'input_hashes': hashes})
    write(OUT / 'sample-lock.json', {'seed': SEED, 'qids': [q['qid'] for q in chosen],
        'eligible_count': len(eligible), 'seen_qid_count': len(seen), 'selected_count': len(chosen),
        'selection': 'First 256 unique normalized questions in fixed SHA256(seed:qid) order; exclude all conservatively registered prior qids and question strings; native modalities exactly text and image. No alternative seed or outcome selection.',
        'qualification': 'Question-disjoint project evaluation using official train data, not resource-disjoint, connected-component-disjoint, pretraining-clean or official test results.',
        'questions_sharing_prior_metadata_resources': sum(bool(resources(q) & old_resources) for q in chosen),
        'type_counts': dict(Counter(q['metadata']['type'] for q in chosen)),
        'labels_or_retrieval_scores_used': False, 'llm_calls': 0,
        'evaluation_plan': 'Lock corpus and original-query BM25/CLIP rankings before support-label coverage. B8/12/16/20/30/36/48/60/72; H36. Measure the first budget containing ALL gold support for fixed25/50/75percent text shares and gold-aware ideal allocation. All intermediate ranks cost budget, no free skips or need-conditioned filtering. Report every selected query, including unreachable supports; no redraw. No LLM calls and no dynamic-policy effectiveness claim.'})
    write(OUT / 'questions.json', chosen)
    old_text = {d['id']: d for d in load(SOURCE / 'text-catalog.json')}
    old_image = {d['id']: d for d in load(SOURCE / 'image-catalog.json')}
    tids = set(old_text) | {d for q in chosen for d in q['metadata']['text_doc_ids']}
    iids = set(old_image) | {d for q in chosen for d in q['metadata']['image_doc_ids']}
    for d in records(ROOT / 'data/mmqa/MMQA_texts.jsonl.gz'):
        if d['id'] in tids and d['id'] not in old_text:
            old_text[d['id']] = dict(d, library='text', text=d['title'] + '\n' + d['text'], entity_key=entity_key(d['title'], d['url']))
    for d in records(ROOT / 'data/mmqa/MMQA_images.jsonl.gz'):
        if d['id'] in iids: old_image.setdefault(d['id'], d)
    assert set(old_text) == tids and set(old_image) == iids
    write(OUT / 'text-catalog.json', [old_text[k] for k in sorted(old_text)])
    write(OUT / 'image-catalog.json', [old_image[k] for k in sorted(old_image)])
    table_ids = {q['metadata']['table_id'] for q in chosen}
    table_file = ROOT / 'data/mmqa/MMQA_tables.jsonl.gz'
    tables = [t for t in records(table_file) if t['id'] in table_ids]
    assert {t['id'] for t in tables} == table_ids
    write(OUT / 'common-tables.json', tables)
    receipts = load(SOURCE / 'image-receipts.json')['files']; plan = {}; reused = 0
    archive = load(SOURCE / 'zip-index.json'); unavailable = {}
    for did, d in sorted(old_image.items()):
        members = [v for v in archive['entries'].values() if v['filename'].endswith('/' + d['path'])]
        assert len(members) == 1
        if members[0]['size'] == 0:
            unavailable[did] = dict(reason='Official ZIP member is zero bytes', archive_member=members[0],
                affected_question_indices=[q['index'] for q in chosen if did in q['metadata']['image_doc_ids']])
            continue
        if did in receipts:
            assert sha(receipts[did]['path']) == receipts[did]['sha256']
            dest = Path(receipts[did]['path']); reused += 1
        else:
            dest = OUT / 'original-images' / (did + Path(d['path']).suffix)
        plan[did] = {'path': d['path'], 'output_path': str(dest)}
    write(OUT / 'asset-quality.json', dict(unavailable=unavailable, policy='Original empty images excluded equally from every ranking; keep all256 selected questions and all gold labels, never replace with contemporary images.'))
    write(OUT / 'image-download-plan.json', plan)
    shutil.copyfile(SOURCE / 'zip-index.json', OUT / 'zip-index.json')
    names = ['sample-lock.json', 'questions.json', 'text-catalog.json', 'image-catalog.json', 'common-tables.json', 'image-download-plan.json', 'asset-quality.json']
    lock = {'questions': len(chosen), 'text_count': len(tids), 'image_count': len(iids),
        'cached_images': reused, 'new_images': len(plan) - reused, 'unavailable_images': len(unavailable),
        'hashes': {n: sha(OUT / n) for n in names}, 'support_labels_used': False,
        'script_sha256': sha(Path(__file__)), 'upstream_revision': '4dd14328c6d02a4daa357cc6032915a0b14602e3',
        'table_file_sha256': sha(table_file)}
    write(OUT / 'corpus-lock.json', lock)
    print(json.dumps({k: v for k, v in lock.items() if k != 'hashes'}), flush=True)


def fetch():
    import mmqa_fusion_v16 as assets
    assets.OUT = OUT
    assets.fetch_images()


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('action', choices=['prepare', 'fetch'])
    globals()[p.parse_args().action]()
