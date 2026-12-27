"""Post-hoc image threshold comparison with cached 0.20 text selections."""
import gzip
import hashlib
import json
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from activeprobe.image_redundancy import fill_image_quota

SOURCE = ROOT / 'outputs/mmqa-locked-filter-transfer10-20261124'
TEXT = ROOT / 'outputs/mmqa-filter-transfer-posthoc020-20261124'
POOL = ROOT / 'outputs/mmqa-scale36-pool-20261122'
OUT = ROOT / 'outputs/mmqa-filter-transfer-posthoc020-085-20261124'


def load(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(name, data):
    (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')


def main():
    OUT.mkdir(exist_ok=False)
    files = [TEXT / 'selections.json', SOURCE / 'rankings.json', POOL / 'image-embeddings.json',
             POOL / 'image-catalog.json', ROOT / 'activeprobe/image_redundancy.py', Path(__file__)]
    hashes = {str(f): sha(f) for f in files}
    write('protocol.json', dict(text_low=.20, text_near=.95, image_similarity=.85,
          budget=30, horizon=36, new_llm_calls=0, posthoc=True, independent_validation=False,
          assigned_questions=10, failed_initial_questions=[32], input_hashes=hashes))
    ranks = load(SOURCE / 'rankings.json')
    catalog = {r['id']: r for r in load(POOL / 'image-catalog.json')}
    raw = load(POOL / 'image-embeddings.json')
    matrix = np.asarray(raw['image_embeddings'], dtype=np.float64)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    vectors = dict(zip(raw['image_ids'], matrix))
    selections = []
    for old in load(TEXT / 'selections.json'):
        if old['policy'] != 'posthoc_0.20':
            continue
        order = ranks[old['qid']]['image_clip']
        records = [dict(id=f'I{k:02d}', rank=k, doc_id=did, title=catalog[did]['title'])
                   for k, did in enumerate(order[:36], 1)]
        ih, iv = {}, {}
        for r in records:
            path = SOURCE / 'canonical-images' / (r['doc_id'] + '.png')
            hashes[str(path)] = ih[r['id']] = sha(path)
            iv[r['id']] = vectors[r['doc_id']]
        quota = old['paid_counts']['image']
        assert fill_image_quota(records, ih, iv, 2, quota, threshold=.995) == old['image_selection']
        before = deepcopy(old)
        before['policy'] = 'text020_image0995'
        selections.append(before)
        row = deepcopy(old)
        image = fill_image_quota(records, ih, iv, 2, quota, threshold=.85)
        row.update(policy='text020_image085', image_selection=image)
        row['paid_counts']['image'] = image['paid_count']
        row['selected_doc_ids']['image'] = [order[int(e[1:])-1] for e in image['evidence_ids']]
        assert sum(row['paid_counts'].values()) <= 30
        assert row['selected_doc_ids']['image'][:2] == order[:2]
        selections.append(row)
    write('input-lock.json', hashes)
    write('selections.json', selections)
    lock = sha(OUT / 'selections.json')
    write('selection-lock.json', {'selections.json': lock})
    ids = {r['qid'] for r in selections}
    with gzip.open(ROOT / 'data/mmqa/MMQA_train.jsonl.gz', 'rt') as stream:
        labels = {q['qid']: q for line in stream if (q := json.loads(line))['qid'] in ids}
    results = []
    for r in selections:
        sources = {}
        for source in ('text', 'image'):
            gold = {e['doc_id'] for e in labels[r['qid']]['supporting_context'] if e['doc_part'] == source}
            picked = set(r['selected_doc_ids'][source])
            order = ranks[r['qid']]['text' if source == 'text' else 'image_clip']
            decisions = r[source + '_selection']['decisions']
            sources[source] = dict(hits=len(gold & picked), total=len(gold), covered=gold <= picked,
                skips=sum(d['action'] != 'read' for d in decisions),
                discarded_support=[d for d in decisions if d['action'] in ('near_discard', 'low_match_discard') and order[d['rank']-1] in gold])
        results.append(dict(index=r['index'], arm=r['arm'], policy=r['policy'],
                            covered=all(s['covered'] for s in sources.values()),
                            paid=sum(r['paid_counts'].values()), sources=sources))
    summary = {}
    for arm, policy in sorted({(r['arm'], r['policy']) for r in results}):
        rows = [r for r in results if (r['arm'], r['policy']) == (arm, policy)]
        baseline = {r['index']: r['covered'] for r in results if r['arm'] == arm and r['policy'] == 'text020_image0995'}
        summary[arm + '/' + policy] = dict(n=len(rows), covered=sum(r['covered'] for r in rows),
            paid=sum(r['paid'] for r in rows),
            wins=[r['index'] for r in rows if r['covered'] and not baseline[r['index']]],
            losses=[r['index'] for r in rows if not r['covered'] and baseline[r['index']]],
            sources={s: dict(hits=sum(r['sources'][s]['hits'] for r in rows),
                total=sum(r['sources'][s]['total'] for r in rows), skips=sum(r['sources'][s]['skips'] for r in rows),
                support_discard_questions=[r['index'] for r in rows if r['sources'][s]['discarded_support']]) for s in ('text', 'image')})
    assert sha(OUT / 'selections.json') == lock
    for f, digest in hashes.items():
        assert sha(Path(f)) == digest
    write('results.json', results)
    write('summary.json', summary)
    historical = load(ROOT / 'outputs/mmqa-filter-threshold-sweep26-20261124/summary.json')
    write('historical26-comparison.json', {k: v for k, v in historical.items()
          if k.endswith('/joint/0.2/0.995') or k.endswith('/joint/0.2/0.85')})
    write('audit.json', dict(prior_0995_reproduced=True, input_hashes_unchanged=True,
          new_llm_calls=0, fresh_dynamic_run=False, final_answer_accuracy_measured=False, posthoc=True))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
