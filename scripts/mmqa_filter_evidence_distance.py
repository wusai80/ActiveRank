"""Post-hoc support distances under text .20/image .85, through horizon 36.

Labels identify diagnostic targets only. This is not an online allocation rule.
"""
import gzip
import hashlib
import io
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from activeprobe.image_redundancy import ImageRedundancy
from activeprobe.text_read_filter import TextScreen

OUT = ROOT / 'outputs/mmqa-filter-transfer-posthoc020-085-20261124'
POOL = ROOT / 'outputs/mmqa-scale36-pool-20261122'


def load(path):
    return json.loads(path.read_text())


def main():
    cats = {s: {r['id']: r for r in load(POOL / (s + '-catalog.json'))} for s in ('text', 'image')}
    receipts = load(POOL / 'image-receipts.json')['files']
    raw = load(POOL / 'image-embeddings.json')
    matrix = np.asarray(raw['image_embeddings'], dtype=np.float64)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    vectors = dict(zip(raw['image_ids'], matrix))

    @lru_cache(None)
    def canonical(did):
        receipt = receipts[did]
        path = Path(receipt['path'])
        assert hashlib.sha256(path.read_bytes()).hexdigest() == receipt['sha256']
        with Image.open(path) as im:
            rgba = ImageOps.exif_transpose(im).convert('RGBA')
            rgb = Image.alpha_composite(Image.new('RGBA', rgba.size, 'white'), rgba).convert('RGB')
            stream = io.BytesIO()
            rgb.save(stream, format='PNG')
        return hashlib.sha256(stream.getvalue()).hexdigest()

    old = ROOT / 'outputs/mmqa-filter-threshold-sweep26-20261124'
    parts = load(old / 'part-selections.json')
    items = []
    oldrows = [r for r in load(old / 'results.json') if r.get('kind') == 'joint'
               and r['arm'] == 'frozen_initial' and r.get('text_low') == .2 and r.get('image_similarity') == .85]
    for r in oldrows:
        items.append(dict(batch='calibration26', index=r['index'], qid=r['qid'], question=r['question'],
            parts={s: parts[r[s + '_part']] for s in ('text', 'image')}))
    for r in load(OUT / 'selections.json'):
        if r['arm'] == 'frozen_initial' and r['policy'] == 'text020_image085':
            items.append(dict(batch='transfer9', index=r['index'], qid=r['qid'], question=r['question'],
                parts={s: dict(r[s + '_selection'], selected_doc_ids=r['selected_doc_ids'][s]) for s in ('text', 'image')}))
    rank_files = {
        'calibration26': ROOT / 'outputs/mmqa-gpt-b30-h36-screened26-20261123/rankings.json',
        'transfer9': ROOT / 'outputs/mmqa-locked-filter-transfer10-20261124/rankings.json'}
    profile_files = {
        'calibration26': ROOT / 'outputs/mmqa-text-filter-audit26-20261124/profiles.json',
        'transfer9': ROOT / 'outputs/mmqa-locked-filter-transfer10-20261124/valid-subset/profiles.json'}
    ranks = {b: load(p) for b, p in rank_files.items()}
    profiles = {b: {r['qid']: r for r in load(p)} for b, p in profile_files.items()}
    ids = {r['qid'] for r in items}
    with gzip.open(ROOT / 'data/mmqa/MMQA_train.jsonl.gz', 'rt') as stream:
        labels = {q['qid']: q for line in stream if (q := json.loads(line))['qid'] in ids}
    results = []
    for row in items:
        qid, batch = row['qid'], row['batch']
        gold = {s: {e['doc_id'] for e in labels[qid]['supporting_context'] if e['doc_part'] == s} for s in ('text', 'image')}
        if all(gold[s] <= set(row['parts'][s]['selected_doc_ids']) for s in gold):
            continue
        out = dict(batch=batch, index=row['index'], qid=qid, question=row['question'], sources={})
        for s in gold:
            order = ranks[batch][qid]['text' if s == 'text' else 'image_clip']
            records = [dict(id=('T' if s == 'text' else 'I') + f'{k:02d}', rank=k, doc_id=did,
                            title=cats[s][did]['title'], **({'content': cats[s][did]['text']} if s == 'text' else {}))
                       for k, did in enumerate(order[:36], 1)]
            first = [r['id'] for r in records[:2]]
            if s == 'text':
                profile = profiles[batch][qid]['scores']
                scores = {r['id']: r['max_need_similarity'] if 'max_need_similarity' in r else max(r['per_need'].values()) for r in profile}
                screen = TextScreen(records, first, scores, {r['id'] for r in profile if r['protected']}, near=.95, low=.20)
            else:
                screen = ImageRedundancy({r['id']: canonical(r['doc_id']) for r in records},
                    {r['id']: vectors[r['doc_id']] for r in records}, first, threshold=.85)
            paid = 2
            trace = {k: dict(action='already_read', cumulative_paid=k, retained=True) for k in (1, 2)}
            for r in records[2:]:
                d = screen.decide(r['id']) if s == 'text' else screen.classify(r['id'])
                if d['action'] == 'read':
                    paid += 1
                    if s == 'text':
                        screen.paid.append(r['id'])
                    else:
                        screen.add(r['id'])
                trace[r['rank']] = dict(**d, cumulative_paid=paid, retained=d['action'] in ('read', 'exact_alias'))
            part = row['parts'][s]
            current = part['paid_count']
            depth = part['scanned_depth']
            assert trace[depth]['cumulative_paid'] == current
            support_ranks = sorted(order.index(d) + 1 for d in gold[s])
            missing = []
            for did in sorted(gold[s] - set(part['selected_doc_ids']), key=order.index):
                rank = order.index(did) + 1
                t = trace.get(rank)
                missing.append(dict(rank=rank, title=cats[s][did]['title'], raw_distance=rank-depth,
                    within_horizon=rank <= 36, additional_paid=(max(0, t['cumulative_paid']-current) if t and t['retained'] else None),
                    filter_action=t['action'] if t else 'outside_scored_horizon'))
            reachable = all(k in trace and trace[k]['retained'] for k in support_ranks)
            out['sources'][s] = dict(paid=current, scan_depth=depth, support_ranks=support_ranks, missing=missing,
                diagnostic_minimum_paid=(max([2] + [trace[k]['cumulative_paid'] for k in support_ranks]) if reachable else None))
        costs = [v['diagnostic_minimum_paid'] for v in out['sources'].values()]
        out['oracle_total_paid_within_h36'] = sum(costs) if all(c is not None for c in costs) else None
        results.append(out)
    (OUT / 'evidence-distance.json').write_text(json.dumps(dict(text_low=.20, image_similarity=.85,
        horizon=36, label_aware_diagnostic=True, new_llm_calls=0,
        note='Beyond rank36 only raw distance is known; no extrapolated skip rate. Oracle totals allow source reallocation and do not establish online feasibility.',
        questions=results), ensure_ascii=False, indent=2) + '\n')
    for r in results:
        print(json.dumps(r, ensure_ascii=False))


if __name__ == '__main__':
    main()
