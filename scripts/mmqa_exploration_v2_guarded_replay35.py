"""Paired replay of frozen LLM initial states; all 35 valid questions retained.

Selections are written and hashed before label grading. All cases were exposed
previously, so this is development replay, not independent validation.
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
from activeprobe.need_conditioned_exploration_guarded import plan, entity_key, table_keys
from activeprobe.image_redundancy import ImageRedundancy
from activeprobe.text_read_filter import TextScreen

OUT = ROOT / 'outputs/mmqa-exploration-v2-guarded-replay35-20261124'
POOL = ROOT / 'outputs/mmqa-scale36-pool-20261122'
OLD = ROOT / 'outputs/mmqa-filter-threshold-sweep26-20261124'
TRANSFER = ROOT / 'outputs/mmqa-locked-filter-transfer10-20261124'
CALIBRATION = ROOT / 'outputs/mmqa-gpt-b30-h36-screened26-20261123'


def load(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write(name, obj):
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')


def main():
    OUT.mkdir(exist_ok=False)
    cfgpath = ROOT / 'configs/need-conditioned-exploration-v2-guarded.json'
    cfg = load(cfgpath)
    files = [cfgpath, Path(__file__), ROOT / 'activeprobe/need_conditioned_exploration_guarded.py',
             ROOT / 'activeprobe/image_redundancy.py', ROOT / 'activeprobe/text_read_filter.py',
             POOL / 'image-embeddings.json', POOL / 'image-receipts.json']
    files += [POOL / (s + '-catalog.json') for s in ('text', 'image')]
    cats = {s: {r['id']: r for r in load(POOL / (s + '-catalog.json'))} for s in ('text', 'image')}
    receipts = load(POOL / 'image-receipts.json')['files']
    raw = load(POOL / 'image-embeddings.json')
    matrix = np.asarray(raw['image_embeddings'], dtype=np.float64)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    vectors = dict(zip(raw['image_ids'], matrix))
    items = []
    partsfile = OLD / 'part-selections.json'
    transferfile = ROOT / 'outputs/mmqa-filter-transfer-posthoc020-085-20261124/selections.json'
    files += [partsfile, transferfile]
    parts = load(partsfile)
    for key, part in parts.items():
        if not key.endswith('/frozen_initial/text/low_0.2'):
            continue
        i = part['index']
        items.append(dict(index=i, qid=part['qid'], question=part['question'], group='calibration26', folder=CALIBRATION,
            parts={'text': part, 'image': parts[f'{i}/frozen_initial/image/sim_0.85']}))
    for r in load(transferfile):
        if r['arm'] == 'frozen_initial' and r['policy'] == 'text020_image085':
            items.append(dict(index=r['index'], qid=r['qid'], question=r['question'], group='transfer9', folder=TRANSFER,
                parts={s: dict(r[s + '_selection'], selected_doc_ids=r['selected_doc_ids'][s]) for s in ('text', 'image')}))
    assert len(items) == 35 and len({r['qid'] for r in items}) == 35
    profiles = {}
    for folder, file in [(CALIBRATION, ROOT / 'outputs/mmqa-text-filter-audit26-20261124/profiles.json'),
                         (TRANSFER, TRANSFER / 'valid-subset/profiles.json')]:
        files += [file, folder / 'rankings.json', folder / 'common-tables.json']
        profiles.update({r['qid']: r for r in load(file)})
    rankmap = {f: load(f / 'rankings.json') for f in (CALIBRATION, TRANSFER)}
    tables = {f: load(f / 'common-tables.json') for f in (CALIBRATION, TRANSFER)}
    for item in items:
        f = item['folder'] / ('initial' if item['group'] == 'calibration26' else 'valid-subset/allocations-b30') / (item['qid'] + '.json')
        files.append(f)
        item['allocation'] = load(f)
    hashes = {str(f): sha(f) for f in files}
    write('protocol.json', dict(config=cfg, input_hashes=hashes, assigned_questions=36, valid_questions=35,
        initial_failure_indices=[32], new_llm_calls=0, new_encoder_calls=0, all_cases_previously_exposed=True,
        independent_validation=False, fresh_dynamic_feedback=False, final_answer_accuracy_measured=False,
        selection='All valid initial states, no replacement or case exclusion. Existing LLM needs/affinities unchanged.',
        comparison='Old frozen source quotas plus text.20/image.85 versus new need-conditioned plan with the same filters.'))

    @lru_cache(None)
    def canonical(did):
        receipt = receipts[did]
        path = Path(receipt['path'])
        assert sha(path) == receipt['sha256']
        with Image.open(path) as im:
            rgba = ImageOps.exif_transpose(im).convert('RGBA')
            rgb = Image.alpha_composite(Image.new('RGBA', rgba.size, 'white'), rgba).convert('RGB')
            stream = io.BytesIO()
            rgb.save(stream, format='PNG')
        return hashlib.sha256(stream.getvalue()).hexdigest()

    selections, plans, timeline_log = [], [], []
    for item in sorted(items, key=lambda r: r['index']):
        a, qid, folder = item['allocation'], item['qid'], item['folder']
        ranks = rankmap[folder][qid]
        table_scope = table_keys(tables[folder][qid])
        timelines = {}
        profile = profiles[qid]['scores']
        scores = {r['id']: r['max_need_similarity'] if 'max_need_similarity' in r else max(r['per_need'].values()) for r in profile}
        protected = {r['id'] for r in profile if r['protected']}
        for s in ('text', 'image'):
            order = ranks['text' if s == 'text' else 'image_clip']
            records = [dict(id=('T' if s == 'text' else 'I') + f'{k:02d}', rank=k, doc_id=did,
                            title=cats[s][did]['title'], **({'content': cats[s][did]['text']} if s == 'text' else {}))
                       for k, did in enumerate(order[:36], 1)]
            n = a['state']['observed_prefix_depths'][s]
            first = [r['id'] for r in records[:n]]
            if s == 'text':
                screen = TextScreen(records, first, scores, protected, near=cfg['text_near'], low=cfg['text_low'])
            else:
                screen = ImageRedundancy({r['id']: canonical(r['doc_id']) for r in records},
                    {r['id']: vectors[r['doc_id']] for r in records}, first, threshold=cfg['image_similarity'])
            preview = {r['rank']: r for r in a['preview'][s]}
            rows = []
            for r in records:
                if r['rank'] <= n:
                    d = dict(action='read')
                else:
                    d = screen.decide(r['id']) if s == 'text' else screen.classify(r['id'])
                    if d['action'] == 'read':
                        if s == 'text':
                            screen.paid.append(r['id'])
                        else:
                            screen.add(r['id'])
                v = preview.get(r['rank'], {})
                rows.append(dict(id=r['id'], rank=r['rank'], doc_id=r['doc_id'], title=r['title'], **d,
                    scope_match=v.get('table_match_count', 0) > 0 or entity_key(r['title']) in table_scope,
                    question_match=v.get('title_mentioned_in_question', False),
                    cross_source_match=any(ref['source'] != s for ref in v.get('same_title_as_observed', []))))
            timelines[s] = rows
            oldpart = item['parts'][s]
            baseline = [r for r in rows[:oldpart['scanned_depth']] if r['action'] in ('read', 'exact_alias')]
            assert [r['doc_id'] for r in baseline] == oldpart['selected_doc_ids'], (item['index'], s)
            assert sum(r['action'] == 'read' for r in rows[:oldpart['scanned_depth']]) == oldpart['paid_count']
        result = plan(a['state'], a['parameters'], timelines, cfg)
        plans.append(dict(index=item['index'], qid=qid, result=result))
        timeline_log.append(dict(index=item['index'], qid=qid, sources=timelines))
        common = dict(index=item['index'], qid=qid, group=item['group'])
        selections.append(dict(**common, method='baseline', paid_counts={s: p['paid_count'] for s, p in item['parts'].items()},
            scan_depths={s: p['scanned_depth'] for s, p in item['parts'].items()},
            selected_doc_ids={s: p['selected_doc_ids'] for s, p in item['parts'].items()}))
        selections.append(dict(**common, method='exploration_v2_guarded', paid_counts=result['paid_counts'], scan_depths=result['scan_depths'],
            selected_doc_ids={s: [r['doc_id'] for r in timelines[s] if r['id'] in result['selected_evidence_ids'][s]] for s in timelines}))
    write('selections.json', selections)
    write('plans.json', plans)
    write('timelines.json', timeline_log)
    lock = {f: sha(OUT / f) for f in ('selections.json', 'plans.json', 'timelines.json')}
    write('selection-lock.json', lock)
    ids = {r['qid'] for r in items}
    with gzip.open(ROOT / 'data/mmqa/MMQA_train.jsonl.gz', 'rt') as stream:
        labels = {q['qid']: q for line in stream if (q := json.loads(line))['qid'] in ids}
    results = []
    for r in selections:
        gold = {s: {e['doc_id'] for e in labels[r['qid']]['supporting_context'] if e['doc_part'] == s} for s in ('text', 'image')}
        source_result = {s: dict(hits=len(gold[s] & set(r['selected_doc_ids'][s])), total=len(gold[s]),
                                covered=gold[s] <= set(r['selected_doc_ids'][s])) for s in gold}
        results.append(dict(**r, covered=all(v['covered'] for v in source_result.values()), sources=source_result))
    summary = {}
    baselines = {r['qid']: r for r in results if r['method'] == 'baseline'}
    for group in ('all35', 'calibration26', 'transfer9'):
        for method in ('baseline', 'exploration_v2_guarded'):
            rows = [r for r in results if r['method'] == method and (group == 'all35' or r['group'] == group)]
            summary[group + '/' + method] = dict(n=len(rows), covered=sum(r['covered'] for r in rows),
                paid=sum(sum(r['paid_counts'].values()) for r in rows),
                wins=[r['index'] for r in rows if r['covered'] and not baselines[r['qid']]['covered']],
                losses=[r['index'] for r in rows if not r['covered'] and baselines[r['qid']]['covered']],
                sources={s: dict(hits=sum(r['sources'][s]['hits'] for r in rows), total=sum(r['sources'][s]['total'] for r in rows)) for s in ('text', 'image')})
    write('results.json', results)
    write('summary.json', summary)
    for f, h in hashes.items():
        assert sha(Path(f)) == h
    for f, h in lock.items():
        assert sha(OUT / f) == h
    write('audit.json', dict(baseline_filters_reproduced=True, frozen_inputs_unchanged=True,
        selections_frozen_before_grading=True, config_reselected=False, new_llm_calls=0,
        fresh_dynamic_feedback=False, all_previously_exposed=True, final_answer_accuracy_measured=False))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
