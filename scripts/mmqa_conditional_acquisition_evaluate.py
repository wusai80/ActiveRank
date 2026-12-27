"""Matched historical checkpoint comparison, plus exact35 neutral regression.

Three fresh acquisition annotations are evaluated at their actual paid inputs.
No old feedback is transplanted onto a new policy's different observation path.
"""
import gzip
import hashlib
import io
import json
import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from activeprobe.need_conditioned_acquisition import plan as new_plan
from activeprobe.need_conditioned_exploration_guarded import plan as old_plan, entity_key, table_keys
from activeprobe.image_redundancy import ImageRedundancy
from activeprobe.text_read_filter import TextScreen

OUT = ROOT / 'outputs/mmqa-conditional-acquisition-pilot3-20261124'
EVAL = OUT / 'evaluation'
SOURCE = ROOT / 'outputs/mmqa-gpt-b30-h36-screened26-20261123'
PREVIOUS = ROOT / 'outputs/mmqa-exploration-v2-guarded-replay35-20261124'
TRANSFER = ROOT / 'outputs/mmqa-locked-filter-transfer10-20261124'
POOL = ROOT / 'outputs/mmqa-scale36-pool-20261122'


def load(p): return json.loads(p.read_text())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def write(name, value): (EVAL / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def main():
    EVAL.mkdir(exist_ok=False)
    cfgpath = ROOT / 'configs/need-conditioned-acquisition-v3.json'
    cfg = load(cfgpath)
    oldcfg = load(ROOT / 'configs/need-conditioned-exploration-v2-guarded.json')
    # No acquisition annotation must reproduce the entire existing35 run.
    snapshots = {}
    previous_plans = {r['qid']: r['result'] for r in load(PREVIOUS / 'plans.json')}
    for row in load(PREVIOUS / 'timelines.json'):
        folder = SOURCE / 'initial' if row['index'] <= 25 or row['index'] == 27 else TRANSFER / 'valid-subset/allocations-b30'
        path = folder / (row['qid'] + '.json')
        a = load(path)
        assert new_plan(a['state'], a['parameters'], row['sources'], cfg) == previous_plans[row['qid']], row['index']
        snapshots[str(path)] = sha(path)
    write('neutral-regression35.json', dict(passed=35, exact_plan_equality=True, without_acquisition_annotations=True))
    protocol = load(OUT / 'protocol.json')
    ranks = load(SOURCE / 'rankings.json')
    tables = load(SOURCE / 'common-tables.json')
    profiles = {r['qid']: r for r in load(ROOT / 'outputs/mmqa-text-filter-audit26-20261124/profiles.json')}
    cats = {s: {r['id']: r for r in load(POOL / (s + '-catalog.json'))} for s in ('text', 'image')}
    receipts = load(POOL / 'image-receipts.json')['files']
    raw = load(POOL / 'image-embeddings.json')
    matrix = np.asarray(raw['image_embeddings'], dtype=np.float64)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    vectors = dict(zip(raw['image_ids'], matrix))
    selections, plans = [], []
    input_files = [cfgpath, Path(__file__), ROOT / 'activeprobe/conditional_acquisition.py',
                   ROOT / 'activeprobe/need_conditioned_acquisition.py', OUT / 'protocol.json']
    for q in protocol['cases']:
        folder = Path(q['workspace'])
        a = load(folder / 'checkpoint.json')
        annotation = load(OUT / 'annotations' / (q['job'] + '.json'))
        input_files += [folder / 'checkpoint.json', folder / 'input.json', OUT / 'annotations' / (q['job'] + '.json')]
        qid = q['qid']
        scope = table_keys(tables[qid])
        timelines = {}
        scores = {r['id']: r['max_need_similarity'] for r in profiles[qid]['scores']}
        protected = {r['id'] for r in profiles[qid]['scores'] if r['protected']}
        for s in ('text', 'image'):
            order = ranks[qid]['text' if s == 'text' else 'image_clip']
            records = [dict(id=('T' if s == 'text' else 'I') + f'{k:02d}', rank=k, doc_id=did,
                title=cats[s][did]['title'], **({'content': cats[s][did]['text']} if s == 'text' else {})) for k, did in enumerate(order[:36], 1)]
            depth = a['state']['observed_prefix_depths'][s]
            first = [r['id'] for r in records[:depth]]
            if s == 'text':
                screen = TextScreen(records, first, scores, protected, near=.95, low=.20)
            else:
                ih = {}
                for r in records:
                    receipt = receipts[r['doc_id']]
                    path = Path(receipt['path'])
                    assert sha(path) == receipt['sha256']
                    with Image.open(path) as im:
                        rgba = ImageOps.exif_transpose(im).convert('RGBA')
                        rgb = Image.alpha_composite(Image.new('RGBA', rgba.size, 'white'), rgba).convert('RGB')
                        stream = io.BytesIO(); rgb.save(stream, format='PNG')
                    ih[r['id']] = hashlib.sha256(stream.getvalue()).hexdigest()
                screen = ImageRedundancy(ih, {r['id']: vectors[r['doc_id']] for r in records}, first, threshold=.85)
            preview = {r['rank']: r for r in a['preview'][s]}
            rows = []
            for r in records:
                if r['rank'] <= depth:
                    decision = dict(action='read')
                else:
                    decision = screen.decide(r['id']) if s == 'text' else screen.classify(r['id'])
                    if decision['action'] == 'read':
                        if s == 'text': screen.paid.append(r['id'])
                        else: screen.add(r['id'])
                v = preview.get(r['rank'], {})
                rows.append(dict(id=r['id'], rank=r['rank'], title=r['title'], doc_id=r['doc_id'], **decision,
                    scope_match=v.get('table_match_count', 0) > 0 or entity_key(r['title']) in scope,
                    question_match=v.get('title_mentioned_in_question', False),
                    cross_source_match=any(ref['source'] != s for ref in v.get('same_title_as_observed', []))))
            timelines[s] = rows
        variants = [('v2_matched_checkpoint', None), ('v3_acquisition', annotation)]
        for method, acquisition in variants:
            result = (old_plan(a['state'], a['parameters'], timelines, oldcfg) if acquisition is None else
                      new_plan(a['state'], a['parameters'], timelines, cfg, acquisition))
            plans.append(dict(index=q['index'], method=method, plan=result))
            selections.append(dict(index=q['index'], qid=qid, method=method,
                observed_paid=a['state']['observed_prefix_depths'], paid_counts=result['paid_counts'], scan_depths=result['scan_depths'],
                selected_doc_ids={s: [r['doc_id'] for r in timelines[s] if r['id'] in result['selected_evidence_ids'][s]] for s in timelines}))
    snapshots.update({str(f): sha(f) for f in input_files})
    write('input-lock.json', snapshots)
    write('selections.json', selections)
    write('plans.json', plans)
    lock = sha(EVAL / 'selections.json')
    write('selection-lock.json', {'selections.json': lock})
    ids = {q['qid'] for q in protocol['cases']}
    with gzip.open(ROOT / 'data/mmqa/MMQA_train.jsonl.gz', 'rt') as f:
        labels = {q['qid']: q for line in f if (q := json.loads(line))['qid'] in ids}
    results = []
    for r in selections:
        by_source = {}
        for s in ('text', 'image'):
            gold = {e['doc_id'] for e in labels[r['qid']]['supporting_context'] if e['doc_part'] == s}
            selected = set(r['selected_doc_ids'][s])
            order = ranks[r['qid']]['text' if s == 'text' else 'image_clip']
            by_source[s] = dict(covered=gold <= selected, hits=len(gold & selected), total=len(gold),
                               missing_ranks=sorted(order.index(d)+1 for d in gold-selected))
        results.append(dict(**r, sources=by_source, covered=all(v['covered'] for v in by_source.values())))
    write('results.json', results)
    summary = {method: dict(n=3, covered=sum(r['covered'] for r in results if r['method'] == method),
               paid=sum(sum(r['paid_counts'].values()) for r in results if r['method'] == method)) for method, _ in variants}
    write('summary.json', dict(comparisons=summary, new_model_calls=3, neutral_regression35=True,
        selected_development_cases=True, fresh_full_dynamic_run=False, final_answer_accuracy_measured=False))
    assert sha(EVAL / 'selections.json') == lock
    for file, h in snapshots.items(): assert sha(Path(file)) == h
    print(json.dumps(summary, indent=2))
    for r in results:
        print(r['index'], r['method'], r['paid_counts'], r['scan_depths'], r['sources'])


if __name__ == '__main__': main()
