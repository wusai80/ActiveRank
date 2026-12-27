"""User-selected 0.20 sensitivity check; preserves the frozen transfer run."""
import gzip
import hashlib
import json
import sys
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from activeprobe.text_read_filter import fill_text

SOURCE = ROOT / 'outputs/mmqa-locked-filter-transfer10-20261124'
OUT = ROOT / 'outputs/mmqa-filter-transfer-posthoc020-20261124'


def load(path):
    return json.loads(path.read_text())


def write(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def main():
    OUT.mkdir(exist_ok=False)
    files = [SOURCE / 'valid-subset' / n for n in ('profiles.json', 'selections.json', 'summary.json')]
    files += [SOURCE / 'rankings.json', ROOT / 'outputs/mmqa-scale36-pool-20261122/text-catalog.json',
              ROOT / 'activeprobe/text_read_filter.py', Path(__file__)]
    hashes = {str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    write('protocol.json', dict(text_low=.20, text_near=.95, image_similarity=.995,
          budget=30, horizon=36, posthoc=True, independent_validation=False,
          new_llm_calls=0, initial_failed_questions=[32], assigned_questions=10,
          input_hashes=hashes, source=str(SOURCE),
          policy='Reuse frozen initial quotas, scores, protections and image selections. No new dynamic allocation.'))
    profiles = {r['qid']: r for r in load(files[0])}
    original = load(files[1])
    ranks = load(SOURCE / 'rankings.json')
    catalog = {r['id']: r for r in load(ROOT / 'outputs/mmqa-scale36-pool-20261122/text-catalog.json')}
    selections = []
    for previous in original:
        if previous['policy'] != 'primary_0.30':
            continue
        qid, arm = previous['qid'], previous['arm']
        baseline = next(r for r in original if r['qid'] == qid and r['arm'] == arm and r['policy'] == 'unfiltered')
        quota = baseline['paid_counts']['text']
        profile = profiles[qid]
        records = [dict(id=f'T{k:02d}', rank=k, doc_id=did, title=catalog[did]['title'], content=catalog[did]['text'])
                   for k, did in enumerate(ranks[qid]['text'][:36], 1)]
        scores = {r['id']: max(r['per_need'].values()) for r in profile['scores']}
        protected = {r['id'] for r in profile['scores'] if r['protected']}
        assert fill_text(records, 2, quota, scores, protected, near=.95, low=.30) == previous['text_selection']
        text = fill_text(records, 2, quota, scores, protected, near=.95, low=.20)
        row = deepcopy(previous)
        row.update(policy='posthoc_0.20', text_selection=text)
        row['selected_doc_ids']['text'] = [ranks[qid]['text'][int(e[1:])-1] for e in text['evidence_ids']]
        row['paid_counts']['text'] = text['paid_count']
        assert sum(row['paid_counts'].values()) <= 30
        assert row['selected_doc_ids']['text'][:2] == ranks[qid]['text'][:2]
        selections.extend([baseline, row])
    write('selections.json', selections)
    lock = hashlib.sha256((OUT / 'selections.json').read_bytes()).hexdigest()
    write('selection-lock.json', {'selections.json': lock})
    with gzip.open(ROOT / 'data/mmqa/MMQA_train.jsonl.gz', 'rt') as stream:
        labels = {q['qid']: q for line in stream if (q := json.loads(line))['qid'] in profiles}
    results = []
    for r in selections:
        sources = {}
        for source in ('text', 'image'):
            gold = {e['doc_id'] for e in labels[r['qid']]['supporting_context'] if e['doc_part'] == source}
            picked = set(r['selected_doc_ids'][source])
            order = ranks[r['qid']]['text' if source == 'text' else 'image_clip']
            part = r[source + '_selection']
            decisions = part['decisions'] if part else []
            sources[source] = dict(hits=len(gold & picked), total=len(gold), covered=gold <= picked,
                skips=sum(d['action'] != 'read' for d in decisions),
                discarded_support=[d for d in decisions if d['action'] in ('near_discard', 'low_match_discard') and order[d['rank']-1] in gold])
        results.append(dict(index=r['index'], arm=r['arm'], policy=r['policy'],
                            covered=all(s['covered'] for s in sources.values()),
                            paid=sum(r['paid_counts'].values()), sources=sources))
    summary = {}
    for arm, policy in sorted({(r['arm'], r['policy']) for r in results}):
        rows = [r for r in results if (r['arm'], r['policy']) == (arm, policy)]
        baseline = {r['index']: r['covered'] for r in results if r['arm'] == arm and r['policy'] == 'unfiltered'}
        summary[arm + '/' + policy] = dict(n=len(rows), covered=sum(r['covered'] for r in rows),
            paid=sum(r['paid'] for r in rows),
            wins=[r['index'] for r in rows if r['covered'] and not baseline[r['index']]],
            losses=[r['index'] for r in rows if not r['covered'] and baseline[r['index']]],
            sources={s: dict(hits=sum(r['sources'][s]['hits'] for r in rows),
                total=sum(r['sources'][s]['total'] for r in rows), skips=sum(r['sources'][s]['skips'] for r in rows),
                support_discard_questions=[r['index'] for r in rows if r['sources'][s]['discarded_support']]) for s in ('text', 'image')})
    assert hashlib.sha256((OUT / 'selections.json').read_bytes()).hexdigest() == lock
    for f, h in hashes.items():
        assert hashlib.sha256(Path(f).read_bytes()).hexdigest() == h
    write('results.json', results)
    write('summary.json', summary)
    write('audit.json', dict(prior_030_reproduced=True, input_hashes_unchanged=True,
          new_llm_calls=0, posthoc=True, fresh_dynamic_run=False, final_answer_accuracy_measured=False))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
