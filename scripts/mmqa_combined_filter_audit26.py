"""Combine frozen text and image selections under identical fixed source quotas.

Only initial-state and uniform arms can be combined independently. Archived
dynamic branches are deliberately excluded because their histories can differ.
"""
import gzip
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import mmqa_single_grok_scale36 as engine

SOURCE = ROOT / 'outputs/mmqa-gpt-b30-h36-screened26-20261123'
TEXT = ROOT / 'outputs/mmqa-text-filter-audit26-20261124'
IMAGE = ROOT / 'outputs/mmqa-image-redundancy-audit26-20261124'
OUT = ROOT / 'outputs/mmqa-combined-filter-audit26-20261124'
load, write, sha, tree = engine.load, engine.write, engine.sha, engine.tree
ARMS = ('frozen_initial', 'uniform_15_15')


def main():
    OUT.mkdir(exist_ok=False)
    for base in (TEXT, IMAGE):
        for name, digest in load(base / 'selection-lock.json').items():
            assert sha(base / name) == digest
    text = [r for r in load(TEXT / 'selections.json') if r['arm'] in ARMS]
    images = [r for r in load(IMAGE / 'selections.json') if r['arm'] in ARMS]
    tkeys = {(r['qid'], r['arm'], r['policy']) for r in text}
    ikeys = {(r['qid'], r['arm'], r['policy']) for r in images}
    assert len(tkeys) == len(text) and len(ikeys) == len(images)
    pins = [Path(__file__), TEXT / 'selections.json', TEXT / 'protocol.json',
            IMAGE / 'selections.json', IMAGE / 'protocol.json', SOURCE / 'rankings.json']
    hashes = {str(p): sha(p) for p in pins}
    write(OUT / 'protocol.json', dict(budget=30, horizon=36, new_llm_calls=0,
        input_hashes=hashes, arms=list(ARMS),
        operation='Cartesian combination of previously frozen text/image filtering policies with identical question, source quotas and initial2+2 state. No threshold optimization or reranking.',
        alias_semantics='Credit exact payload aliases only when original source title/ID is retained. Approximate similarity and low-match discards never count as evidence.',
        limitation='Independent filtering only. No cross-source transfer of unfilled slots, no replay of incompatible dynamic histories, no fresh dynamic LLM run or final answering. Same26 exposed questions.'))
    selections = []
    for t in text:
        for i in images:
            if (i['qid'], i['arm']) != (t['qid'], t['arm']):
                continue
            assert t['question'] == i['question'] and t['requested_quotas'] == i['requested_quotas']
            paid = dict(text=t['paid_counts']['text'], image=i['paid_counts']['image'])
            assert sum(paid.values()) <= 30
            ts, ims = t['text_selection'], i['image_selection']
            assert ts['paid_ids'][:2] == ['T01', 'T02'] and ims['paid_ids'][:2] == ['I01', 'I02']
            for s, part in [('text', ts), ('image', ims)]:
                assert len(part['paid_ids']) == len(set(part['paid_ids'])) == paid[s]
                assert set(part['paid_ids']) <= set(part['evidence_ids'])
                assert set(a['id'] for a in part['aliases']) == set(part['evidence_ids']) - set(part['paid_ids'])
                assert all(a['representative'] in part['paid_ids'] for a in part['aliases'])
            selections.append(dict(index=t['index'], qid=t['qid'], question=t['question'], arm=t['arm'],
                text_policy=t['policy'], image_policy=i['policy'], requested_quotas=t['requested_quotas'],
                paid_counts=paid, text_selection=ts, image_selection=ims,
                selected_doc_ids=dict(text=t['selected_doc_ids']['text'], image=i['selected_doc_ids']['image'])))
    assert len(selections) == 26 * 2 * 6 * 3
    write(OUT / 'selections.json', selections)
    write(OUT / 'selection-lock.json', tree(OUT))

    ids = {r['qid'] for r in selections}
    with gzip.open(ROOT / 'data/mmqa/MMQA_train.jsonl.gz', 'rt') as f:
        labels = {q['qid']: q for line in f if (q := json.loads(line))['qid'] in ids}
    ranks = load(SOURCE / 'rankings.json')
    baseline_rows = load(SOURCE / 'evaluation/results.json')
    baseline = {(r['qid'], r['arm']): r for r in baseline_rows}
    results = []
    for r in selections:
        support = {s: {x['doc_id'] for x in labels[r['qid']]['supporting_context'] if x['doc_part'] == s}
                   for s in ('text', 'image')}
        missing = {s: sorted(support[s] - set(r['selected_doc_ids'][s])) for s in support}
        skipped, lost = {}, {}
        for s in support:
            part = r[s + '_selection']
            skipped[s] = sum(d['action'] != 'read' for d in part['decisions'])
            order = ranks[r['qid']]['image_clip' if s == 'image' else 'text']
            lost[s] = [d['rank'] for d in part['decisions']
                       if d['action'] in ('near_discard', 'low_match_discard')
                       and order[d['rank'] - 1] in support[s]]
        b = baseline[r['qid'], r['arm']]
        results.append(dict(index=r['index'], qid=r['qid'], arm=r['arm'],
            text_policy=r['text_policy'], image_policy=r['image_policy'],
            covered=not any(missing.values()), missing=missing, baseline_covered=b['covered'],
            paid_counts=r['paid_counts'], skipped=skipped, discarded_support_ranks=lost,
            scanned_depths={s: r[s + '_selection']['scanned_depth'] for s in support}))
    summaries = {}
    groups = sorted({(r['arm'], r['text_policy'], r['image_policy']) for r in results})
    for arm, tp, ip in groups:
        part = [r for r in results if (r['arm'], r['text_policy'], r['image_policy']) == (arm, tp, ip)]
        summaries['/'.join((arm, tp, ip))] = dict(n=len(part), covered=sum(r['covered'] for r in part),
            paid_records=sum(sum(r['paid_counts'].values()) for r in part),
            skipped_text=sum(r['skipped']['text'] for r in part), skipped_image=sum(r['skipped']['image'] for r in part),
            wins=[r['index'] for r in part if r['covered'] and not r['baseline_covered']],
            losses=[r['index'] for r in part if not r['covered'] and r['baseline_covered']],
            discarded_support_questions=[r['index'] for r in part if any(r['discarded_support_ranks'].values())])
    write(OUT / 'results.json', results); write(OUT / 'summary.json', summaries)
    assert all(sha(Path(f)) == digest for f, digest in hashes.items())
    for f, digest in load(OUT / 'selection-lock.json').items():
        assert sha(OUT / f) == digest
    write(OUT / 'audit.json', dict(new_llm_calls=0, new_encoder_calls=0,
        selection_rows=len(selections), input_and_selection_hashes_unchanged=True,
        budget_initial_read_and_alias_integrity=True, source_quota_transfer=False,
        dynamic_histories_recombined=False, final_answer_accuracy_measured=False))
    shown = {k: v for k, v in summaries.items() if k.startswith('frozen_initial/')
             and k.split('/')[1] in ('exact_only', 'near_0.95_low_0.15', 'near_0.95_low_0.25')}
    print(json.dumps(shown, indent=2), flush=True)


if __name__ == '__main__': main()
