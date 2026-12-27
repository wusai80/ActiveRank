"""Re-rank the original100 on the frozen300 corpus; audit exact request reuse.

No support labels, answers, or model calls. Never modify either existing run.
"""
import argparse
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, '/private/tmp/activerank-wide-eval-deps-20261124')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
from mmqa_gpt_native_transport import sha, write

OLD = ROOT / 'outputs/mmqa-validation100-pool-20261127'
RUN = ROOT / 'outputs/mmqa-validation100-run-20261127'
NEW = ROOT / 'outputs/mmqa-validation300-pool-20261130'
OUT = ROOT / 'outputs/mmqa-old100-common400-pool-20261130'
load = lambda p: json.loads(p.read_text())


def prepare():
    assert not OUT.exists()
    for parent in (OLD, NEW):
        for name, h in load(parent / 'corpus-lock.json')['hashes'].items():
            assert sha(parent / name) == h
    OUT.mkdir()
    for name in ('questions.json', 'inference-questions.json', 'common-tables.json', 'sample-lock.json'):
        shutil.copyfile(OLD / name, OUT / name)
    shared = ('text-catalog.json', 'image-catalog.json', 'image-receipts.json', 'asset-quality.json',
              'image-download-plan.json', 'zip-index.json')
    for name in shared:
        (OUT / name).symlink_to(NEW / name)
    names = ['questions.json', 'inference-questions.json', 'common-tables.json', 'sample-lock.json', *shared]
    original_lock = load(NEW / 'corpus-lock.json')
    write(OUT / 'corpus-lock.json', dict(questions=100,
        text_count=original_lock['text_count'], image_count=original_lock['image_count'],
        hashes={n: sha(OUT / n) for n in names}, support_labels_used=False,
        shared_corpus=str(NEW), qualification='Original100 re-evaluated against the frozen300 corpus; not100 fresh questions.'))
    write(OUT / 'preparation-lock.json', dict(hashes={n: sha(OUT / n) for n in names}))
    write(OUT / 'protocol.json', dict(questions=100, budget=30, horizon=36,
        purpose='Common-corpus reconciliation only; no method or prompt changes, no answer generation.',
        original_run=str(RUN), shared_corpus=str(NEW), labels_used=False))
    print('Common corpus assembled for original100.', flush=True)


def rank():
    # Same original-query BM25/CLIP implementation, including its cache replay check.
    import rank_mmqa_validation300 as ranking
    ranking.OUT = OUT
    ranking.main()


def audit():
    import mmqa_wide64_dynamic as core
    from activeprobe.cheap_queue_metadata import make_preview, metadata_ledger
    from activeprobe.mmqa_parameter_contract_v2 import binding_catalog
    assert sha(OUT / 'rankings.json') == load(OUT / 'rankings-lock.json')['rankings_sha256']
    qs = load(OUT / 'inference-questions.json')
    ranks = load(OUT / 'rankings.json')
    prior = load(OLD / 'rankings.json')
    cats = {s: {r['id']: r for r in load(OUT / f'{s}-catalog.json')} for s in ('text', 'image')}
    receipts = load(OUT / 'image-receipts.json')['files']
    tables = load(RUN / 'common-tables.json')
    core.OUT = OUT
    core.resources = lambda: (ranks, cats, receipts, tables, {})
    selected = dict(text=['T01', 'T02'], image=['I01', 'I02'])
    rows = []
    for q in qs:
        n = q['index']
        data, files = core.evidence(q, selected)
        data.update(reader_candidate_budget=8, common_table_is_fixed_background=True,
                    observed_candidate_depths=core.INITIAL,
                    statistical_reference=dict(available=False, reason='No prior supplied to LLM.'))
        old_n = load(RUN / 'calls' / f'W{n:02d}N' / 'request.json')
        n_same = data == json.loads(old_n['input_text']) and {k: sha(v) for k, v in files.items()} == old_n['image_hashes']
        p_same = False
        p_without_lengths = False
        if n_same:
            # Reuse prior needs only when its complete request, including pixels, matches.
            needs = load(RUN / 'calls' / f'W{n:02d}N' / 'validated.json')['response']['requirements']
            order = dict(text=ranks[q['qid']]['text'], image=ranks[q['qid']]['image_clip'])
            data, files = core.evidence(q, selected)
            preview = make_preview(order, cats, core.INITIAL, 12, q['question'], tables[q['qid']], horizon=12)
            data.update(frozen_requirements=needs, observed_prefix_depths=core.INITIAL,
                total_candidate_budget=12, queue_lengths={s: len(v) for s, v in order.items()},
                cheap_metadata_preview=preview,
                budget_ledgers=dict(raw_evidence=dict(limit=12, consumed=4, remaining=8), routing_metadata=metadata_ledger(preview)))
            data['native_title_catalog'] = binding_catalog(data)
            old_p = load(RUN / 'calls' / f'W{n:02d}P' / 'request.json')
            old_data = json.loads(old_p['input_text'])
            p_same = data == old_data and {k: sha(v) for k, v in files.items()} == old_p['image_hashes']
            p_without_lengths = {k: v for k, v in data.items() if k != 'queue_lengths'} == {k: v for k, v in old_data.items() if k != 'queue_lengths'}
        matches = {f'{s}_top{k}': ranks[q['qid']][key][:k] == prior[q['qid']][key][:k]
                   for s, key in [('text', 'text'), ('image', 'image_clip')] for k in (2, 12, 36)}
        rows.append(dict(**q, **matches, needs_request_identical=n_same,
                         parameter_request_identical=p_same,
                         parameter_payload_identical_except_queue_lengths=p_without_lengths))
    summary = dict(questions=100, generation_calls=0, new_support_labels_used=False,
        needs_calls_reusable=sum(r['needs_request_identical'] for r in rows),
        parameter_calls_reusable=sum(r['parameter_request_identical'] for r in rows),
        parameter_matches_except_queue_lengths=sum(r['parameter_payload_identical_except_queue_lengths'] for r in rows),
        both_top36_identical=sum(r['text_top36'] and r['image_top36'] for r in rows),
        same_prefix_counts={k: sum(r[k] for r in rows) for k in rows[0] if '_top' in k},
        fresh_initial_calls_required=sum(2-int(r['needs_request_identical'])-int(r['parameter_request_identical']) for r in rows),
        feedback_calls_upper_bound=100,
        note='Feedback reuse requires its newly reached checkpoint and full input to match; cannot assume it before new initial decisions. All frozen prompts include queue_lengths unchanged.')
    write(OUT / 'cache-reuse-audit.json', dict(summary=summary, questions=rows,
        input_hashes={str(p): sha(p) for p in [OUT/'rankings.json', OLD/'rankings.json', Path(__file__)]}))
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['prepare', 'rank', 'audit'])
    globals()[parser.parse_args().action]()
