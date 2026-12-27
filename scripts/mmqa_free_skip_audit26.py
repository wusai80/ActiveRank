"""Offline free-skip coverage diagnostic; stop archived feedback at divergence.

All selection artifacts are frozen before labels are loaded. No new LLM calls.
This is not an end-to-end rerun of a sparse-reading dynamic allocator.
"""
from copy import deepcopy
from functools import cache
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from activeprobe.free_skip_budget import FrozenScreen, fill_quotas, skips
import mmqa_single_grok_scale36 as engine

SOURCE = ROOT / 'outputs/mmqa-gpt-b30-h36-screened26-20261123'
OUT = ROOT / 'outputs/mmqa-free-skip-audit26-20261124'
POOL = engine.POOL
load, write, sha, tree = engine.load, engine.write, engine.sha, engine.tree
POLICIES = ('safe_only', 'safe_and_weak')


def main():
    OUT.mkdir(exist_ok=False)
    protocol = load(SOURCE / 'protocol.json')
    ranks = load(SOURCE / 'rankings.json')
    catalogs = {s: {r['id']: r for r in load(POOL / (s + '-catalog.json'))} for s in ('text', 'image')}
    receipts = load(POOL / 'image-receipts.json')['files']
    tables = load(SOURCE / 'common-tables.json')
    pinned = [Path(__file__), ROOT / 'activeprobe/free_skip_budget.py',
              ROOT / 'activeprobe/feedback_screen.py', ROOT / 'activeprobe/evidence_gated_budget.py',
              SOURCE / 'protocol.json', SOURCE / 'rankings.json', SOURCE / 'common-tables.json',
              POOL / 'image-receipts.json', POOL / 'text-catalog.json', POOL / 'image-catalog.json']
    pinned += list((SOURCE / 'initial').glob('*.json')) + list((SOURCE / 'updates').glob('*.json'))
    pinned += list((SOURCE / 'terminal').glob('*.json'))
    hashes = {str(f): sha(f) for f in pinned}
    write(OUT / 'protocol.json', dict(
        budget=30, scan_horizon_per_source=36, initial_read_counts={'text': 2, 'image': 2},
        new_llm_calls=0, input_hashes=hashes, policies=list(POLICIES),
        policy_change='Per-record skips, instead of deferring a whole batch. safe_and_weak treats the former weak-defer proxy as a free skip. Neither proves irrelevance. Selected exact duplicates are remembered without inventing semantic observations.',
        comparison='Both quota arms use the same frozen initial LLM-conditioned filter. Uniform is therefore not a completely LLM-free method.',
        limits='Source read quotas retained; no transfer of unused slots when horizon exhausted. Initial stops retained. No threshold tuning or new learned image scoring.',
        dynamic_replay='Reuse old feedback only while all prior model-visible evidence is identical. At the first skipped old input record, stop replay and fill the last valid quotas using the frozen last valid state. No later response is used.',
        scope='All26 previously exposed questions. Diagnostic selection coverage, not held-out accuracy or actual fresh dynamic inference.'))

    @cache
    def image_hash(did):
        receipt = receipts[did]
        assert sha(Path(receipt['path'])) == receipt['sha256']
        with Image.open(receipt['path']) as im:
            rgba = ImageOps.exif_transpose(im).convert('RGBA')
            rgb = Image.alpha_composite(Image.new('RGBA', rgba.size, 'white'), rgba).convert('RGB')
            stream = io.BytesIO()
            rgb.save(stream, format='PNG')
            return hashlib.sha256(stream.getvalue()).hexdigest()

    selections, inventories = [], []
    for q in protocol['questions']:
        qid = q['qid']
        orders = {'text': ranks[qid]['text'], 'image': ranks[qid]['image_clip']}
        queues, image_hashes = {}, {}
        for s, order in orders.items():
            rows = []
            for k, did in enumerate(order[:36], 1):
                eid = ('T' if s == 'text' else 'I') + f'{k:02d}'
                r = dict(id=eid, library=s, rank=k, title=catalogs[s][did]['title'])
                if s == 'text':
                    r['content'] = catalogs[s][did]['text']
                else:
                    r['file'] = eid + '.png'
                    image_hashes[eid] = image_hash(did)
                rows.append(r)
            queues[s] = rows
        table = engine.old.previous.prior.base.table_record(tables[qid])

        def packet(a):
            depths = a['state']['observed_prefix_depths']
            return dict(question=q['question'], documents=queues['text'][:depths['text']] + [table],
                        images=queues['image'][:depths['image']])

        def append(arm, policy, a, quotas, **extra):
            result = fill_quotas(a, packet(a), queues, image_hashes, quotas, policy)
            selected_doc_ids = {s: [orders[s][int(eid[1:]) - 1] for eid in ids]
                                for s, ids in result['selected_ids'].items()}
            selections.append(dict(**q, arm=arm, policy=policy, **result,
                                   selected_doc_ids=selected_doc_ids, **extra))

        initial = load(SOURCE / 'initial' / (qid + '.json'))
        terminal = load(SOURCE / 'terminal' / (qid + '.json'))
        for name, quotas in [('initial_no_filter', initial['plan']['quotas']),
                             ('dynamic_no_filter', terminal['quotas']), ('uniform_no_filter', {'text': 15, 'image': 15})]:
            selections.append(dict(**q, arm=name, policy='none',
                                   selected_doc_ids={s: orders[s][:n] for s, n in quotas.items()},
                                   paid_counts=quotas, scanned_depths=quotas, decisions=[]))
        for policy in POLICIES:
            append('initial_free_skip', policy, initial, initial['plan']['quotas'])
            append('uniform_free_skip', policy, initial, {'text': 15, 'image': 15})
            # Enumerate the cheap-filter survivors, not model reads; used only
            # for a post-selection oracle-feasibility diagnostic.
            inventory = fill_quotas(initial, packet(initial), queues, image_hashes,
                                    {'text': 36, 'image': 36}, policy, cap=72)
            inventories.append(dict(**q, policy=policy,
                survivor_doc_ids={s: [orders[s][int(eid[1:]) - 1] for eid in ids]
                                 for s, ids in inventory['selected_ids'].items()},
                decisions=inventory['decisions']))
            a = deepcopy(initial)
            reused, divergence = [], None
            for n in range(1, 6):
                job = f"B30H36S{q['index']:02d}D{n}"
                path = SOURCE / 'updates' / (job + '.json')
                if not path.exists():
                    break
                update = load(path)
                commit = update['commit']
                assert a['state']['observed_prefix_depths'] == commit['before']
                screen = FrozenScreen(a, packet(a), image_hashes)
                skipped = []
                for r in commit['records']:
                    row = queues[r['source']][r['rank'] - 1]
                    kind, reason = screen.classify(row)
                    if skips(kind, policy):
                        skipped.append(dict(id=row['id'], kind=kind, reason=reason))
                    else:
                        screen.selected(row)
                if skipped:
                    divergence = dict(job=job, skipped_old_inputs=skipped)
                    break
                original = load(SOURCE / 'inputs' / (job + '.json'))
                expected = dict(question=q['question'],
                    documents=queues['text'][:commit['after']['text']] + [table],
                    images=queues['image'][:commit['after']['image']])
                assert all(original[k] == v for k, v in expected.items())
                request = load(SOURCE / 'calls' / job / 'request.json')
                assert request['image_hashes'] == {r['file']: image_hashes[r['id']] for r in expected['images']}
                a = update['gate']['allocation']
                reused.append(job)
                if update['gate']['finish_without_more_feedback']:
                    break
            append('prefix_valid_replay_then_free_skip', policy, a, a['plan']['quotas'],
                   reused_feedback_jobs=reused, first_divergence=divergence,
                   fresh_dynamic_run=False)

    write(OUT / 'selections.json', selections)
    write(OUT / 'filter-inventories.json', inventories)
    assert all(sha(Path(name)) == digest for name, digest in hashes.items())
    write(OUT / 'selection-lock.json', tree(OUT))

    # Labels are accessed only after all selections and filter decisions freeze.
    ids = {q['qid'] for q in protocol['questions']}
    with gzip.open(ROOT / 'data/mmqa/MMQA_train.jsonl.gz', 'rt') as f:
        labels = {q['qid']: q for line in f if (q := json.loads(line))['qid'] in ids}
    supports = {qid: {s: {r['doc_id'] for r in q['supporting_context'] if r['doc_part'] == s}
                      for s in ('text', 'image')} for qid, q in labels.items()}
    results = []
    for r in selections:
        support = supports[r['qid']]
        missing = {s: sorted(support[s] - set(r['selected_doc_ids'][s])) for s in support}
        skipped = {d['source']: [] for d in r['decisions']}
        for d in r['decisions']:
            if d['skipped']:
                order = ranks[r['qid']]['image_clip' if d['source'] == 'image' else 'text']
                if order[d['rank'] - 1] in support[d['source']]:
                    skipped[d['source']].append(d['rank'])
        results.append(dict(index=r['index'], qid=r['qid'], arm=r['arm'], policy=r['policy'],
            covered=not any(missing.values()), missing=missing, paid_counts=r['paid_counts'],
            scanned_depths=r['scanned_depths'], skipped_count=sum(d['skipped'] for d in r['decisions']),
            skipped_gold_ranks=skipped, first_divergence=r.get('first_divergence')))
    summaries = {}
    baseline = {r['qid']: r for r in results if r['arm'] == 'initial_no_filter'}
    for arm, policy in sorted({(r['arm'], r['policy']) for r in results}):
        part = [r for r in results if r['arm'] == arm and r['policy'] == policy]
        summaries[arm + '/' + policy] = dict(n=len(part), covered=sum(r['covered'] for r in part),
            paid_records=sum(sum(r['paid_counts'].values()) for r in part),
            skipped_records=sum(r['skipped_count'] for r in part),
            wins_vs_initial=[r['index'] for r in part if r['covered'] and not baseline[r['qid']]['covered']],
            losses_vs_initial=[r['index'] for r in part if not r['covered'] and baseline[r['qid']]['covered']],
            skipped_support_questions=[r['index'] for r in part if any(r['skipped_gold_ranks'].values())],
            diverged_questions=[r['index'] for r in part if r.get('first_divergence')])
    feasible = []
    for row in inventories:
        support = supports[row['qid']]
        depths = {}; filtered_out = {}
        for s, docs in row['survivor_doc_ids'].items():
            positions = {d: i + 1 for i, d in enumerate(docs)}
            filtered_out[s] = sorted(support[s] - positions.keys())
            depths[s] = max((positions[d] for d in support[s]), default=0) if not filtered_out[s] else None
        cost = sum(max(2, d) for d in depths.values()) if all(d is not None for d in depths.values()) else None
        feasible.append(dict(index=row['index'], qid=row['qid'], policy=row['policy'],
                             minimum_paid_records=cost, feasible=cost is not None and cost <= 30,
                             missing_after_filter_or_beyond_horizon=filtered_out))
    write(OUT / 'results.json', results)
    write(OUT / 'summary.json', summaries)
    write(OUT / 'oracle-feasibility.json', feasible)
    write(OUT / 'audit.json', dict(new_llm_calls=0, input_hashes_unchanged=True,
        selection_frozen_before_label_access=True, image_hashes_computed=image_hash.cache_info().currsize,
        selections=len(selections), labels_sha256=sha(ROOT / 'data/mmqa/MMQA_train.jsonl.gz')))
    print(json.dumps(summaries, indent=2), flush=True)


if __name__ == '__main__':
    main()
