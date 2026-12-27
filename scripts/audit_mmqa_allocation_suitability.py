"""Population suitability audit; no LLM calls, no answer generation or fitting."""
import importlib.util
import json
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0, '/private/tmp/activerank-three-state-deps')
sys.path.insert(0, '/private/tmp/activerank-mmqa-v16-deps')
from herb_fusion_v14 import BM25
from inspect_mmqa_library_structure import records, DEV, sha

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/mmqa-allocation-suitability-20261117'
CAT = ROOT / 'outputs/mmqa-need-guided-20261117/catalog.json'
POP = ROOT / 'outputs/mmqa-visual-quota-population-20261117'
VIS = ROOT / 'outputs/mmqa-visual-quota-retrieval-20261117'
CLIP = Path('/private/tmp/CLIP-d05afc436d78f1c48dc0dbf8e5980a9d471f35f6/clip')
WEIGHTS = Path('/private/tmp/activerank-clip-ViT-B-32.pt')
BUDGETS = [4, 6, 8, 16]


def load(path):
    return json.loads(Path(path).read_text())


def save(name, obj):
    path = OUT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write('\n')


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def image_orders(qs):
    # Official model/tokenizer modules directly: image preprocessing is unnecessary
    # because all image embeddings are already frozen. Same CPU float32 loader.
    import numpy as np
    import torch
    torch.set_num_threads(2)
    cached = load(VIS / 'image-embeddings.json')
    assert cached['checkpoint_sha256'] == sha(WEIGHTS)
    build = module('official_clip_model', CLIP / 'model.py').build_model
    tok = module('official_clip_tokenizer', CLIP / 'simple_tokenizer.py').SimpleTokenizer()
    checkpoint = torch.jit.load(str(WEIGHTS), map_location='cpu').eval()
    model = build(checkpoint.state_dict()).float().eval()
    del checkpoint
    ids = cached['image_ids']
    matrix = np.asarray(cached['image_embeddings'], dtype=np.float32)
    result, truncations = {}, []
    with torch.no_grad():
        for start in range(0, len(qs), 32):
            batch = qs[start:start+32]
            tokens = torch.zeros(len(batch), 77, dtype=torch.int)
            for i, q in enumerate(batch):
                ts = [tok.encoder['<|startoftext|>']] + tok.encode(q['question']) + [tok.encoder['<|endoftext|>']]
                if len(ts) > 77:
                    truncations.append(q['qid'])
                    ts = ts[:77]
                    ts[-1] = tok.encoder['<|endoftext|>']
                tokens[i, :len(ts)] = torch.tensor(ts)
            features = model.encode_text(tokens).float()
            features = features / features.norm(dim=-1, keepdim=True)
            scores = features.cpu().numpy() @ matrix.T
            for q, row in zip(batch, scores):
                score = dict(zip(ids, row.tolist()))
                result[q['qid']] = sorted(ids, key=lambda d: (-score[d], d))
            print(json.dumps({'clip_queries': min(start+32, len(qs)), 'total': len(qs)}), flush=True)
    return result, truncations


def exposure():
    ids, sources = set(), {}
    for path in sorted((ROOT / 'outputs').glob('*/sample-lock.json')):
        ids.update(load(path).get('qids', []))
        sources[str(path)] = sha(path)
    for path in sorted((ROOT / 'outputs').glob('*/protocol.json')):
        if list((path.parent / 'calls').glob('*/started.json')):
            ids.update(q['qid'] for q in load(path).get('questions', []) if isinstance(q, dict) and 'qid' in q)
            sources[str(path)] = sha(path)
            lock = path.parent / 'input-lock.json'
            if lock.exists():
                ids.update(load(lock).get('qids', []))
                sources[str(lock)] = sha(lock)
    return ids, sources


def budget_audit(rows, budget):
    feasible = [r for r in rows if all(x is not None for x in r['depths']) and sum(r['depths']) <= budget]
    intervals = [(r['depths'][0], budget-r['depths'][1], r) for r in feasible]
    # Interval sweep computes static upper bound; not a deployed quota search.
    events = Counter()
    for lo, hi, _ in intervals:
        events[lo] += 1
        events[hi+1] -= 1
    running, counts = 0, {}
    for k in range(1, budget):
        running += events[k]
        counts[k] = running
    best = max(counts.values())
    ks = [k for k, n in counts.items() if n == best]
    chosen = min(ks, key=lambda k: (abs(2*k-budget), k))
    missed = [r for lo, hi, r in intervals if not lo <= chosen <= hi]
    conflict_count = sum(hi < lo2 or hi2 < lo for i, (lo, hi, _) in enumerate(intervals)
                         for lo2, hi2, _ in intervals[i+1:])
    # List representative non-overlapping pairs, using each qid once.
    used, pairs = set(), []
    for lo, hi, r in sorted(intervals, key=lambda x: (x[1]-x[0], x[2]['qid'])):
        if r['qid'] in used:
            continue
        candidates = [(l, h, s) for l, h, s in intervals if s['qid'] not in used and (hi < l or h < lo)]
        if candidates:
            l, h, s = min(candidates, key=lambda x: (x[1]-x[0], x[2]['qid']))
            pairs.append({'first': r, 'first_quota_interval': [lo, hi],
                          'second': s, 'second_quota_interval': [l, h]})
            used.update([r['qid'], s['qid']])
        if len(pairs) == 8:
            break
    absent = sum(any(x is None for x in r['depths']) for r in rows)
    return {'population': len(rows), 'budget': budget, 'uniform_covered': counts[budget//2],
            'best_static_covered': best, 'best_static_first_source_quotas': ks,
            'reported_static_quota': chosen, 'oracle_covered': len(feasible),
            'allocation_headroom': len(feasible)-best,
            'headroom_percentage_points': 100*(len(feasible)-best)/len(rows),
            'missing_from_corpus': absent, 'present_but_budget_infeasible': len(rows)-absent-len(feasible),
            'static_coverage_by_quota': counts, 'conflicting_query_pairs': conflict_count,
            'headroom_qids_at_reported_static': [r['qid'] for r in missed],
            'headroom_distinct_support_groups': len({tuple(r['support_group']) for r in missed}),
            'headroom_not_previously_model_sampled': sum(not r['previously_model_sampled'] for r in missed),
            'example_conflicting_pairs': pairs}


def main():
    assert not OUT.exists(), 'Immutable run: choose a new output directory.'
    dev = list(records(DEV))
    combo = lambda q: tuple(sorted({s['doc_part'] for s in q['supporting_context']}))
    tt = [{'qid': q['qid'], 'question': q['question']} for q in dev if combo(q) == ('table', 'text')]
    it = [{'qid': q['qid'], 'question': q['question']} for q in dev if combo(q) == ('image', 'text')]
    assert (len(tt), len(it)) == (411, 84)
    exposed, exposure_sources = exposure()
    save('protocol.json', {
        'scope': 'All native two-library official MMQA dev questions, existing corpus. No LLM calls.',
        'budgets': BUDGETS, 'preview_depth': 2, 'per_source_horizon': 8,
        'retrieval': 'Unchanged existing BM25 original query for table/text, frozen global CLIP for image; table/image population rankings reused. Table/text linked variant stably prioritizes native entity links from top1 retrieved table.',
        'text_image': 'Independent text BM25 and image CLIP; no invented links or gold-assisted rewriting.',
        'metric': 'All annotated support covered by queue prefixes, NOT answer accuracy or minimum sufficient evidence.',
        'static': 'Posthoc best population-wide constant quota; optimistic diagnostic comparator, not trained baseline.',
        'oracle': 'Labels used only after rankings freeze to compute feasible quota intervals. No deployed exhaustive search.',
        'selection': 'No difficulty/outcome filtering; comparisons use full source-combination populations.',
        'limitations': ['Existing 3366-record corpus is a curated dev corpus, not open-world retrieval.',
                       'Linked views use cross-library metadata assistance, not fully independent queues.',
                       'Prior exposure flags are conservative available-log inventory, not guaranteed pristine holdout.',
                       'Gold support groups can overlap; query counts are not independent observations.',
                       'Equal record counts do not imply equal tokens or reading difficulty.'],
        'inputs': {str(p): sha(p) for p in [DEV, CAT, POP/'rankings.json', VIS/'image-embeddings.json', WEIGHTS, Path(__file__), ROOT/'scripts/herb_fusion_v14.py', CLIP/'model.py', CLIP/'simple_tokenizer.py']}})
    save('exposure-inventory.json', {'qids': sorted(exposed), 'sources': exposure_sources})
    catalog = load(CAT)
    groups = {k: [r for r in catalog if r['library'] == k] for k in ['table', 'text']}
    indexes = {k: BM25(rows) for k, rows in groups.items()}
    byid = {r['id']: r for r in catalog}
    ranked = {}
    for q in tt+it:
        kinds = ['table', 'text'] if q in tt else ['text']
        row = {}
        for kind in kinds:
            scores = indexes[kind].scores(q['question'])
            row[kind] = sorted(indexes[kind].ids, key=lambda d: (-scores.get(d, 0), d))
        if 'table' in row:
            links = set(byid[row['table'][0]]['linked_entities'])
            linked = {d for d in row['text'] if byid[d]['entity_key'] in links}
            row['text_linked'] = [d for d in row['text'] if d in linked] + [d for d in row['text'] if d not in linked]
        ranked[q['qid']] = row
    print(json.dumps({'bm25_queries_finished': len(ranked)}), flush=True)
    prior = load(POP/'rankings.json')
    checks = load(POP/'questions.json')[:3]
    images, truncated = image_orders(it+checks)
    # Validate direct official module path against the existing full ranking.
    replay = {q['qid']: images[q['qid']] == prior[q['qid']]['image_clip'] for q in checks}
    assert all(replay.values()), replay
    for q in it:
        ranked[q['qid']]['image_clip'] = images[q['qid']]
    ranked.update(prior)
    save('rankings.json', ranked)
    save('rankings-lock.json', {'sha256': sha(OUT/'rankings.json'), 'clip_replay_exact': replay,
                                'query_truncations': truncated})
    views = {'table_text_bm25': ('table', 'text'), 'table_text_linked': ('table', 'text_linked'),
             'table_image_clip': ('table', 'image_clip'), 'table_image_linked': ('table', 'image_linked_clip'),
             'text_image_clip': ('text', 'image_clip')}
    rows = {v: [] for v in views}
    for q in dev:
        if q['qid'] not in ranked:
            continue
        support = {k: sorted({s['doc_id'] for s in q['supporting_context'] if s['doc_part'] == k}) for k in ['table', 'text', 'image']}
        r = ranked[q['qid']]
        for view, keys in views.items():
            if not all(k in r for k in keys):
                continue
            kinds = [k.split('_')[0] for k in keys]
            depths = []
            for kind, key in zip(kinds, keys):
                pos = {d: i+1 for i, d in enumerate(r[key])}
                depths.append(max(pos[d] for d in support[kind]) if all(d in pos for d in support[kind]) else None)
            rows[view].append({'qid': q['qid'], 'question': q['question'], 'depths': depths,
                               'support_counts': [len(support[k]) for k in kinds],
                               'support_group': support['table'] or support['text'],
                               'previously_model_sampled': q['qid'] in exposed})
    save('support-depth-audit.json', rows)
    reports = {v: {str(b): budget_audit(rr, b) for b in BUDGETS} for v, rr in rows.items()}
    save('allocation-audit.json', reports)
    summary = {'model_calls': 0, 'official_dev_questions': len(dev),
               'source_combinations': {'+'.join(k): n for k, n in Counter(combo(q) for q in dev).items()},
               'ranked_multisource_questions': len(ranked), 'views': {}}
    for v, rr in rows.items():
        summary['views'][v] = {'population': len(rr),
            'support_shapes': {str(k): n for k, n in Counter(tuple(r['support_counts']) for r in rr).items()},
            'three_states_per_source_at_preview2_horizon8': [dict(Counter('missing_from_corpus' if r['depths'][i] is None else 'preview_covered' if r['depths'][i] <= 2 else 'recoverable_to8' if r['depths'][i] <= 8 else 'outside8' for r in rr)) for i in range(2)],
            'budgets': {b: {k: val for k, val in a.items() if k not in ['example_conflicting_pairs', 'headroom_qids_at_reported_static', 'static_coverage_by_quota']} for b, a in reports[v].items()}}
    save('summary.json', summary)
    save('manifest.json', {str(p.relative_to(OUT)): sha(p) for p in OUT.rglob('*') if p.is_file()})
    print(json.dumps({'status': 'complete', 'output': str(OUT), 'queries': len(ranked)}), flush=True)


if __name__ == '__main__':
    main()
