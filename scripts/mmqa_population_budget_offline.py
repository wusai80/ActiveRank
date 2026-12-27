"""Zero-inference grouped budget evaluation on all cached980 MMQA queries."""
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from activeprobe.depth_probability import statistical_quotas

SOURCE = ROOT / 'outputs/mmqa-allocation-suitability-20261117'
DEV = Path('/private/tmp/activerank-mmqa-dev.jsonl.gz')
OUT = ROOT / 'outputs/mmqa-population-budget-offline-20261119'
BUDGETS = (6, 8)
VIEWS = {'table_text_bm25': ('table', 'text'),
         'table_image_clip': ('table', 'image_clip'),
         'text_image_clip': ('text', 'image_clip'),
         'table_text_linked': ('table', 'text_linked'),
         'table_image_linked': ('table', 'image_linked_clip')}
PRIMARY = tuple(VIEWS)[:3]
SEED = 'population-budget-offline-20261119-v1'


def load(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(name, obj):
    p = OUT / name
    assert not p.exists(), p
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')


def group_questions(questions):
    parents = {q: q for q in questions}
    def find(q):
        while parents[q] != q:
            parents[q] = parents[parents[q]]
            q = parents[q]
        return q
    resources, owner = {}, {}
    for qid, q in sorted(questions.items()):
        keys = {s['doc_part'] + ':' + s['doc_id'] for s in q['supporting_context']}
        if q['metadata'].get('table_id'):
            keys.add('table:' + q['metadata']['table_id'])
        resources[qid] = keys
        for key in sorted(keys):
            if key in owner:
                a, b = find(qid), find(owner[key])
                parents[max(a, b)] = min(a, b)
            owner[key] = qid
    groups = {q: find(q) for q in questions}
    folds = {q: int(hashlib.sha256((SEED + ':' + g).encode()).hexdigest(), 16) % 5
             for q, g in groups.items()}
    return groups, folds, resources


def fit_fixed(rows, budget):
    # Offline training of the existing fixed-quota baseline, not query-time search.
    counts = {k: sum(all(d is not None for d in r['depths']) and
                     r['depths'][0] <= k and r['depths'][1] <= budget-k for r in rows)
              for k in range(1, budget)}
    best = max(counts.values())
    return min((k for k, v in counts.items() if v == best), key=lambda k: (abs(2*k-budget), k))


def exposures():
    """Conservative available-log inventory; plans may overstate actual exposure."""
    ids, receipts = set(), {}
    for folder in sorted((ROOT / 'outputs').iterdir()):
        if not folder.is_dir() or folder == OUT:
            continue
        lock = folder / 'sample-lock.json'
        if lock.exists():
            d = load(lock)
            if isinstance(d, dict):
                ids.update(d.get('qids', []))
                receipts[str(lock)] = sha(lock)
        if not next((folder / 'calls').glob('*/started.json'), None):
            continue
        protocol = folder / 'protocol.json'
        if protocol.exists():
            d = load(protocol)
            if isinstance(d, dict):
                ids.update(q['qid'] for q in d.get('questions', []) if isinstance(q, dict) and 'qid' in q)
                receipts[str(protocol)] = sha(protocol)
        for jobs in folder.glob('*jobs.json'):
            d = load(jobs)
            if isinstance(d, list):
                ids.update(j['qid'] for j in d if isinstance(j, dict) and isinstance(j.get('qid'), str))
                receipts[str(jobs)] = sha(jobs)
    return ids, receipts


def main():
    assert not OUT.exists()
    assert sha(DEV) == '2e348ca574b2dc368e84671709689070f943a59f2e08e6b6e374705deb712d31'
    for name, digest in load(SOURCE / 'manifest.json').items():
        assert sha(SOURCE / name) == digest, name
    OUT.mkdir()
    inputs = [DEV, SOURCE / 'rankings.json', SOURCE / 'support-depth-audit.json',
              SOURCE / 'summary.json', SOURCE / 'manifest.json']
    save('protocol.json', {
        'frozen_unix': time.time(), 'population': 'All980 cached native two-source MMQA dev questions; no outcome filtering.',
        'new_work': 'Group-cross-fit ordinary budget baselines across all3 source combinations, with updated conservative exposure inventory and budget6/8 triage. Cached retrieval and historical population totals are reused, not newly generated.',
        'budgets': list(BUDGETS), 'primary_views': list(PRIMARY),
        'secondary_views': list(VIEWS)[3:], 'primary_budget': 8,
        'ranking': 'Unchanged original-question BM25/CLIP. Metadata-linked variants separately labeled; no new needs, query rewriting, LLM outputs or encoder calls.',
        'groups': 'Global connected components over any shared annotated support document OR shared native background table, across all980 questions. Deterministic SHA256 hash to5 folds.',
        'fit': 'For each view and fold, use ONLY other4 folds. Existing fixed-quota baseline maximizes training support coverage, ties toward balance then smaller first-source quota. Existing statistical greedy log-CDF allocator uses Dirichlet0.5-smoothed depth1..8/outside8 frequencies. No feature model or hyperparameter search.',
        'information': 'Group labels define leakage controls; target-group depths are excluded from fitting. Inference allocation uses only view and fold priors, not target depths. Statistical baseline is not query-conditioned.',
        'metrics': 'All annotated support covered by prefixes; not EM/F1 or minimum sufficient evidence. Oracle feasible iff source depth sum<=budget; labels used for audit only, no runtime exhaustive budget search.',
        'exposure': 'Conservative available protocol/jobs/sample-lock inventory; pending plans may overflag. Absence from logs does not establish a pristine holdout. Counts grouped exposure too.',
        'limits': ['Prior aggregate outcomes are known; grouped cross-fitting is not independent confirmation.',
                   'Existing curated dev corpus, not full-world retrieval.',
                   'The16 need-rewritten questions are NOT extrapolated to980.',
                   'View rows overlap; report980 distinct primary queries, not1876 independent queries.',
                   'Same final record count is not same token cost. Common native tables are outside budget for text/image only in the earlier reader protocol; here support coverage does not measure table-reading cost.'],
        'new_model_calls': 0, 'new_embedding_calls': 0,
        'inputs': {str(p): sha(p) for p in inputs},
        'code': {str(p): sha(p) for p in [Path(__file__), ROOT/'activeprobe/depth_probability.py']}})
    ranks = load(SOURCE / 'rankings.json')
    with gzip.open(DEV, 'rt') as f:
        questions = {q['qid']: q for line in f if (q := json.loads(line))['qid'] in ranks}
    assert len(questions) == len(ranks) == 980
    groups, folds, resources = group_questions(questions)
    resource_folds = {}
    for q, keys in resources.items():
        for key in keys:
            assert resource_folds.setdefault(key, folds[q]) == folds[q]
    exposed, exposure_sources = exposures()
    exposed_groups = {groups[q] for q in exposed & questions.keys()}
    save('exposure-inventory.json', {'qid_flags': sorted(exposed & questions.keys()),
                                   'group_flags': sorted(exposed_groups), 'sources': exposure_sources})
    save('group-folds-audit.json', [{'qid': q, 'group': groups[q], 'fold': folds[q],
                                    'resources': sorted(resources[q]),
                                    'conservative_exposure_flag': q in exposed,
                                    'group_exposure_flag': groups[q] in exposed_groups} for q in sorted(questions)])
    cached = load(SOURCE / 'support-depth-audit.json')
    view_rows, fits, allocations = {}, {}, []
    for view, keys in VIEWS.items():
        rows = []
        for old in cached[view]:
            qid = old['qid']; q = questions[qid]
            depths = []
            for key in keys:
                kind = key.split('_')[0]
                wanted = {s['doc_id'] for s in q['supporting_context'] if s['doc_part'] == kind}
                assert wanted
                order = ranks[qid][key]; assert len(order) == len(set(order))
                pos = {d: i+1 for i, d in enumerate(order)}
                depths.append(max(pos[d] for d in wanted) if wanted <= pos.keys() else None)
            assert depths == old['depths'], (view, qid)
            rows.append({'qid': qid, 'group': groups[qid], 'fold': folds[qid], 'depths': depths})
        view_rows[view] = rows; fits[view] = {}
        for fold in range(5):
            train = [r for r in rows if r['fold'] != fold]
            test = [r for r in rows if r['fold'] == fold]
            assert train and test
            train_keys = set().union(*(resources[r['qid']] for r in train))
            test_keys = set().union(*(resources[r['qid']] for r in test))
            assert not train_keys & test_keys
            priors = {}
            for i, key in enumerate(keys):
                count = [0.5] * 9
                for r in train:
                    depth = r['depths'][i]
                    count[min(9, depth if depth is not None else 9)-1] += 1
                priors[key] = [v/sum(count) for v in count]
            fixed = {str(b): fit_fixed(train, b) for b in BUDGETS}
            greedy = {str(b): statistical_quotas(priors, budget=b) for b in BUDGETS}
            fits[view][str(fold)] = {'train_qids': [r['qid'] for r in train],
                                   'test_qids': [r['qid'] for r in test], 'priors': priors,
                                   'fixed_first_source_quotas': fixed, 'greedy_quotas': greedy,
                                   'shared_support_or_background_resources': 0}
            for r in test:
                for b in BUDGETS:
                    quotas = {'uniform': [b//2, b-b//2],
                              'crossfit_fixed': [fixed[str(b)], b-fixed[str(b)]],
                              'crossfit_statistical_greedy': [greedy[str(b)][k] for k in keys]}
                    assert all(sum(v) == b and min(v) >= 1 and max(v) <= 8 for v in quotas.values())
                    allocations.append({'qid': r['qid'], 'view': view, 'fold': fold,
                                        'budget': b, 'source_keys': list(keys), 'quotas': quotas})
    save('training-fits-audit.json', fits)
    save('allocations-no-target-labels.json', allocations)
    save('allocation-lock.json', {'sha256': sha(OUT/'allocations-no-target-labels.json'),
                                 'frozen_unix': time.time(), 'allocation_uses_target_depth': False})
    depth_index = {(v, r['qid']): r for v, rows in view_rows.items() for r in rows}
    evaluated = []
    for a in allocations:
        r = depth_index[(a['view'], a['qid'])]; ds = r['depths']; present = all(d is not None for d in ds)
        covered = {method: present and all(d <= k for d, k in zip(ds, quota)) for method, quota in a['quotas'].items()}
        oracle = present and sum(ds) <= a['budget']
        if not present:
            state = 'missing_from_corpus'
        elif all(d <= 2 for d in ds):
            state = 'both_sources_complete_by_preview2'
        elif oracle:
            state = 'preview_insufficient_but_budget_feasible'
        elif max(ds) <= a['budget']-1:
            state = 'individually_reachable_but_joint_budget_insufficient'
        else:
            state = 'at_least_one_source_beyond_budget_reach'
        evaluated.append({**a, 'group': r['group'], 'depths_audit_only': ds,
                          'covered': covered, 'oracle_annotation_feasible': oracle,
                          'state_audit_only': state, 'conservative_exposure_flag': a['qid'] in exposed,
                          'group_exposure_flag': r['group'] in exposed_groups})
    save('evaluated-allocations-audit-only.json', evaluated)
    summary = {'unique_questions': 980, 'view_rows': sum(len(r) for r in view_rows.values()),
               'groups': len(set(groups.values())), 'fold_counts': dict(Counter(folds.values())),
               'new_model_calls': 0, 'new_embedding_calls': 0, 'qa_accuracy_measured': False,
               'conservative_exposure_flagged': len(exposed & questions.keys()),
               'no_known_exposure_in_entire_group': sum(groups[q] not in exposed_groups for q in questions), 'views': {}}
    shortlist = []
    for view, rows in view_rows.items():
        summary['views'][view] = {'n': len(rows), 'groups': len({r['group'] for r in rows}), 'budgets': {}}
        for b in BUDGETS:
            rr = [r for r in evaluated if r['view'] == view and r['budget'] == b]
            ordinary = {m: sum(r['covered'][m] for r in rr) for m in rr[0]['covered']}
            oracle = sum(r['oracle_annotation_feasible'] for r in rr)
            hard = [r for r in rr if r['oracle_annotation_feasible'] and not any(r['covered'].values())]
            intervals = [(r['depths_audit_only'][0], b-r['depths_audit_only'][1]) for r in rr if r['oracle_annotation_feasible']]
            conflicts = sum(hi < lo2 or hi2 < lo for i,(lo,hi) in enumerate(intervals) for lo2,hi2 in intervals[i+1:])
            report = {'ordinary_coverage': ordinary, 'oracle_annotation_coverage': oracle,
                      'remaining_vs_crossfit_fixed': oracle-ordinary['crossfit_fixed'],
                      'remaining_vs_crossfit_greedy': oracle-ordinary['crossfit_statistical_greedy'],
                      'feasible_missed_by_all3_baselines': len(hard),
                      'hard_case_groups': len({r['group'] for r in hard}),
                      'hard_cases_without_known_group_exposure': sum(not r['group_exposure_flag'] for r in hard),
                      'incompatible_feasible_query_pairs': conflicts,
                      'states': dict(Counter(r['state_audit_only'] for r in rr)),
                      'fixed_quota_by_fold': {f: x['fixed_first_source_quotas'][str(b)] for f,x in fits[view].items()},
                      'greedy_quota_by_fold': {f: x['greedy_quotas'][str(b)] for f,x in fits[view].items()},
                      'paired_fixed_vs_uniform': {'wins': sum(r['covered']['crossfit_fixed'] and not r['covered']['uniform'] for r in rr),
                                                  'losses': sum(r['covered']['uniform'] and not r['covered']['crossfit_fixed'] for r in rr)}}
            summary['views'][view]['budgets'][str(b)] = report
            if view in PRIMARY and b == 8:
                for r in hard:
                    shortlist.append({'qid': r['qid'], 'view': view, 'group': r['group'],
                                      'known_group_exposure': r['group_exposure_flag'],
                                      'budget': b, 'depths_audit_only': r['depths_audit_only'],
                                      'feasible_first_source_interval_audit_only': [r['depths_audit_only'][0], b-r['depths_audit_only'][1]],
                                      'warning': 'Label-enriched diagnostic candidate; not an unbiased benchmark or proof answerable.'})
    assert sum(summary['views'][v]['n'] for v in PRIMARY) == 980
    save('summary.json', summary)
    save('diagnostic-shortlist-audit-only.json', shortlist)
    save('execution-audit.json', {'recomputed_source_depths_match_cached_rows': sum(len(r)*2 for r in view_rows.values()),
                                 'heldout_folds_checked': len(VIEWS)*5, 'cross_fold_shared_resources': 0,
                                 'evaluated_allocations': len(evaluated), 'all980_primary_queries_retained': True,
                                 'new_model_calls': 0, 'new_embedding_calls': 0})
    for path,digest in load(OUT/'protocol.json')['inputs'].items():
        assert sha(Path(path)) == digest
    for path,digest in load(OUT/'protocol.json')['code'].items():
        assert sha(Path(path)) == digest
    save('manifest.json', {str(f.relative_to(OUT)): sha(f) for f in sorted(OUT.rglob('*')) if f.is_file()})
    print(json.dumps({'unique_questions':980,'groups':summary['groups'], 'diagnostic_candidates':len(shortlist),
                      'new_model_calls':0, 'results8': {v:summary['views'][v]['budgets']['8'] for v in PRIMARY}}))


if __name__ == '__main__':
    main()
