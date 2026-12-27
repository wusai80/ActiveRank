"""Audit the preselected new pool; labels never enter retrieval or model input."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from activeprobe.statistical_budget_floor import statistical_quotas_with_floor
from prepare_mmqa_expanded_pool import OUT, load, sha, records, resources
from mmqa_budget_headroom34 import support_depths, classify, best_shared_split, summarize


def write(name, value):
    with (OUT / name).open('x') as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.write('\n')


def main():
    policy = load(OUT / 'preregistration.json')
    sample = load(OUT / 'sample-lock.json')
    corpus = load(OUT / 'corpus-lock.json')
    sealed = load(OUT / 'rankings-lock.json')
    for filename, digest in corpus['hashes'].items():
        assert sha(OUT / filename) == digest
    for filename, key in [('rankings.json', 'rankings_sha256'),
                          ('ranking-protocol.json', 'protocol_sha256'),
                          ('image-embeddings.json', 'embeddings_sha256')]:
        assert sha(OUT / filename) == sealed[key]
    sources = load(OUT / 'source-manifest.json')
    for source in sources.values():
        assert sha(Path(source['path'])) == source['sha256']
    assert sha(ROOT / 'scripts/prepare_mmqa_expanded_pool.py') == corpus['script_sha256']
    assert sha(ROOT / 'scripts/rank_mmqa_expanded_pool.py') == load(OUT / 'ranking-protocol.json')['script_sha256']
    assert sha(ROOT / 'activeprobe/conditioned_bound_prefix_plan.py') == policy['candidate_algorithm_sha256']
    assert sha(OUT / 'preregistration.json') == sample['preregistration_sha256']
    code = [Path(__file__), ROOT / 'scripts/mmqa_budget_headroom34.py',
            ROOT / 'activeprobe/statistical_budget_floor.py', ROOT / 'activeprobe/depth_probability.py']
    write('audit-protocol.json', {
        'rankings_lock_sha256': sha(OUT / 'rankings-lock.json'),
        'source_manifest_sha256': sha(OUT / 'source-manifest.json'),
        'dev_sha256': sha(ROOT / 'data/mmqa/MMQA_dev.jsonl.gz'),
        'code_hashes': {str(p): sha(p) for p in code},
        'budgets': policy['budgets'], 'initial_floor_each': 2,
        'fixed_fit': 'Only the 11 calibration groups; maximize joint support coverage, tie nearest uniform then smaller text quota.',
        'statistical_fit': 'Existing greedy log-CDF, depth horizon12 and Dirichlet0.5 per bin, calibration only. Same prior protocol; source cap12 is explicitly retained.',
        'presets': 'Uniform, uniform +/-2 text slots, and 2 per source extremes, chosen before labels.',
        'oracle': 'Annotation-only upper bounds; never runtime decisions or QA accuracy.',
        'independent_verification': 'Prefix-set quota enumeration for audit only, not allocation.',
        'no_sampling_or_algorithm_changes': True, 'llm_calls': 0})
    # Recheck metadata isolation and the deterministic selection, without outcomes.
    dev = list(records(ROOT / 'data/mmqa/MMQA_dev.jsonl.gz'))
    dev_resources = set().union(*(resources(q) for q in dev))
    dev_ids = {q['qid'] for q in dev}
    train = {q['qid']: q for q in records(Path(sources['train']['path']))}
    eligible = {qid for qid, q in train.items()
                if set(q['metadata']['modalities']) == {'text', 'image'}
                and qid not in dev_ids and not resources(q) & dev_resources}
    groups = sample['all_eligible_groups']
    assert set().union(*(set(v) for v in groups.values())) == eligible
    assert sum(map(len, groups.values())) == len(eligible)
    key = lambda x: hashlib.sha256((policy['seed'] + ':' + x).encode()).hexdigest()
    group_ids = sorted(groups, key=key)[:policy['target_resource_groups']]
    chosen = [min(groups[g], key=key) for g in group_ids]
    assert chosen == sample['qids']
    assert len(chosen) == 46 and sample['calibration'] == 11
    seen = set()
    for qid in chosen:
        current = resources(train[qid])
        assert not current & (seen | dev_resources)
        seen |= current
    qs = load(OUT / 'questions.json')
    assert [q['qid'] for q in qs] == chosen
    for i, q in enumerate(qs):
        assert q['split'] == ('calibration' if i < 11 else 'evaluation')
        assert q['question'] == train[q['qid']]['question']
    ranks = load(OUT / 'rankings.json')
    assert set(ranks) == set(chosen)
    text_ids = {d['id'] for d in load(OUT / 'text-catalog.json')}
    image_ids = {d['id'] for d in load(OUT / 'image-catalog.json')}
    for r in ranks.values():
        assert len(r['text']) == len(text_ids) and set(r['text']) == text_ids
        assert len(r['image_clip']) == len(image_ids) and set(r['image_clip']) == image_ids
    calibration = chosen[:11]
    # Fit and freeze ordinary baselines before inspecting evaluation support depths.
    depths = {q: support_depths(train[q], ranks[q]) for q in calibration}
    distributions = {}
    for source in ('text', 'image'):
        bins = [.5] * 13
        for d in depths.values():
            value = d[source]
            bins[min(value, 13)-1 if value is not None else 12] += 1
        distributions[source] = [v / sum(bins) for v in bins]
    baselines = {}
    for budget in policy['budgets']:
        optimum = best_shared_split([classify(d, budget, 2) for d in depths.values()], budget, 2)
        possible = [k for lo, hi in optimum['optimal_text_quota_intervals'] for k in range(lo, hi+1)]
        fitted_k = min(possible, key=lambda k: (abs(2*k-budget), k))
        presets = sorted({budget//2, budget//2-2, budget//2+2, 2, budget-2})
        baselines[str(budget)] = {
            'uniform': {'text': budget//2, 'image': budget//2},
            'trained_fixed': {'text': fitted_k, 'image': budget-fitted_k},
            'statistical_logcdf': statistical_quotas_with_floor(distributions, budget, 2),
            **{f'preset_{k}_{budget-k}': {'text': k, 'image': budget-k} for k in presets}}
    write('ordinary-baselines.json', baselines)
    write('baseline-fit-audit-only.json', {'calibration_qids': calibration,
        'n': 11, 'distributions': distributions, 'depth_horizon': 12,
        'dirichlet_per_bin': .5, 'evaluation_labels_used': False})
    depths.update({q: support_depths(train[q], ranks[q]) for q in chosen[11:]})
    rows = []; checks = 0; baseline_checks = 0
    for qid in chosen:
        support = {s: {r['doc_id'] for r in train[qid]['supporting_context'] if r['doc_part'] == s}
                   for s in ('text', 'image')}
        for budget in policy['budgets']:
            row = {'qid': qid, 'split': sample['splits'][qid], 'budget': budget,
                   'support_depths': depths[qid], **classify(depths[qid], budget, 2)}
            def covers(k):
                return support['text'] <= set(ranks[qid]['text'][:k]) and support['image'] <= set(ranks[qid]['image_clip'][:budget-k])
            successful = [k for k in range(2, budget-1) if covers(k)]
            assert row['uniform_covered'] == covers(budget//2)
            assert row['annotation_feasible'] == bool(successful)
            assert row['text_quota_interval_at_full_budget'] == ([min(successful), max(successful)] if successful else None)
            row['ordinary_coverage'] = {}
            for arm, quotas in baselines[str(budget)].items():
                assert sum(quotas.values()) == budget and min(quotas.values()) >= 2
                value = all(depths[qid][s] is not None and depths[qid][s] <= quotas[s] for s in support)
                assert value == covers(quotas['text'])
                row['ordinary_coverage'][arm] = value
                baseline_checks += 1
            rows.append(row); checks += 1
    summary = {}
    for split in ('calibration', 'evaluation'):
        summary[split] = {}
        for budget in policy['budgets']:
            subset = [r for r in rows if r['split'] == split and r['budget'] == budget]
            result = summarize(subset, budget, 2)
            result['ordinary_coverage'] = {a: sum(r['ordinary_coverage'][a] for r in subset)
                for a in baselines[str(budget)]}
            result['ordinary_quotas'] = baselines[str(budget)]
            assert sum(result['categories'].values()) == result['n']
            summary[split][str(budget)] = result
    write('support-depths-audit-only.json', depths)
    write('coverage-rows-audit-only.json', rows)
    write('summary.json', summary)
    write('opportunities-audit-only.json', [dict(r, question=train[r['qid']]['question'],
        not_for_model_input=True) for r in rows if r['category'] == 'allocation_opportunity'])
    for path, digest in load(OUT / 'audit-protocol.json')['code_hashes'].items():
        assert sha(Path(path)) == digest
    write('execution-audit.json', {'questions': len(chosen), 'calibration': 11, 'evaluation': 35,
        'independent_prefix_checks': checks, 'ordinary_coverage_checks': baseline_checks,
        'sample_reselected': False, 'all_dev_metadata_resources_excluded': True,
        'pairwise_selected_metadata_resources_disjoint': True,
        'input_and_code_hashes_verified': True, 'llm_calls': 0,
        'scope': 'Native text/image MMQA train questions; common table outside prefix slots; annotation coverage, not QA accuracy; no dynamic controller tested.'})
    print(json.dumps(summary['evaluation'], ensure_ascii=False))


if __name__ == '__main__':
    main()
