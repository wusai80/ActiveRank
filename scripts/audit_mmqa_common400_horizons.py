"""Offline, label-based horizon ceilings; never select candidates for inference.

Run from anywhere with Python 3. Uses only stdlib and frozen local artifacts.
Writes a separate diagnostic directory; does not modify experiment artifacts.
"""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]
HORIZONS = (36, 60, 100, 200)
SOURCES = ('text', 'image')
COHORTS = {'original100_reconciled': 'old100-common400', 'fresh300': 'validation300'}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path,
                        default=ROOT / 'outputs/mmqa-common400-horizon-audit-20261202')
    args = parser.parse_args()
    hashes = {}

    def load(path):
        hashes[str(path.relative_to(ROOT))] = sha(path)
        return json.loads(path.read_text())

    combined = ROOT / 'outputs/mmqa-common400-results-20261130'
    previous = load(combined / 'results400.json')
    previous_summary = load(combined / 'summary.json')
    wanted = {r['qid'] for r in previous}
    assert len(previous) == len(wanted) == 400
    gold_path = ROOT / 'data/mmqa/MMQA_train.jsonl.gz'
    hashes[str(gold_path.relative_to(ROOT))] = sha(gold_path)
    with gzip.open(gold_path, 'rt') as f:
        gold = {q['qid']: q for line in f
                if (q := json.loads(line))['qid'] in wanted}
    assert set(gold) == wanted
    resources = {}
    for cohort, stem in COHORTS.items():
        pool = ROOT / f'outputs/mmqa-{stem}-pool-20261130'
        run = ROOT / f'outputs/mmqa-{stem}-run-20261130'
        ranks = load(pool / 'rankings.json')
        lock = load(pool / 'rankings-lock.json')
        assert sha(pool / 'rankings.json') == lock['rankings_sha256']
        assert set(ranks) == {r['qid'] for r in previous if r['cohort'] == cohort}
        resources[cohort] = (ranks, run)

    rows = []
    for old in previous:
        qid, cohort = old['qid'], old['cohort']
        all_ranks, run = resources[cohort]
        rank_lists = {'text': all_ranks[qid]['text'],
                      'image': all_ranks[qid]['image_clip']}
        assert {s: len(v) for s, v in rank_lists.items()} == {'text': 8819, 'image': 4412}
        assert all(len(v) == len(set(v)) for v in rank_lists.values())
        indices = {s: {did: i for i, did in enumerate(ds, 1)}
                   for s, ds in rank_lists.items()}
        support = {s: {e['doc_id'] for e in gold[qid]['supporting_context']
                       if e['doc_part'] == s} for s in SOURCES}
        assert all(support.values()), 'Expected both text and image supports'
        terminal = load(run / 'terminal' / f'{qid}.json')
        comp = load(run / 'comparator-plans' / f'{qid}.json')
        initial = {s: set(rank_lists[s][:2]) for s in SOURCES}
        cp_ids = terminal['checkpoint_paid']
        checkpoint = {}
        if cp_ids is None:
            assert terminal['no_feedback_reason'] == 'shared_initial_failure'
            checkpoint = initial
        else:
            for s in SOURCES:
                byid = {r['id']: r for r in comp['timeline'][s]}
                checkpoint[s] = {byid[rid]['doc_id'] for rid in cp_ids[s]}
                assert len(checkpoint[s]) == len(cp_ids[s])
                assert initial[s] <= checkpoint[s]
                for rid in cp_ids[s]:
                    r = byid[rid]
                    assert indices[s][r['doc_id']] == r['rank'] == int(rid[1:])
        cp_size = sum(map(len, checkpoint.values()))
        assert cp_size == (8 if terminal['feedback_calls'] else 4)
        cost_initial = sum(len(initial[s] | support[s]) for s in SOURCES)
        cost_checkpoint = sum(len(checkpoint[s] | support[s]) for s in SOURCES)
        evidence = {s: [dict(doc_id=d, rank=indices[s].get(d))
                        for d in sorted(support[s], key=lambda d: (indices[s].get(d, 10**9), d))]
                    for s in SOURCES}
        missing = {s: sorted(support[s] - indices[s].keys()) for s in SOURCES}
        full = not any(missing.values())
        max_rank = {s: max((e['rank'] for e in evidence[s]), default=0)
                    if not missing[s] else None for s in SOURCES}
        required_horizon = max(max_rank.values()) if full else None
        results = {}
        for h in HORIZONS:
            available = {s: all(e['rank'] is not None and e['rank'] <= h
                                for e in evidence[s]) for s in SOURCES}
            covered = all(available.values())
            results[str(h)] = dict(raw_pool_covers=covered,
                source_covers=available,
                b30_oracle_keep_initial=covered and cost_initial <= 30,
                b30_oracle_keep_checkpoint=covered and cost_checkpoint <= 30,
                missing_evidence_count=sum(e['rank'] is None or e['rank'] > h
                    for es in evidence.values() for e in es))
        assert results['36']['raw_pool_covers'] == old['raw_pool_covers'], qid
        assert all(a <= b for a, b in zip(
            [results[str(h)]['raw_pool_covers'] for h in HORIZONS],
            [results[str(h)]['raw_pool_covers'] for h in HORIZONS][1:]))
        rows.append(dict(qid=qid, cohort=cohort, index=old['index'],
            question=gold[qid]['question'], evidence=evidence,
            required_horizon=required_horizon, max_rank_by_source=max_rank,
            missing_from_full_ranking=missing, full_ranking_covers=full,
            initial_doc_ids={s: sorted(v) for s, v in initial.items()},
            checkpoint_doc_ids={s: sorted(v) for s, v in checkpoint.items()},
            checkpoint_paid=cp_size, checkpoint_is_initial_failure_fallback=cp_ids is None,
            min_selected_keep_initial=cost_initial,
            min_selected_keep_checkpoint=cost_checkpoint,
            min_prefix_budget_keep_checkpoint=sum(max(max_rank[s],
                max(indices[s][d] for d in checkpoint[s])) for s in SOURCES) if full else None,
            current_ease_covers=old['outcomes']['joint_dynamic'],
            current_eligible_pool_covers=old['eligible_pool_covers'], horizons=results))

    def summarize(rs):
        horizons = []
        for h in HORIZONS:
            new = [r for r in rs if r['horizons'][str(h)]['raw_pool_covers']
                   and not r['horizons']['36']['raw_pool_covers']]
            blockers = Counter('+'.join(s for s in SOURCES
                if not r['horizons']['36']['source_covers'][s]) for r in new)
            horizons.append(dict(horizon=h,
                raw_pool_complete=sum(r['horizons'][str(h)]['raw_pool_covers'] for r in rs),
                oracle_b30_keep_initial=sum(r['horizons'][str(h)]['b30_oracle_keep_initial'] for r in rs),
                oracle_b30_keep_checkpoint=sum(r['horizons'][str(h)]['b30_oracle_keep_checkpoint'] for r in rs),
                additional_complete_vs_h36=len(new), newly_reachable_h36_blockers=dict(blockers),
                source_complete={s: sum(r['horizons'][str(h)]['source_covers'][s] for r in rs) for s in SOURCES},
                max_selected_to_cover_new_keep_checkpoint=max((r['min_selected_keep_checkpoint'] for r in new), default=0)))
        bands = Counter()
        for r in rs:
            depth = r['required_horizon']
            band = ('missing_from_full_ranking' if depth is None else
                    next((f'<= {h}' for h in HORIZONS if depth <= h), '> 200'))
            bands[band] += 1
        return dict(questions=len(rs), horizons=horizons, disjoint_required_horizon_bands=dict(bands),
            full_ranking_complete=sum(r['full_ranking_covers'] for r in rs),
            missing_support_records={s: sum(len(r['missing_from_full_ranking'][s]) for r in rs) for s in SOURCES},
            max_gold_records=max(sum(map(len,r['evidence'].values())) for r in rs),
            min_selected_keep_checkpoint=dict(maximum=max(r['min_selected_keep_checkpoint'] for r in rs),
                mean=statistics.mean(r['min_selected_keep_checkpoint'] for r in rs)),
            checkpoint_sizes=dict(Counter(r['checkpoint_paid'] for r in rs)),
            current_ease_complete=sum(r['current_ease_covers'] for r in rs))

    overall = summarize(rows)
    assert overall['horizons'][0]['raw_pool_complete'] == previous_summary['raw_pool_ceiling'] == 168
    assert overall['current_ease_complete'] == previous_summary['coverage']['joint_dynamic'] == 138
    summary = dict(overall=overall, cohorts={c: summarize([r for r in rows if r['cohort'] == c]) for c in COHORTS},
        validation=dict(all_400_h36_labels_match_previous_results=True,
            frozen_ranking_hashes_verified=True, checkpoint_record_mappings_verified=True,
            ranking_lengths_and_unique_ids_verified=True, monotonic_horizon_coverage=True),
        llm_calls=0)
    protocol = dict(script_sha256=sha(Path(__file__)), input_hashes=hashes,
        horizons=list(HORIZONS), budget=30, llm_calls=0,
        definitions=[
            'H is raw rank depth per source, not selected-record budget or number of LLM previews.',
            'Raw pools bypass filtering only to measure availability ceilings. Existing filters and selections are unchanged.',
            'Official text/image supports are required jointly; the shared background table is excluded from the paid source budget.',
            'Exact doc_id matches only; no alias credit or assumed alternative supports.',
            'Oracle minimum = sum across sources of |mandatory retained records UNION official support records|.',
            'Initial retention is first two raw records per source; checkpoint retention uses frozen checkpoint_paid (8), or initial four when no feedback occurred.',
            'Initial-failure cases retain the four actually observed records, not the 30-record fallback selection; this is a counterfactual feasibility ceiling, not a replay of fallback behavior.',
            'Oracle ignores future filtering, metadata informativeness and controller error. It is not achievable method coverage or answer accuracy.',
            'Observed H36 checkpoint is reused for comparability; an expanded-horizon run could take a different checkpoint.',
            'Labels are used only in this offline diagnostic, never written to inference inputs.',
            'The two cohorts remain separately reported; this is exploratory analysis of exposed questions.'])
    lines = ['EASE: offline raw-ranking horizon audit', '', 'No new LLM calls. B30 unchanged.',
             'H = maximum raw rank accessible in EACH source; all ceilings require every annotated text/image support.', '',
             'H      raw complete     B30 + initial     B30 + checkpoint     gain vs H36']
    for x in overall['horizons']:
        n = x['raw_pool_complete']
        lines.append(f"{x['horizon']:<6} {n}/400 ({n/4:.2f}%)      {x['oracle_b30_keep_initial']:<17} {x['oracle_b30_keep_checkpoint']:<20} +{x['additional_complete_vs_h36']}")
    lines += ['', 'By cohort:']
    for c, s in summary['cohorts'].items():
        lines.append(c + ': ' + ', '.join(f"H{x['horizon']}={x['raw_pool_complete']}/{s['questions']}" for x in s['horizons']))
    lines += ['', 'Disjoint required-horizon bands: '+json.dumps(overall['disjoint_required_horizon_bands']),
              'Full-ranking coverage: '+str(overall['full_ranking_complete'])+'/400',
              'Maximum retained-checkpoint + gold union: '+str(overall['min_selected_keep_checkpoint']['maximum'])+' records.',
              'Current measured EASE H36 coverage stays 138/400. Expanded-horizon values are ORACLE CEILINGS ONLY.', '',
              'Newly reachable examples (ordered by required horizon; diagnostic, not model successes):']
    examples = sorted((r for r in rows if r['required_horizon'] is not None and 36 < r['required_horizon'] <= 60),
                      key=lambda r:(r['required_horizon'],r['qid']))[:8]
    for r in examples:
        lines += [f"{r['cohort']} #{r['index']} {r['qid']}: {r['question']}",
                  '  gold ranks='+str({s:[e['rank'] for e in r['evidence'][s]] for s in SOURCES})+
                  '; minimum retained-checkpoint + gold='+str(r['min_selected_keep_checkpoint'])]
    lines += ['', 'Interpretation / limitations:'] + protocol['definitions']
    args.out.mkdir(parents=True, exist_ok=False)
    for name, value in [('summary.json',summary),('per-question.json',rows),('protocol.json',protocol)]:
        (args.out/name).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
    (args.out/'report.txt').write_text('\n'.join(lines)+'\n')
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
