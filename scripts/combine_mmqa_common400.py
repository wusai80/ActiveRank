"""Combine sealed common-corpus results, retaining original100/fresh300 strata."""
from collections import Counter
import fcntl
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from evaluate_gme_baseline131 import paired
from mmqa_gpt_native_transport import sha, write

OUT = ROOT / 'outputs/mmqa-common400-results-20261130'
OLD = ROOT / 'outputs/mmqa-old100-common400-run-20261130'
NEW = ROOT / 'outputs/mmqa-validation300-run-20261130'
load = lambda p: json.loads(p.read_text())


def status(stage, **extra):
    tmp = OUT / 'status.next.json'
    tmp.write_text(json.dumps(dict(stage=stage, updated_unix=time.time(), **extra), indent=2) + '\n')
    tmp.replace(OUT / 'status.json')


def main():
    OUT.mkdir(exist_ok=True)
    with (OUT / 'combine.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert not (OUT / 'summary.json').exists()
        status('waiting_for_both_scored_batches')
        while not all((p / 'summary.json').exists() for p in (OLD, NEW)):
            for p in (OLD, NEW):
                state = load(p / 'status.json')
                if state['status'] == 'blocked':
                    status('blocked', source=str(p), error=state.get('error'))
                    return
                fp = p / 'evaluation-finalizer-status.json'
                if fp.exists() and load(fp)['stage'] == 'evaluation_failed_no_retry':
                    status('blocked', source=str(p), error='Batch evaluator failed')
                    return
            time.sleep(20)
        a, b = load(OLD / 'summary.json'), load(NEW / 'summary.json')
        assert a['questions'] == 100 and b['questions'] == 300
        pa, pb = load(OLD / 'protocol.json'), load(NEW / 'protocol.json')
        for key in ('model', 'effort', 'config', 'needs_prompt', 'parameter_prompt', 'aggregation_prompt',
                    'total_paid_budget', 'metadata_horizon', 'initial_depths', 'checkpoint_paid'):
            assert pa[key] == pb[key], key
        pools = [ROOT / 'outputs/mmqa-old100-common400-pool-20261130',
                 ROOT / 'outputs/mmqa-validation300-pool-20261130']
        corpus_hashes = {}
        for name in ('text-catalog.json', 'image-catalog.json', 'image-receipts.json',
                     'image-embeddings.json', 'asset-quality.json'):
            assert sha(pools[0] / name) == sha(pools[1] / name), name
            corpus_hashes[name] = sha(pools[0] / name)
        rows = [dict(r, cohort='original100_reconciled') for r in load(OLD / 'results100.json')]
        rows += [dict(r, cohort='fresh300') for r in load(NEW / 'results300.json')]
        assert len(rows) == len({r['qid'] for r in rows}) == 400
        for i, r in enumerate(rows, 1):
            r['combined_index'] = i
        contracts = [load(p / 'evaluation-contract.json') for p in (OLD, NEW)]
        tables = dict(contracts[0]['table_groups'], **contracts[1]['table_groups'])
        groups = [tables[r['qid']] for r in rows]
        methods = list(rows[0]['outcomes'])
        assert all(set(r['outcomes']) == set(methods) for r in rows)
        coverage = {m: sum(r['outcomes'][m] for r in rows) for m in methods}
        stats = {m: dict(coverage=coverage[m]/400,
            macro_evidence_recall=sum(r['details'][m]['recall'] for r in rows)/400,
            selected_total=sum(r['details'][m]['selected_count'] for r in rows),
            mean_selected=sum(r['details'][m]['selected_count'] for r in rows)/400) for m in methods}
        logical = Counter(a['usage']) + Counter(b['usage'])
        incremental = Counter(a['incremental_usage']) + Counter(b['usage'])
        comparisons = ('equal_fixed_prefix', 'best_global_fixed_prefix', 'llm_initial_fixed_prefix',
                       'gme_fixed_top30', 'gme_adaptive_k', 'gme_raw_fixed_top30', 'gme_raw_adaptive_k')
        summary = dict(questions=400, context_cap=30, metadata_horizon=36,
            coverage=coverage, stats=stats,
            paired=[paired(rows, 'joint_dynamic', name, groups) for name in comparisons],
            eligible_pool_ceiling=sum(r['eligible_pool_covers'] for r in rows),
            raw_pool_ceiling=sum(r['raw_pool_covers'] for r in rows),
            unique_tables=len(set(groups)),
            logical_usage=dict(logical), incremental_usage=dict(incremental),
            fresh_generation_calls=a['new_generation_calls']+b['valid_model_calls'],
            cached_generation_calls=a['cached_model_calls'],
            cohorts={name: dict(questions=s['questions'], coverage=s['coverage'], stats=s['stats'])
                     for name, s in [('original100_reconciled', a), ('fresh300', b)]},
            shared_corpus_hashes=corpus_hashes, answer_accuracy_measured=False,
            qualification='400 unique official-train questions on one frozen corpus and method. Includes100 previously evaluated questions reconciled after corpus expansion and300 fresh questions. Cohort breakdown retained; not an official held-out test.',
            source_summary_hashes={str(p/'summary.json'): sha(p/'summary.json') for p in (OLD, NEW)})
        write(OUT / 'results400.json', rows)
        write(OUT / 'summary.json', summary)
        status('complete', questions=400, coverage=coverage)


if __name__ == '__main__':
    main()
