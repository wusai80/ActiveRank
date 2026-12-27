"""Four additional label-selected diagnostic queries; frozen bound-endpoint transfer.
B12/B16, shared Kimi states, unchanged original queues and horizon12.
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import mmqa_kimi_new6_v2 as app
import mmqa_budget_headroom34 as audit
from activeprobe.statistical_budget_floor import statistical_quotas_with_floor
from activeprobe.conditioned_bound_prefix_plan import plan_static as bound_plan

load, write, tree = app.load, app.write, app.tree
def sha(path):
    return app.sha(Path(path))
e, base, parent = app.e, app.base, app.parent
OUT = ROOT / 'outputs/mmqa-bound-transfer4-20261122'
SELECTION = OUT / 'pool-audit-and-selection.json'
BUDGETS = (12, 16)


def jid(stage, index):
    return f'U{index:02d}{"N" if stage == "needs" else stage}'


def packet(stage, index, qid, payload, files, prompt):
    app.OUT = OUT
    app.job_id = jid
    return app.make_packet(stage, index, qid, payload, files, prompt)


def config():
    return load(OUT / 'allocator-config.json')


def prepare():
    assert not (OUT / 'protocol.json').exists()
    for name, digest in load(audit.OUT / 'report-delivery-manifest.json').items(): assert sha(audit.OUT / name) == digest
    chosen = load(SELECTION)['qids']
    assert len(chosen) == len(set(chosen)) == 4
    write(OUT / 'sample-lock.json', {'qids': chosen, 'selection_source': str(SELECTION),
          'label_selected_diagnostic': True, 'representative_population_estimate': False})
    original = load(parent.ORIGINAL)
    write(OUT / 'rankings.json', {q: original[q] for q in chosen})
    qs = {q['qid']: q for q in parent.records(parent.DEV) if q['qid'] in chosen}
    tids = {q['metadata']['table_id'] for q in qs.values()}
    tables = {t['id']: parent.table_data(t) for t in parent.records(parent.FILES['table']) if t['id'] in tids}
    common = {q: tables[qs[q]['metadata']['table_id']] for q in chosen}
    write(OUT / 'common-tables.json', common)
    cfg = load(app.CONFIG); cfg['metadata_horizon'] = 12
    write(OUT / 'allocator-config.json', cfg)
    # Fit only outside every selected resource group, including unselected peers.
    depth_rows = [r for r in load(audit.OUT / 'rows-audit-only.json') if r['method'] == 'original' and r['budget'] == 8 and r['floor'] == 2]
    test_groups = {r['group'] for r in depth_rows if r['qid'] in chosen}
    train = [r for r in depth_rows if r['group'] not in test_groups]
    assert not test_groups & {r['group'] for r in train}
    distributions = {}
    for source in ('text', 'image'):
        bins = [.5] * 13
        for row in train:
            d = row['support_depths'][source]
            bins[min(d, 13)-1 if d is not None else 12] += 1
        distributions[source] = [v / sum(bins) for v in bins]
    baselines = {}
    for budget in BUDGETS:
        classified = [audit.classify(r['support_depths'], budget, 2) for r in train]
        optimum = audit.best_shared_split(classified, budget, 2)
        possible = [k for lo, hi in optimum['optimal_text_quota_intervals'] for k in range(lo, hi+1)]
        k = min(possible, key=lambda k: (abs(2*k-budget), k))
        static = [budget//2, budget//2-2, budget//2+2, 2, budget-2]
        arms = {f'fixed_{k}_{budget-k}': {'text': k, 'image': budget-k} for k in static}
        arms['trained_fixed'] = {'text': k, 'image': budget-k}
        arms['statistical_logcdf'] = statistical_quotas_with_floor(distributions, budget, 2)
        baselines[str(budget)] = arms
    write(OUT / 'ordinary-baselines.json', baselines)
    write(OUT / 'baseline-fit-audit-only.json', {'train_qids': [r['qid'] for r in train], 'train_groups': sorted({r['group'] for r in train}),
          'excluded_groups': sorted(test_groups), 'train_n': len(train), 'dirichlet_per_bin': .5, 'depth_horizon': 12,
          'distributions': distributions, 'fit_uses_test_group_labels': False, 'not_for_model_input': True})
    needs_prompt = app.c.prompt() + '\nThis planning stage only supplies needs to separate B12/B16 allocation decisions on these SAME original queues. Its quota proposal is discarded. No query rewriting. No statistical prior is supplied; do not invent recovery probabilities.\n'
    parameter_prompt = app.PARAMETER_PROMPT_V2 + '''
These are unchanged original-query BM25/CLIP queues, not need-query rerankings.
No query rewriting occurs. The separate program uses reciprocal original rank
61/(60+rank), zero beyond30, as a generic retrieval prior for every allowed need
in that source. It is not a visual relevance score or measured need match.
Only your semantic state and ordinal parameters vary. Metadata horizon is12
for BOTH budget conditions; titles beyond reachable prefixes remain cues only.
''' + '\nSeparate final reader contract:\n' + e.READER
    e.RANKS = OUT / 'rankings.json'
    questions = []
    for index, qid in enumerate(chosen, 1):
        q = {'index': index, 'qid': qid, 'question': qs[qid]['question']}; questions.append(q)
        data, files, _ = e.evidence(qid, {'text': 2, 'image': 2})
        data.update(question=q['question'], reader_candidate_budget=8, common_table_is_fixed_background=True,
                    observed_candidate_depths={'text': 2, 'image': 2}, statistical_reference={'available': False, 'reason': 'No prior supplied to LLM.'})
        data['documents'].append(base.table_record(common[qid])); base.check_table(data, common[qid])
        packet('needs', index, qid, data, files, needs_prompt)
    code = list((ROOT / 'activeprobe').glob('*.py')) + list((ROOT / 'scripts').glob('*.py'))
    code += list((ROOT / 'skills/evidence-needs-planning/references').glob('*.md'))
    inputs = [SELECTION, audit.OUT / 'report-delivery-manifest.json', parent.ORIGINAL, parent.DEV, parent.FILES['table'],
              e.CATALOG, e.ASSETS / 'image-catalog.json', e.ASSETS / 'image-receipts.json']
    write(OUT / 'protocol.json', {'questions': questions, 'budgets': list(BUDGETS), 'model': 'Local Kimi App K3.1 Pro / 进阶',
          'max_tasks': 12, 'max_attempts': 12, 'reader_calls': 0, 'dynamic_updates': False,
          'parameter_prompt': parameter_prompt, 'needs_prompt': needs_prompt,
          'scope': 'All4 remaining B12/B16 allocation-opportunity queries in groups disjoint from prior42; label-selected diagnostic, not representative holdout. Both budgets on all4; horizon12 unchanged even for deeper support.',
          'algorithm': 'Original BM25/CLIP queues frozen; original-rank prior for all allowed needs; existing corrected static planner and equal-weight head; initial2each, native C01 outside cap, horizon12 metadata identical title scope atB12/B16.',
          'llm_comparison': 'Default old head, LLM old head and LLM bound-endpoint head share identical budget-specific Kimi state. Only the last comparison changes candidate endpoints. Default arm uses LLM state.',
          'ordinary_baselines': 'Five preregistered fixed splits/budget, training-group-only best shared split, existing greedy log-CDF with initial floor2 and Dirichlet0.5. No ordinary baseline uses test groups for fitting.',
          'gate': 'First2 needs tasks, schema and visible-image receipts only; no coverage-dependent gate.',
          'failure': 'No repair, replacement, resubmission or semantic retry. Dependent stages skipped on failure; assigned denominator remains4 per arm/budget.',
          'evaluation': 'Score locked predictions after all tasks terminal. Selection labels already known, kept out of all model packets. Coverage of official support, not QA correctness.',
          'cost': 'Record selected raw records separately from repeated planning previews, fixed C01 and metadata. App exact billed tokens unavailable. No monetary saving claim.',
          'code': {str(p): sha(p) for p in code}, 'inputs': {str(p): sha(p) for p in inputs}})
    write(OUT / 'prepared-manifest.json', tree(OUT))
    print(json.dumps({'questions': questions, 'baseline_training_questions': len(train), 'baselines': baselines, 'max_tasks': 12}, ensure_ascii=False))


def verify():
    p = load(OUT / 'protocol.json')
    for section in ('code', 'inputs'):
        for filename, digest in p[section].items(): assert sha(filename) == digest, filename
    for filename, digest in load(OUT / 'prepared-manifest.json').items(): assert sha(OUT / filename) == digest, filename
    for file in (OUT / 'job-index').glob('*.json'):
        job = load(file)
        for name, digest in job['input_hashes'].items(): assert sha(OUT / 'jobs' / job['job'] / name) == digest
    return p


def features(payload, requirements):
    result = {}
    for source, rows in payload['cheap_metadata_preview']['sources'].items():
        result[source] = [{'rank': row['rank'], 'title': row['title'], 'table_match_count': row['table_match_count'],
            'title_mentioned_in_question': row['title_mentioned_in_question'], 'same_title_as_observed': row['same_title_as_observed'],
            'need_affinities': {r['id']: 61/(60+row['rank']) if row['rank'] <= 30 else 0.0 for r in requirements if source in r['sources']}} for row in rows]
    return result


def collect():
    verify(); statuses = []
    for file in sorted((OUT / 'job-index').glob('*.json')):
        job = load(file); key, qid, stage = job['job'], job['qid'], job['stage']
        folder = OUT / 'jobs' / key; valid = OUT / 'validated' / f'{key}.json'; failed = OUT / 'failures' / f'{key}.json'
        if valid.exists():
            v = load(valid)
            assert sha(folder / 'result.json') == v['result_sha256']
            assert sha(folder / 'visual-receipt.json') == v['receipt_sha256']
            statuses.append({'job': key, 'status': 'valid'}); continue
        if failed.exists(): statuses.append(load(failed)); continue
        if not (OUT / 'ui-completions' / f'{key}.json').exists():
            statuses.append({'job': key, 'status': 'awaiting_ui', 'outputs_exist': (folder / 'result.json').exists()}); continue
        try:
            receipt = load(folder / 'visual-receipt.json')
            assert set(receipt) == {'images'} and len(receipt['images']) == 2
            assert {r['image_id'] for r in receipt['images']} == {'I01', 'I02'}
            for row in receipt['images']:
                assert set(row) == {'image_id', 'visible_observation'} and isinstance(row['visible_observation'], str) and 0 < len(row['visible_observation'].split()) <= 25
            data, response = load(folder / 'input.json'), load(folder / 'result.json')
            if stage == 'needs':
                validation = app.validate_conditional_response(response, data)
                write(OUT / 'needs' / f'{qid}.json', {'response': response, 'validation': validation})
            else:
                budget = int(stage[1:]); preview = features(data, data['frozen_requirements'])
                state, parameters = app.parse_parameters_v2(data, response, preview, config())
                plans = {}; ranks = load(OUT / 'rankings.json')[qid]
                for arm, params, planner in [('llm_state_default', app.fixed_parameters(state), app.plan_static), ('llm_parameters', parameters, app.plan_static), ('bound_parameters', parameters, bound_plan)]:
                    plan = planner(state, params, preview, config()); plans[arm] = {'parameters': params, 'plan': plan}
                    if plan['action'] != 'review':
                        k = plan['quotas']; assert min(k.values()) >= 2 and sum(k.values()) <= budget
                        plans[arm]['selected_ids'] = ranks['text'][:k['text']] + ranks['image_clip'][:k['image']]
                write(OUT / 'allocations' / str(budget) / f'{qid}.json', {'qid': qid, 'state': state, 'preview': preview, 'plans': plans})
            record = {'job': key, 'qid': qid, 'stage': stage, 'status': 'valid', 'result_sha256': sha(folder / 'result.json'), 'receipt_sha256': sha(folder / 'visual-receipt.json')}
            write(valid, record); statuses.append(record)
        except Exception as exc:
            record = {'job': key, 'qid': qid, 'stage': stage, 'status': 'failed', 'error_type': type(exc).__name__, 'error': str(exc)}
            write(failed, record); statuses.append(record)
    (OUT / 'collection-status.json').write_text(json.dumps(statuses, indent=2) + '\n')
    print(json.dumps(statuses))


def parameters():
    p = verify(); e.RANKS = OUT / 'rankings.json'
    ranks = load(e.RANKS); tables = load(OUT / 'common-tables.json')
    catalogs = {'text': {d['id']: d for d in load(e.CATALOG) if d['library'] == 'text'}, 'image': {d['id']: d for d in load(e.ASSETS / 'image-catalog.json')}}
    jobs = []
    for q in p['questions']:
        n, qid = q['index'], q['qid']; initial = jid('needs', n)
        assert (OUT / 'validated' / f'{initial}.json').exists() or (OUT / 'failures' / f'{initial}.json').exists()
        if not (OUT / 'needs' / f'{qid}.json').exists(): continue
        req = load(OUT / 'needs' / f'{qid}.json')['response']['requirements']
        for budget in BUDGETS:
            stage = f'P{budget:02d}'
            if (OUT / 'job-index' / f'{jid(stage,n)}.json').exists(): continue
            data, files, _ = e.evidence(qid, {'text': 2, 'image': 2})
            data['documents'].append(base.table_record(tables[qid])); base.check_table(data, tables[qid])
            order = {'text': ranks[qid]['text'], 'image': ranks[qid]['image_clip']}
            preview = app.make_preview(order, catalogs, {'text': 2, 'image': 2}, budget, q['question'], tables[qid], horizon=12)
            data.update(question=q['question'], frozen_requirements=req, observed_prefix_depths={'text': 2, 'image': 2}, total_candidate_budget=budget,
                queue_lengths={s: len(v) for s, v in order.items()}, cheap_metadata_preview=preview,
                budget_ledgers={'raw_evidence': {'limit': budget, 'consumed': 4, 'remaining': budget-4}, 'routing_metadata': app.metadata_ledger(preview)})
            data['native_title_catalog'] = app.binding_catalog(data)
            jobs.append(packet(stage, n, qid, data, files, p['parameter_prompt']))
    print(json.dumps({'parameter_jobs': jobs}))


def evaluate():
    p = verify()
    for q in p['questions']:
        n = q['index']
        if (OUT / 'failures' / f'{jid("needs", n)}.json').exists(): continue
        for b in BUDGETS:
            job = jid(f'P{b:02d}', n)
            assert (OUT / 'validated' / f'{job}.json').exists() or (OUT / 'failures' / f'{job}.json').exists()
    write(OUT / 'inference-lock.json', tree(OUT))
    qs = {q['qid']: q for q in parent.records(parent.DEV)}
    ranks = load(OUT / 'rankings.json'); baseline = load(OUT / 'ordinary-baselines.json'); rows = []
    for b in BUDGETS:
        for q in p['questions']:
            qid = q['qid']; quotas = deepcopy(baseline[str(b)])
            path = OUT / 'allocations' / str(b) / f'{qid}.json'
            plans = load(path)['plans'] if path.exists() else {}
            for arm in ('llm_state_default', 'llm_parameters', 'bound_parameters'):
                plan = plans.get(arm, {}).get('plan', {})
                quotas[arm] = plan.get('quotas') if plan.get('action') != 'review' else None
            for arm, quota in quotas.items():
                rows.append({'qid': qid, 'budget': b, 'arm': arm, 'quotas': quota, **parent.coverage(qs[qid], ranks[qid], quota, b)})
    summary = {str(b): {arm: dict(parent.summarize([r for r in rows if r['budget'] == b and r['arm'] == arm]),
        selected_raw_records=sum(sum(r['quotas'].values()) for r in rows if r['budget'] == b and r['arm'] == arm and r['quotas'] is not None)) for arm in baseline[str(b)] | {'llm_state_default': {}, 'llm_parameters': {}, 'bound_parameters': {}}} for b in BUDGETS}
    write(OUT / 'evaluation/results.json', rows); write(OUT / 'evaluation/summary.json', summary)
    write(OUT / 'delivery-manifest.json', tree(OUT))
    print(json.dumps(summary))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('command', choices=['prepare', 'collect', 'parameters', 'evaluate', 'verify'])
    globals()[parser.parse_args().command]()
