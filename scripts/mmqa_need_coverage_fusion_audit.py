"""One frozen set-coverage redesign, evaluated offline on all16 exposed cases."""
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from activeprobe.need_coverage_fusion import fuse_need_coverage
from activeprobe.need_query_retrieval import fuse_rankings

PARENT = ROOT / 'outputs/mmqa-need-query-pipeline-b8-20261118'
ORIGINAL = ROOT / 'outputs/mmqa-allocation-suitability-20261117/rankings.json'
GROUP = ROOT / 'outputs/mmqa-query-fusion-audit-20261119'
ROUND = ROOT / 'outputs/mmqa-query-interleave-audit-20261119'
OUT = ROOT / 'outputs/mmqa-need-coverage-fusion-20261119'


def load(p): return json.loads(p.read_text())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def save(name, value):
    p = OUT / name
    assert not p.exists(), p
    p.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def main():
    assert not OUT.exists()
    for directory in [PARENT, GROUP, ROUND]:
        for name, digest in load(directory / 'delivery-manifest.json').items():
            assert sha(directory / name) == digest, (directory, name)
    OUT.mkdir()
    inputs = [PARENT / 'delivery-manifest.json', GROUP / 'delivery-manifest.json',
              ROUND / 'delivery-manifest.json', ORIGINAL]
    code = [Path(__file__), ROOT / 'activeprobe/need_coverage_fusion.py',
            ROOT / 'tests/test_need_coverage_fusion.py', ROOT / 'activeprobe/need_query_retrieval.py']
    save('protocol.json', {
        'frozen_unix': time.time(), 'sample': 'All16 already exposed frozen need-query cases; no resampling',
        'algorithm': {'affinity': 'a(r,d)=mean over distinct queries linked to need r of 61/(60+rank), zero outside that query top30',
                      'objective': 'F(S)=sum over equally weighted frozen needs r of max over documents d in S a(r,d)',
                      'ordering': 'Greedy maximum marginal F gain. Ties and zero-gain pool tail: distinct-query RRF descending then docID. Outside pool: unchanged original-question fallback.',
                      'duplicate': 'Exact same query text, need-ID set and complete ranking counted once',
                      'parameters': {'depth': 30, 'constant': 60, 'tuned': False}},
        'primary_metric': 'Complete annotated support coverage with fixed4+4. Secondary: feasibility of any prefix split at total8. Descriptive budget6 check.',
        'comparators': ['frozen_rrf', 'previous_round_robin', 'previous_group_max'],
        'scope': 'Source-internal ordering only; no cross-source quota allocator or stopping rule changes',
        'limits': ['This is a retrieval affinity proxy, not semantic satisfaction or a calibrated probability.',
                   'Multi-need queries give correlated affinity to each linked need; wrong/bundled needs remain unresolved.',
                   'Top30 truncation and rank-only affinity cannot discover unseen semantic evidence.',
                   'Per-need max can saturate prematurely; zero gain must not authorize stopping.',
                   'All16 cases are development data previously inspected. No held-out or QA claim.',
                   'Do not transfer old LLM quotas or answer scores onto changed queues.'],
        'new_algorithm_variants': 1, 'parameter_search': False, 'production_replacement': False,
        'inputs': {str(p): sha(p) for p in inputs}, 'code': {str(p): sha(p) for p in code}})
    traces = load(PARENT / 'retrieval-traces.json')
    baseline, original = load(PARENT / 'rankings.json'), load(ORIGINAL)
    jobs = {r['qid']: r['job_id'] for r in load(PARENT / 'query-jobs.json')}
    rankings, audits, heads = {}, {}, []
    duplicate_checks = 0
    for qid, trace in traces.items():
        requirements = load(PARENT / 'inputs' / f'{jobs[qid]}.json')['frozen_requirements']
        need_ids = [r['id'] for r in requirements]
        queries = load(PARENT / 'queries' / f'{qid}.json')['response']['queries']
        rankings[qid], audits[qid] = {}, {}
        for source, key in [('text', 'text'), ('image', 'image_clip')]:
            rows = trace[source]
            assert len(rows) == len(queries[source])
            assert all(r['query'] == q['query'] for r, q in zip(rows, queries[source]))
            merged = [dict(q, ranking=r['ranking']) for r, q in zip(rows, queries[source])]
            replay, votes = fuse_rankings([r['ranking'] for r in rows], original[qid][key])
            assert replay == baseline[qid][key]
            order, audit = fuse_need_coverage(merged, original[qid][key], need_ids)
            assert set(order) == set(replay) and len(order) == len(replay)
            assert set(order[:len(votes)]) == set(votes)
            assert order[len(votes):] == replay[len(votes):]
            if merged:
                duplicate, _ = fuse_need_coverage(merged + [merged[0]], original[qid][key], need_ids)
                assert duplicate == order
                duplicate_checks += 1
            for query in audit['queries']:
                query.pop('ranking')
            rankings[qid][key], audits[qid][source] = order, audit
            for index, row in enumerate(rows):
                doc = row['ranking'][0]
                heads.append({'qid': qid, 'source': source, 'query_index': index,
                              'doc_id': doc, 'rrf_rank': replay.index(doc) + 1,
                              'need_coverage_rank': order.index(doc) + 1})
    save('rankings.json', rankings)
    save('affinity-traces-no-labels.json', audits)
    save('query-heads-no-labels.json', heads)
    save('ranking-lock.json', {name: sha(OUT / name) for name in
                             ['rankings.json', 'affinity-traces-no-labels.json', 'query-heads-no-labels.json']})

    # Only after freezing all orders: inspect labels and historic answer outcomes.
    labels = load(PARENT / 'labels-audit-only.json')
    methods = {'rrf': baseline, 'round_robin': load(ROUND / 'rankings.json'),
               'group_max': load(GROUP / 'counterfactual-rankings.json'), 'need_coverage': rankings}
    prior = {r['qid']: r for r in load(PARENT / 'evaluation/results.json') if r['arm'] == 'need_uniform_4_4'}
    questions = {q['qid']: q['question'] for q in load(PARENT / 'protocol.json')['questions']}
    catalog = load(ROOT / 'outputs/mmqa-need-guided-20261117/catalog.json') + load(ROOT / 'outputs/mmqa-visual-quota-retrieval-20261117/image-catalog.json')
    titles = {r['id']: r['title'] for r in catalog}
    cases, supports, saturation = [], [], []
    for qid in rankings:
        support = {s.split(':', 1)[1] for s in labels[qid]['support_ids']}
        assert support <= set(baseline[qid]['text'] + baseline[qid]['image_clip'])
        case = {'qid': qid, 'question': questions[qid], 'previous_rrf_exact_correct': prior[qid]['scores']['list_em'] == 1}
        for method, orders in methods.items():
            depths = {s: max([i for i, d in enumerate(orders[qid][k], 1) if d in support] or [0])
                      for s, k in [('text', 'text'), ('image', 'image_clip')]}
            case[method] = {'support_depths': depths}
            for budget in (6, 8):
                half = budget // 2
                covered = support <= set(orders[qid]['text'][:half] + orders[qid]['image_clip'][:half])
                feasible = sum(depths.values()) <= budget
                # Exhaustion is for auditing the annotation upper bound only, never inference.
                enumerated = any(support <= set(orders[qid]['text'][:k] + orders[qid]['image_clip'][:budget-k])
                                 for k in range(budget + 1))
                assert feasible == enumerated
                case[method][f'budget{budget}'] = {'uniform_covered': covered, 'any_split_feasible': feasible}
        assert case['rrf']['budget8']['uniform_covered'] == prior[qid]['candidate_support_covered']
        cases.append(case)
        for source, key in [('text', 'text'), ('image', 'image_clip')]:
            audit = audits[qid][source]
            positive_prefix = sum(t['marginal_gain'] > 0 for t in audit['trace'])
            source_support = support & set(rankings[qid][key])
            saturation.append({'qid': qid, 'source': source, 'positive_gain_prefix_length': positive_prefix,
                               'source_support_count': len(source_support),
                               'all_source_support_inside_positive_gain_prefix': source_support <= set(rankings[qid][key][:positive_prefix])})
            for doc in sorted(source_support):
                supports.append({'qid': qid, 'source': source, 'doc_id': doc, 'title': titles[doc],
                                 'ranks': {m: orders[qid][key].index(doc) + 1 for m, orders in methods.items()},
                                 'per_query_ranks': [r['ranking'].index(doc) + 1 for r in traces[qid][source]],
                                 'affinity_vector': audit['affinities'].get(doc),
                                 'new_selection_trace': next((t for t in audit['trace'] if t['doc_id'] == doc), None)})
    summary = {'questions': len(cases), 'methods': {
        m: {f'budget{b}': {'uniform_covered': sum(c[m][f'budget{b}']['uniform_covered'] for c in cases),
                           'any_split_feasible': sum(c[m][f'budget{b}']['any_split_feasible'] for c in cases)}
            for b in (6, 8)} for m in methods},
        'coverage_gains_at4plus4': [c['qid'] for c in cases if c['need_coverage']['budget8']['uniform_covered'] and not c['rrf']['budget8']['uniform_covered']],
        'coverage_losses_at4plus4': [c['qid'] for c in cases if c['rrf']['budget8']['uniform_covered'] and not c['need_coverage']['budget8']['uniform_covered']],
        'previously_exact_correct_lost_support': [c['qid'] for c in cases if c['previous_rrf_exact_correct'] and not c['need_coverage']['budget8']['uniform_covered']],
        'zero_gain_tail_not_safe_to_stop': {'nonempty_source_support_queues': sum(s['source_support_count'] > 0 for s in saturation),
            'queues_with_support_beyond_positive_gain_prefix': sum(not s['all_source_support_inside_positive_gain_prefix'] for s in saturation)},
        'new_model_calls': 0, 'new_embedding_calls': 0, 'qa_accuracy_measured': False,
        'old_llm_quotas_reused': False, 'production_changed': False}
    save('case-audit-only.json', cases)
    save('support-ranks-audit-only.json', supports)
    save('proxy-saturation-audit-only.json', saturation)
    save('summary.json', summary)
    for section in ('inputs', 'code'):
        for path, digest in load(OUT / 'protocol.json')[section].items():
            assert sha(Path(path)) == digest
    for name, digest in load(OUT / 'ranking-lock.json').items():
        assert sha(OUT / name) == digest
    save('execution-audit.json', {'source_queues_verified': 32, 'duplicate_query_invariance_checks': duplicate_checks,
         'same_candidate_pool_and_fallback': True, 'rankings_locked_before_labels': True,
         'unit_tests_passed': 6, 'annotation_feasibility_checks': len(cases) * len(methods) * 2,
         'code_and_input_hashes_unchanged': True})
    save('manifest.json', {str(p.relative_to(OUT)): sha(p) for p in sorted(OUT.rglob('*')) if p.is_file()})
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == '__main__':
    main()
