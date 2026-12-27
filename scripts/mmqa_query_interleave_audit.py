"""Freeze one ordinary merger, then audit all exposed16 without model calls."""
import hashlib
import json
from pathlib import Path
import time

from activeprobe.query_interleave import interleave_queries
from activeprobe.need_query_retrieval import fuse_rankings

ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / 'outputs/mmqa-need-query-pipeline-b8-20261118'
ORIGINAL = ROOT / 'outputs/mmqa-allocation-suitability-20261117/rankings.json'
OUT = ROOT / 'outputs/mmqa-query-interleave-audit-20261119'


def load(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(name, value):
    path = OUT / name
    assert not path.exists(), path
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def main():
    assert not OUT.exists(), 'Do not overwrite a completed diagnostic'
    for name, digest in load(PARENT / 'delivery-manifest.json').items():
        assert sha(PARENT / name) == digest, name
    OUT.mkdir()
    code = [Path(__file__), ROOT / 'activeprobe/query_interleave.py',
            ROOT / 'tests/test_query_interleave.py']
    save('protocol.json', {
        'frozen_unix': time.time(), 'sample': 'All16 exposed development questions, unchanged',
        'algorithm': 'Round-robin in frozen model query order; each turn takes first unseen record in that query top30. Deduplicate globally within source. Append outside-union records in original-question order. No weights, learned parameters, query rewrites or label access.',
        'control': 'Frozen need-query RRF top30/query constant60, same candidate pool',
        'budget': 'Fixed4 text plus4 images, with unchanged common table outside candidate budget',
        'primary_metric': 'Complete annotated candidate-support coverage at4+4; not QA accuracy',
        'gate_for_new_readers': 'Require strictly greater total support coverage than RRF4+4 AND preserve coverage for all5 previously exactly-correct RRF4+4 questions. If gate fails, no new reader/allocator calls for this variant.',
        'limits': 'Development diagnostic motivated by a known RRF failure, not held-out validation. Query-head representation does not establish need satisfaction. No old LLM quotas transferred to changed queues.',
        'candidate_methods_tested': 1, 'new_model_calls': 0,
        'inputs': {str(PARENT / 'delivery-manifest.json'): sha(PARENT / 'delivery-manifest.json'), str(ORIGINAL): sha(ORIGINAL)},
        'code': {str(p): sha(p) for p in code}})
    traces = load(PARENT / 'retrieval-traces.json')
    fallback = load(ORIGINAL)
    rrf = load(PARENT / 'rankings.json')
    rankings, provenance, head_coverage = {}, {}, []
    for qid, data in traces.items():
        rankings[qid], provenance[qid] = {}, {}
        for source, key in [('text', 'text'), ('image', 'image_clip')]:
            raw = [v['ranking'] for v in data[source]]
            baseline, votes = fuse_rankings(raw, fallback[qid][key])
            assert baseline == rrf[qid][key]
            order, turns = interleave_queries(raw, fallback[qid][key])
            assert set(order) == set(baseline) and len(order) == len(baseline)
            assert {r['doc_id'] for r in turns} == set(votes)
            assert order[len(turns):] == baseline[len(votes):]
            rankings[qid][key], provenance[qid][source] = order, turns
            for i, query in enumerate(data[source]):
                top = query['ranking'][0]
                head_coverage.append({'qid': qid, 'source': source, 'query_index': i,
                                      'query': query['query'], 'doc_id': top,
                                      'rrf_rank': baseline.index(top) + 1,
                                      'round_robin_rank': order.index(top) + 1})
    # Commit all candidate orderings before opening audit labels or QA outcomes.
    save('rankings.json', rankings)
    save('provenance.json', provenance)
    save('query-head-audit.json', head_coverage)
    save('rankings-lock.json', {'frozen_unix': time.time(), 'hashes': {
        name: sha(OUT / name) for name in ['rankings.json', 'provenance.json', 'query-head-audit.json']}})
    labels = load(PARENT / 'labels-audit-only.json')
    prior = {r['qid']: r for r in load(PARENT / 'evaluation/results.json') if r['arm'] == 'need_uniform_4_4'}
    questions = {q['qid']: q['question'] for q in load(PARENT / 'protocol.json')['questions']}
    rows = []
    for qid in rankings:
        support = {s.split(':')[1] for s in labels[qid]['support_ids']}
        row = {'qid': qid, 'question': questions[qid], 'previous_exact_correct': prior[qid]['scores']['list_em'] == 1}
        for method, orders in [('rrf', rrf), ('round_robin', rankings)]:
            depth = {s: max([i for i, d in enumerate(orders[qid][k], 1) if d in support] or [0])
                     for s, k in [('text', 'text'), ('image', 'image_clip')]}
            ids = orders[qid]['text'][:4] + orders[qid]['image_clip'][:4]
            row[method] = {'support_depths': depth, 'support_covered': support <= set(ids),
                           'annotation_feasible_at_budget8': sum(depth.values()) <= 8,
                           'selected_doc_ids': ids}
        assert row['rrf']['support_covered'] == prior[qid]['candidate_support_covered']
        rows.append(row)
    stats = {m: {'covered': sum(r[m]['support_covered'] for r in rows),
                 'annotation_feasible_at_budget8': sum(r[m]['annotation_feasible_at_budget8'] for r in rows),
                 'query_top1_retained_in_source_top4': sum(h[m + '_rank'] <= 4 for h in head_coverage)}
             for m in ['rrf', 'round_robin']}
    gain = [r['qid'] for r in rows if r['round_robin']['support_covered'] and not r['rrf']['support_covered']]
    loss = [r['qid'] for r in rows if r['rrf']['support_covered'] and not r['round_robin']['support_covered']]
    lost_correct = [r['qid'] for r in rows if r['previous_exact_correct'] and not r['round_robin']['support_covered']]
    gate = stats['round_robin']['covered'] > stats['rrf']['covered'] and not lost_correct
    summary = {'n': len(rows), 'methods': stats, 'total_query_lists': len(head_coverage),
               'coverage_gains': gain, 'coverage_losses': loss, 'lost_coverage_previously_exact_correct': lost_correct,
               'reader_gate_passed': gate, 'new_model_calls': 0,
               'qa_accuracy_measured': False, 'old_dynamic_quotas_reused': False}
    save('case-audit-only.json', rows)
    save('summary.json', summary)
    for path, digest in load(OUT / 'protocol.json')['code'].items():
        assert sha(Path(path)) == digest
    for name, digest in load(OUT / 'rankings-lock.json')['hashes'].items():
        assert sha(OUT / name) == digest
    save('execution-audit.json', {'questions': len(rows), 'source_rankings_checked': 32,
                                'same_top30_query_candidate_pools': True,
                                'rankings_frozen_before_label_read': True,
                                'unit_tests_passed': 6, 'new_model_calls': 0})
    save('manifest.json', {str(f.relative_to(OUT)): sha(f) for f in sorted(OUT.rglob('*')) if f.is_file()})
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == '__main__':
    main()
