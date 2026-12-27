"""Post-ranking, gold-separated raw-prefix coverage and allocation headroom."""
import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POOL = ROOT / 'outputs/mmqa-wide64-pool-20261124'
OUT = ROOT / 'outputs/mmqa-wide64-headroom-20261124'


def load(p): return json.loads(p.read_text())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def write(name, obj):
    with (OUT / name).open('x') as f: json.dump(obj, f, ensure_ascii=False, indent=2); f.write('\n')


def main():
    assert not OUT.exists()
    lock = load(POOL / 'rankings-lock.json')
    assert sha(POOL / 'rankings.json') == lock['rankings_sha256']
    assert sha(POOL / 'image-embeddings.json') == lock['embeddings_sha256']
    corpus = load(POOL / 'corpus-lock.json')
    for name, digest in corpus['hashes'].items(): assert sha(POOL / name) == digest
    qs = load(POOL / 'questions.json'); ranks = load(POOL / 'rankings.json')
    assert set(ranks) == {q['qid'] for q in qs}
    OUT.mkdir()
    write('evaluation-protocol.json', {
        'script_sha256': sha(Path(__file__)), 'sample_sha256': sha(POOL / 'sample-lock.json'),
        'ranking_lock_sha256': sha(POOL / 'rankings-lock.json'),
        'budgets': [8, 12, 16, 20, 30], 'horizon_each': 36, 'minimum_each': 2,
        'metric': 'All annotated text and image support documents included; original common table provided equally outside paid budget. No answer accuracy measured.',
        'policy': 'Raw source prefixes without need-based filtering or alias credit. Equal fixed quota deployable; best global quota and per-question oracle use labels only in evaluation, not deployable methods. No resampling. No new LLM calls.',
        'comparison_limit': 'Expanded corpus differs from prior35. Report within-batch headroom only; not a performance comparison with prior LLM results.'})
    # Only now read support labels, after ranking and inference-independent locks.
    with gzip.open(ROOT / 'data/mmqa/MMQA_train.jsonl.gz', 'rt') as f:
        labels = {q['qid']: q for line in f if (q := json.loads(line))['qid'] in ranks}
    rows = []
    for q in qs:
        required, support = {}, {}
        for source, key in [('text', 'text'), ('image', 'image_clip')]:
            positions = {did: i for i, did in enumerate(ranks[q['qid']][key], 1)}
            support[source] = [{'doc_id': e['doc_id'], 'rank': positions.get(e['doc_id'])}
                               for e in labels[q['qid']]['supporting_context'] if e['doc_part'] == source]
            values = [x['rank'] for x in support[source]]
            required[source] = None if None in values else max([2] + values)
        minimum = None if None in required.values() else sum(required.values())
        rows.append(dict(index=q['index'], qid=q['qid'], question=q['question'],
            required_paid=required, support_positions=support, oracle_minimum_paid=minimum))
    def covered(row, t, i):
        r = row['required_paid']
        return r['text'] is not None and r['image'] is not None and r['text'] <= t and r['image'] <= i
    summaries, curves = [], {}
    for b in [8, 12, 16, 20, 30]:
        curve = [dict(text=t, image=b-t, covered=sum(covered(r, t, b-t) for r in rows))
                 for t in range(2, b-1) if t <= 36 and b-t <= 36]
        curves[str(b)] = curve; best = max(c['covered'] for c in curve)
        equal = [r['index'] for r in rows if covered(r, b//2, b-b//2)]
        oracle = [r['index'] for r in rows if r['oracle_minimum_paid'] is not None
                  and r['oracle_minimum_paid'] <= b and max(r['required_paid'].values()) <= 36]
        assert set(equal) <= set(oracle)
        assert len(equal) <= best <= len(oracle)
        summaries.append(dict(budget=b, n=len(rows), equal_fixed_covered=len(equal), best_global_fixed_covered=best,
            best_global_allocations=[c for c in curve if c['covered'] == best], oracle_covered=len(oracle),
            oracle_gain_over_equal=len(oracle)-len(equal), oracle_gain_over_best_global=len(oracle)-best,
            oracle_only_indices=sorted(set(oracle)-set(equal))))
    write('support-depths.json', rows)
    write('global-fixed-curves.json', curves)
    summary = dict(n=len(rows), budgets=summaries, missing_support_documents=sum(any(
        x['rank'] is None for v in r['support_positions'].values() for x in v) for r in rows),
        beyond_horizon_questions=sum(r['oracle_minimum_paid'] is None or max(r['required_paid'].values()) > 36 for r in rows),
        llm_calls=0, answer_accuracy_measured=False, dynamic_algorithm_evaluated=False)
    write('summary.json', summary)
    print(json.dumps(summary), flush=True)


if __name__ == '__main__': main()
