"""Local-only scoring after all 50 frozen questions have valid reader outputs."""
import ast
import gzip
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / 'outputs/m3doc-grok-comparison-20261116'
ARMS = ('document_diversity', 'batched_relevance', 'joint_selection')


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def metric_functions():
    sys.path.insert(0, '/tmp/activerank-mmqa-v16-deps')
    path = OUT / 'evaluation-code/upstream-evaluate.py'
    tree = ast.parse(path.read_text())
    # Preserve official metric code; omit only unrelated package imports/main.
    nodes = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.Import, ast.Assign))
             or isinstance(n, ast.ImportFrom) and n.level == 0]
    namespace = {}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), namespace)
    return namespace


def main():
    lock = json.loads((OUT / 'input-lock.json').read_text())
    qids = lock['qids']
    predictions = {arm: {} for arm in ARMS}
    mappings = {}
    for qid in qids:
        for arm in ARMS:
            mp = OUT / 'reader-mapping' / qid / f'{arm}.json'
            if not mp.exists():
                raise ValueError('Incomplete batch: no gold loaded or interim accuracy reported')
            mapping = json.loads(mp.read_text())
            validated = OUT / 'calls' / mapping['call_id'] / 'validated.json'
            if not validated.exists():
                raise ValueError('Incomplete batch: no gold loaded or interim accuracy reported')
            row = json.loads(validated.read_text())
            assert row['trace_sha256'] == sha(validated.parent / 'stdout.jsonl')
            predictions[arm][qid] = row['response']['answers']
            mappings[qid, arm] = mapping
    # This is the first place the current experiment loads reference answers.
    source = Path('/private/tmp/activerank-mmqa-dev.jsonl.gz')
    with gzip.open(source, 'rt') as f:
        gold = {e['qid']: e for line in f if (e := json.loads(line))['qid'] in qids}
    assert set(gold) == set(qids)
    refs = {qid: [[str(a['answer']) for a in gold[qid]['answers']]] for qid in qids}
    functions = metric_functions()
    summaries, per_query = {}, {qid: {} for qid in qids}
    raw_candidates = json.loads((BASE / 'outputs/m3doc-retrieval-results-20261116/raw/predictions.json').read_text())
    for arm in ARMS:
        overall, rows = functions['evaluate_predictions'](predictions[arm], refs)
        for qid in qids:
            indices = [int(i[1:]) - 1 for i in mappings[qid, arm]['selected_ids']]
            docs = {raw_candidates[qid]['page_retrieval_results'][i][0] for i in indices}
            supports = {s['doc_id'] for s in gold[qid]['supporting_context']}
            per_query[qid][arm] = {**rows[qid], 'document_recall': len(docs & supports) / len(supports),
                'all_support_documents': supports <= docs, 'answers': predictions[arm][qid],
                'selected_ids': mappings[qid, arm]['selected_ids']}
        summaries[arm] = {**overall, 'n': len(qids),
            'all_support_documents': sum(per_query[q][arm]['all_support_documents'] for q in qids),
            'macro_document_recall': float(np.mean([per_query[q][arm]['document_recall'] for q in qids]))}
    pairs = {}
    rng = np.random.default_rng(20261116)
    resample = rng.integers(0, len(qids), (10000, len(qids)))
    for a, b in [('joint_selection', 'document_diversity'), ('joint_selection', 'batched_relevance'),
                 ('batched_relevance', 'document_diversity')]:
        pair = {}
        for metric in ['list_em', 'list_f1']:
            d = np.array([per_query[q][a][metric] - per_query[q][b][metric] for q in qids])
            ci = np.quantile(d[resample].mean(axis=1) * 100, [.025, .975])
            pair[metric] = {'difference_percentage_points': float(d.mean() * 100),
                'paired_bootstrap_95_percent_interval': ci.tolist(),
                'wins': int((d > 0).sum()), 'ties': int((d == 0).sum()), 'losses': int((d < 0).sum())}
        pairs[f'{a}_minus_{b}'] = pair
    calls = [json.loads(p.read_text()) for p in (OUT / 'calls').glob('*/validated.json')]
    usage_keys = sorted({k for c in calls for k in (c.get('usage') or {})})
    cost = {'validated_model_calls': len(calls),
        'observed_usage_sum': {k: sum((c.get('usage') or {}).get(k, 0) for c in calls) for k in usage_keys},
        'sum_call_wall_seconds': sum(c['wall_seconds'] for c in calls),
        'dollar_cost': None, 'dollar_cost_reason': 'Cursor CLI does not expose billing',
        'reader_reuse': 'identical ordered evidence sets share one reader call; not independent repetitions'}
    result = {'status': 'completed_50_paired_queries', 'n': 50, 'arms': summaries,
        'paired_comparisons': pairs, 'cost': cost, 'gold_sha256': sha(source),
        'official_evaluator_sha256': sha(OUT / 'evaluation-code/upstream-evaluate.py'),
        'scope': 'batched relevance vs joint objective on fixed ColPali pool; not strict pointwise or cross-retriever fusion',
        'cautions': ['50-query exploratory comparison, no confirmatory population claim',
                     'Document coverage does not certify correct pages or grounded answers',
                     'Same model for selection and answering; no independent factuality judge']}
    destination = OUT / 'evaluation'
    destination.mkdir(exist_ok=True)
    for name, data in [('summary.json', result), ('per-query.json', per_query)]:
        with (destination / name).open('x') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
            f.write('\n')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
