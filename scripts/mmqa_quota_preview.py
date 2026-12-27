"""Frozen question-only versus preview-conditioned library quota diagnostic."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import time

import mmqa_need_guided as prior
import m3doc_grok_comparison as transport
from inspect_mmqa_library_structure import records, DEV, sha
from m3doc_grok_evaluate import metric_functions

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'outputs/mmqa-need-guided-20261117'
OUT = ROOT / 'outputs/mmqa-quota-preview-20261117'
WORK = Path('/private/tmp/activerank-mmqa-quota-preview-20261117')
ARMS = ['uniform', 'question_only', 'preview']
LIBRARIES = [
    {'id': 'table', 'description': 'Wikipedia tables with row/column structure, including entity attributes, filmographies, casts, and lists.'},
    {'id': 'text', 'description': 'Wikipedia prose articles describing entities, events, works, and their relationships.'},
]
PROMPT = prior.COMMON + '''Allocate a fixed context budget across ranked libraries.
The reader receives the first k records from each library, preserving within-library
rank. You cannot skip records, reorder a library, rewrite queries, or select IDs.
Choose nonnegative integer quotas summing to exactly budget_records (4), with each
quota at most 4. Zero is allowed; do not force a balanced allocation or diversity.
Judge which allocation is most likely to jointly supply the relations and facts
needed to answer the question. Consider complementary evidence and diminishing
returns. If previews are supplied, use their content, ranks and retrieval scores
as imperfect signals; scores are not calibrated across libraries. A preview is
truncated; absence of a fact from it does not prove absence from the full record.
If no previews are supplied, rely on the question and library descriptions only;
do not invent candidate contents or claim to have observed retrieval results.
Do not infer or output the answer. Return transport fields plus:
"quotas":{"table":2,"text":2}, "reason":"at most 80 words explaining the allocation".
The example quotas illustrate the schema, not a preferred choice.
'''


def load(path):
    return json.loads(Path(path).read_text())


def digest(payload):
    return hashlib.sha256((json.dumps(payload, ensure_ascii=False, indent=2) + '\n').encode()).hexdigest()


def jid(stage, key):
    return hashlib.sha256(('quota-preview-v1:' + stage + ':' + key).encode()).hexdigest()[:20]


def select_prefix(ranks, quotas):
    assert set(quotas) == {'table', 'text'}
    assert all(type(v) is int and 0 <= v <= 4 for v in quotas.values())
    assert sum(quotas.values()) == 4
    return [ranks[k][i]['doc_id'] for i in range(4) for k in ('table', 'text') if i < quotas[k]]


def prepare():
    assert not OUT.exists()
    # Validate the completed source before deriving any inputs.
    for name, checksum in load(SOURCE / 'manifest.json').items():
        assert sha(SOURCE / name) == checksum, name
    source_protocol = load(SOURCE / 'protocol.json')
    catalog = {d['id']: d for d in load(SOURCE / 'catalog.json')}
    inputs = {}
    for q in source_protocol['questions']:
        pool = load(SOURCE / 'pools' / (q['qid'] + '.json'))
        ranks = pool['ranks']
        assert select_prefix(ranks, {'table': 2, 'text': 2}) == pool['need_retrieval_roundrobin']
        base = {'question': q['question'], 'budget_records': 4, 'libraries': LIBRARIES}
        previews = []
        for kind in ('table', 'text'):
            for rank, item in enumerate(ranks[kind][:4], 1):
                shown = catalog[item['doc_id']]['shown']
                previews.append({'library': kind, 'rank': rank, 'rrf_score': item['rrf_score'],
                                 'title': shown['title'], 'content_preview': ' '.join(shown['content'].split()[:120])})
        packets = {'question_only': base, 'preview': dict(base, previews=previews)}
        prior.save(OUT / 'pools' / (q['qid'] + '.json'), {'ranks': ranks})
        for arm, payload in packets.items():
            job = jid(arm, q['qid'])
            prior.save(OUT / 'inputs' / (job + '.json'), payload)
            prior.save(WORK / job / 'input.json', payload)
            inputs[job] = {'qid': q['qid'], 'arm': arm, 'input_sha256': digest(payload)}
    protocol = {
        'model': transport.MODEL, 'questions': source_protocol['questions'], 'arms': ARMS,
        'allocation_prompt': PROMPT, 'reader_prompt': source_protocol['prompts']['reader'],
        'budget_records': 4, 'preview_x': 4, 'preview_words_per_record': 120,
        'libraries': LIBRARIES, 'repeats': 1, 'call_cap': 24, 'concurrency': 2,
        'shared_retrieval': 'Frozen need-guided within-library RRF lists; upstream planning/retrieval common to all arms. No new retrieval or query changes.',
        'allocator_information': 'Question and identical library descriptions in both arms; only preview arm also receives top4 titles, first120 whitespace words, ranks, and RRF scores. Neither gets prior plans, updates, labels, or answers.',
        'prefix_rule': 'Nonnegative integer quotas sum to4; top-k prefixes only; deterministic rank-then-library interleaving. No candidate-specific selection.',
        'baseline': 'Reuse completed need_retrieval_roundrobin (2+2) from source after exact payload/model/prompt validation.',
        'reader': 'Same model, prompt and full record serialization (up to800 words each) as source; allocator rationale never passed to reader.',
        'reuse': 'Reuse exact input SHA, model and prompt matches from two-library and need-guided runs; identical new contexts share a reader call.',
        'scope': 'Six already exposed selected questions, single repeat; diagnostic only. Allocators have no gold access. Reader permits prior knowledge uniformly, as in baseline.',
        'metrics': 'Official answer list EM/F1; support coverage; paired quotas; best support coverage over all five feasible allocations AFTER inference; measured allocation latency/input bytes, no dollar-cost claim.',
        'failure': 'Stop new dispatch on transport/schema/scope failure; retain all attempts. No answer-dependent retry.',
        'source_hashes': {str(p): sha(p) for p in [SOURCE / 'manifest.json', SOURCE / 'catalog.json', SOURCE / 'protocol.json', DEV]},
        'code': {str(p): sha(p) for p in [Path(__file__), Path(prior.__file__), Path(transport.__file__)]},
    }
    prior.save(OUT / 'protocol.json', protocol)
    prior.save(OUT / 'allocator-jobs.json', inputs)
    for name in protocol['code']:
        p = Path(name)
        (OUT / 'code').mkdir(exist_ok=True)
        shutil.copy2(p, OUT / 'code' / p.name)
    prior.save(OUT / 'prepared-manifest.json', {str(p.relative_to(OUT)): sha(p) for p in OUT.rglob('*') if p.is_file()})
    print(json.dumps({'prepared': True, 'allocator_calls': 12, 'reader_calls_at_most': 12}), flush=True)


def verify():
    for name, checksum in load(OUT / 'prepared-manifest.json').items():
        assert sha(OUT / name) == checksum, name
    p = load(OUT / 'protocol.json')
    for name, checksum in {**p['code'], **p['source_hashes']}.items():
        assert sha(name) == checksum, name
    return p


def call(job, payload, prompt):
    prior.save(WORK / job / 'input.json', payload)
    prior.save(OUT / 'inputs' / (job + '.json'), payload)
    transport.OUT = OUT
    return transport.call(job, WORK / job, prompt, reader=True)


def allocate(item):
    job, meta = item
    payload = load(OUT / 'inputs' / (job + '.json'))
    assert digest(payload) == meta['input_sha256']
    r = call(job, payload, PROMPT)['response']
    assert r['answers'] == [] and r['evidence_ids'] == [] and r['insufficient_evidence'] is True
    assert isinstance(r['reason'], str)
    ranks = load(OUT / 'pools' / (meta['qid'] + '.json'))['ranks']
    docs = select_prefix(ranks, r['quotas'])
    prior.save(OUT / 'allocations' / meta['qid'] / (meta['arm'] + '.json'),
               dict(meta, call_id=job, doc_ids=docs, **r))


def reader_cache(protocol):
    cache = {}
    parent = prior.PARENT
    pp = load(parent / 'protocol.json')
    assert pp['model'] == protocol['model'] and pp['prompt'] == protocol['reader_prompt']
    for j in load(parent / 'jobs.json'):
        cache[j['input_sha256']] = {'call_id': j['job_id'], 'call_root': str(parent)}
    sp = load(SOURCE / 'protocol.json')
    assert sp['model'] == protocol['model'] and sp['prompts']['reader'] == protocol['reader_prompt']
    for j in load(SOURCE / 'reader-mappings.json'):
        cache[j['input_sha256']] = {k: j[k] for k in ('call_id', 'call_root')}
    return cache


def readers(protocol):
    catalog = {d['id']: d for d in load(SOURCE / 'catalog.json')}
    cache = reader_cache(protocol)
    mappings, requests = [], {}
    for q in protocol['questions']:
        ranks = load(OUT / 'pools' / (q['qid'] + '.json'))['ranks']
        for arm in ARMS:
            quotas = {'table': 2, 'text': 2} if arm == 'uniform' else load(OUT / 'allocations' / q['qid'] / (arm + '.json'))['quotas']
            docs = select_prefix(ranks, quotas)
            payload = prior.reader_payload(q, docs, catalog)
            checksum = digest(payload)
            row = {'qid': q['qid'], 'arm': arm, 'quotas': quotas, 'doc_ids': docs, 'input_sha256': checksum}
            if checksum in cache:
                row.update(cache[checksum], reused=True)
                d = Path(row['call_root']) / 'calls' / row['call_id']
                result = load(d / 'validated.json')
                assert sha(d / 'stdout.jsonl') == result['trace_sha256']
                start = load(d / 'started.json')
                assert start['input_sha256'] == checksum and start['prompt'] == protocol['reader_prompt'] and start['model'] == protocol['model']
            else:
                assert arm != 'uniform', 'Baseline must be reusable'
                job = jid('reader', checksum)
                requests[job] = payload
                row.update(call_id=job, call_root=str(OUT), reused=False)
            mappings.append(row)
    prior.save(OUT / 'reader-mappings.json', mappings)
    assert len(requests) <= 12
    print(json.dumps({'phase': 'readers', 'new_calls': len(requests), 'reused_arm_contexts': sum(m['reused'] for m in mappings)}), flush=True)
    def one(item):
        job, payload = item
        r = call(job, payload, protocol['reader_prompt'])['response']
        assert set(r['evidence_ids']) <= {d['id'] for d in payload['documents']}
    prior.pairs(sorted(requests.items()), one)


def evaluate(protocol):
    rows = []
    for row in load(OUT / 'reader-mappings.json'):
        d = Path(row['call_root']) / 'calls' / row['call_id']
        result = load(d / 'validated.json')
        assert result['trace_sha256'] == sha(d / 'stdout.jsonl')
        rows.append(dict(row, response=result['response']))
    assert len(rows) == 18
    # First read of gold in this driver, after all model calls have completed.
    qids = {q['qid'] for q in protocol['questions']}
    gold = {q['qid']: q for q in records(DEV) if q['qid'] in qids}
    metrics = metric_functions()
    for row in rows:
        q = gold[row['qid']]
        support = {s['doc_id'] for s in q['supporting_context']}
        answers = [str(a['answer']) for a in q['answers']]
        row['scores'] = {k: float(metrics[k](row['response']['answers'], answers)) for k in ('list_em', 'list_f1')}
        row['support_recall'] = len(support & set(row['doc_ids'])) / len(support)
        row['all_support'] = support <= set(row['doc_ids'])
    cases = []
    for q in protocol['questions']:
        ranks = load(OUT / 'pools' / (q['qid'] + '.json'))['ranks']
        support = {s['doc_id'] for s in gold[q['qid']]['supporting_context']}
        feasible = []
        for k in range(5):
            quotas = {'table': k, 'text': 4-k}
            docs = set(select_prefix(ranks, quotas))
            feasible.append({'quotas': quotas, 'all_support': support <= docs, 'support_recall': len(support & docs) / len(support)})
        support_positions = {d: [{'library': lib, 'rank': i+1} for lib, ranklist in ranks.items() for i, r in enumerate(ranklist) if r['doc_id'] == d] for d in sorted(support)}
        cases.append(dict(q, feasible_allocations=feasible, support_positions=support_positions,
                          arms={r['arm']: r for r in rows if r['qid'] == q['qid']}))
    costs = {}
    for arm in ('question_only', 'preview'):
        ids = [jid(arm, q['qid']) for q in protocol['questions']]
        calls = [load(OUT / 'calls' / j / 'validated.json') for j in ids]
        costs[arm] = {'calls': len(calls), 'mean_wall_seconds': sum(c['wall_seconds'] for c in calls)/len(calls),
                      'mean_input_bytes': sum((OUT / 'inputs' / (j + '.json')).stat().st_size for j in ids)/len(ids),
                      'usage': [c.get('usage') for c in calls]}
    summaries = {arm: {**{k: sum(r['scores'][k] for r in rows if r['arm'] == arm)/len(qids) for k in ('list_em', 'list_f1')},
                       'all_support_count': sum(r['all_support'] for r in rows if r['arm'] == arm),
                       'quota_counts': {f'{k}+{4-k}': sum(r['quotas']['table'] == k for r in rows if r['arm'] == arm) for k in range(5)}} for arm in ARMS}
    calls = [load(p) for p in (OUT / 'calls').glob('*/validated.json')]
    assert len(calls) <= 24 and len({c['session_id'] for c in calls}) == len(calls)
    summary = {'arms': summaries, 'allocator_costs': costs, 'new_valid_calls': len(calls),
               'any_allocation_all_support_count': sum(any(a['all_support'] for a in c['feasible_allocations']) for c in cases),
               'allocation_changes_3_to_4': sum(c['arms']['question_only']['quotas'] != c['arms']['preview']['quotas'] for c in cases),
               'scope': protocol['scope'], 'cost_caveat': 'Input bytes are not tokens. CLI usage may be unavailable. Latency includes tool overhead; no monetary claim.'}
    prior.save(OUT / 'evaluation/results.json', rows)
    prior.save(OUT / 'evaluation/cases.json', cases)
    prior.save(OUT / 'evaluation/summary.json', summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


def run():
    protocol = verify()
    def phase(name):
        (OUT / 'status.json').write_text(json.dumps({'phase': name, 'time': time.time()}) + '\n')
        print(json.dumps({'phase': name}), flush=True)
    try:
        phase('allocation')
        jobs = load(OUT / 'allocator-jobs.json')
        ordered = [(jid(arm, q['qid']), jobs[jid(arm, q['qid'])]) for q in protocol['questions'] for arm in ('question_only', 'preview')]
        prior.pairs(ordered, allocate)
        phase('readers')
        readers(protocol)
        phase('evaluation')
        evaluate(protocol)
        phase('completed')
        prior.save(OUT / 'manifest.json', {str(p.relative_to(OUT)): sha(p) for p in OUT.rglob('*') if p.is_file()})
    except Exception as exc:
        (OUT / 'status.json').write_text(json.dumps({'phase': 'stopped', 'error': str(exc), 'time': time.time()}) + '\n')
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['prepare', 'run'])
    globals()[parser.parse_args().command]()
