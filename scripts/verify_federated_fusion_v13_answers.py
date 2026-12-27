#!/usr/bin/env python3
"""Verify answer-diagnostic integrity; not an independent semantic judge."""
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/federated-fusion-v13-answer-diagnostic'
PREV = ROOT / 'outputs/federated-fusion-v13-self-diagnostic'


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    for name in ['input-lock.json', 'answer-lock.json']:
        lock = read(OUT / name)
        for path, digest in (lock['files'] if 'files' in lock else lock).items():
            assert sha(ROOT / path) == digest, path
    historical = {}
    for name in ['outputs/federated-fusion-v13/delivery-seal.json',
                 'outputs/federated-fusion-v13-self-diagnostic/delivery-seal.json']:
        seal = read(ROOT / name)
        for path, digest in seal['artifact_files'].items():
            assert sha(ROOT / path) == digest, path
        historical[name] = len(seal['artifact_files'])
    packets = {p['query_id']: p for p in read(PREV / 'packets.json')}
    ranks = {(r['query_id'], r['method']): r['selected_ids'] for r in read(PREV / 'results.json')}
    mapping = read(OUT / 'mapping.json')
    jobs = read(OUT / 'jobs.json')
    assert len(jobs) == len(mapping) == 12
    assert set(mapping) == {p.stem for p in (OUT / 'answers').glob('*.json')}
    expected_pairs = {(q, m) for q in ['611', '350', '48', '566']
                      for m in ['current_assistant_direct', 'global_bm25', 'minilm_cosine']}
    assert {(v['query_id'], v['method']) for v in mapping.values()} == expected_pairs
    for job in jobs:
        key = job['job_id']
        m = mapping[key]
        packet = packets[m['query_id']]
        originals = {c['id']: c['text'] for c in packet['candidates']}
        assert set(job) == {'job_id', 'question', 'sources'}
        assert job['question'] == packet['question']
        assert list(m['source_ids']) == ['D1', 'D2', 'D3', 'D4', 'D5']
        assert list(m['source_ids'].values()) == ranks[m['query_id'], m['method']]
        assert job['sources'] == [{'id': sid, 'text': originals[cid]} for sid, cid in m['source_ids'].items()]
        answer = read(OUT / 'answers' / (key + '.json'))
        assert answer['job_id'] == key
        assert answer['word_count'] == len(answer['answer'].split()) <= 120
        actual_citations = list(dict.fromkeys(re.findall(r'\[(D\d+)\]', answer['answer'])))
        assert actual_citations == answer['citations']
        assert set(actual_citations) <= set(m['source_ids'])
    snippets = read(OUT / 'evidence-snippets.json')
    source_texts = {c['id']: c['text'] for p in packets.values() for c in p['candidates']}
    for snippet in snippets.values():
        assert snippet['text'] in source_texts[snippet['source_id']]
    reviews = read(OUT / 'source-review.json')
    assert len(reviews) == 12 and {r['job_id'] for r in reviews} == set(mapping)
    for review in reviews:
        assert review['independent_judge'] is False
        assert review['answer_sha256'] == sha(OUT / 'answers' / (review['job_id'] + '.json'))
        for snippet_id in review['support_snippets']:
            assert snippets[snippet_id]['source_id'] in mapping[review['job_id']]['source_ids'].values()
    answers = {j['job_id']: read(OUT / 'answers' / (j['job_id'] + '.json'))['answer'] for j in jobs}
    assert answers['A06'] == answers['A07']
    print(json.dumps({'passed': True, 'frozen_answers': 12, 'original_context_occurrences': 60,
                      'valid_citations_and_word_limits': 12, 'exact_quote_witnesses': len(snippets),
                      'same_direct_evidence_same_aire_answer': True,
                      'semantics_independently_validated': False, 'prior_deliveries_unchanged': historical}, indent=2))


if __name__ == '__main__':
    main()
