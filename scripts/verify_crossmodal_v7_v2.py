#!/usr/bin/env python3
"""Offline provenance/accounting audit, separate from the frozen v7 analysis."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from activeprobe.backend import SYSTEM_PREFIX, PROMPTS
from activeprobe.config import role_config
from activeprobe.data import sha256
from activeprobe.crossmodal_v7 import prepare_choices, ordinary_choices, predictor_payload, validate_scores, choose, UTILITY_PROMPT, RELEVANCE_PROMPT, validate_review
from activeprobe.utility_measurement import check_answer, write_new, REVISION_PROMPT
from scripts.crossmodal_v7 import OUT, revision_payload, check_sources
from scripts.utility_p0_run_readouts import verify_lock


def read(p): return json.loads(p.read_text())
def lines(p): return [json.loads(s) for s in p.read_text().splitlines()]


def equal_numeric(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(equal_numeric(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(equal_numeric(x, y) for x, y in zip(a, b))
    if type(a) is float and type(b) is float:
        return math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)
    return a == b


def verify():
    check_sources()
    for n, h in read(OUT / 'code-lock.json').items():
        assert sha256(OUT / 'snapshot' / n) == h
    legacy = {}
    for d in ('validation-locked-v1', 'utility-p0-source-v3', 'utility-p0-atomic-source-v3', 'utility-p0-real-source-v4', 'utility-p0-repair-source-v5', 'utility-p0-structured-source-v6'):
        seal = read(ROOT / 'outputs' / d / 'seal.json')
        hashes = seal.get('artifact_files', seal.get('files'))
        assert all(sha256(ROOT / n) == h for n, h in hashes.items())
        for n, h in seal.get('source_files', {}).items():
            # Living navigation documents legitimately evolve; their sealed
            # historical snapshots are covered by artifact_files above.
            if n not in ('README.md', 'docs/research-plan-v2.md'):
                assert sha256(ROOT / n) == h
        legacy[d] = len(hashes)
    refs = read(OUT / 'references.json'); models = []
    for tag in 'ab':
        folder = OUT / 'reviews' / tag
        for name in ('reference-input-lock.json', 'reference-before-answers-lock.json', 'answer-release-lock.json'):
            verify_lock(folder, name)
        review = read(folder / 'reference-check.json'); models.append(review['reviewer_model_label'])
        assert review['completed'] is True
        by_ref = {r['reference_id']: r for r in review['references']}
        for r in refs:
            checked = by_ref[r['reference_id']]
            assert checked['status'] == 'scorable' and checked['units_acceptable'] is True
            assert set(checked['images_inspected']) == {s['path'] for s in r['sources'] if s['modality'] == 'image'}
    assert len(set(models)) == 2 and all('deepseek' not in m.lower() for m in models)
    run = OUT / 'run'; verify_lock(run, 'run-lock.json')
    requests = lines(run / 'requests.jsonl'); traces = lines(run / 'events.jsonl')
    events = [e for row in traces for e in row['trace'] if e.get('llm_calls')]
    assert len(requests) == len(traces) == len(events) == 102
    assert [r['kind'] for r in requests] == ['initial'] * 6 + ['utility', 'relevance'] * 6 + ['revision'] * 84
    ids = [r['request_id'] for r in requests]
    assert ids == [e['request_id'] for e in events] and len(set(ids)) == 102 and None not in ids
    for name, h in read(run / 'prediction-lock.json').items():
        data = (run / name).read_bytes()
        if name in ('requests.jsonl', 'events.jsonl'):
            data = b''.join(data.splitlines(keepends=True)[:18])
        assert hashlib.sha256(data).hexdigest() == h
    states = {s['q_id']: s for s in read(run / 'states.json')}
    original = {s['q_id']: s for s in read(OUT / 'states-without-answers.json')}
    choices = read(OUT / 'choices.json'); ordinary = read(run / 'ordinary-choices.json')
    outputs = {e['request_id']: e['output'] for e in events}
    forbidden = {'gold_quotes', 'answer_short', 'answer_interleaved', 'img_description', 'original_reference', 'reference_status', 'required_units', 'expected_q', 'api_key', 'authorization', 'group'}
    def no_labels(x):
        if isinstance(x, dict):
            assert not {str(k).lower() for k in x} & forbidden
            for v in x.values(): no_labels(v)
        elif isinstance(x, list):
            for v in x: no_labels(v)
    for r in requests: no_labels(r['payload'])
    for r in requests[:6]:
        s = states[r['q_id']]
        assert {k: v for k, v in s.items() if k != 'initial_answer'} == original[r['q_id']]
        assert r['payload'] == {'question': s['question'], 'observations': s['observations']}
        assert r['system'] == SYSTEM_PREFIX + PROMPTS['answer']
        assert s['initial_answer'] == outputs[r['request_id']]
        check_answer(s['initial_answer'], [o['quote_id'] for o in s['observations']])
        assert equal_numeric(choices[str(r['q_id'])], prepare_choices(s))
        assert equal_numeric(ordinary[str(r['q_id'])], ordinary_choices(s, choices[str(r['q_id'])]))
    predictions = lines(run / 'predictions.jsonl')
    for r, p in zip(requests[6:18], predictions):
        assert p['q_id'] == r['q_id'] and p['method'] == r['kind']
        assert r['payload'] == predictor_payload(states[r['q_id']], choices[str(r['q_id'])])
        assert r['system'] == SYSTEM_PREFIX + {'utility': UTILITY_PROMPT, 'relevance': RELEVANCE_PROMPT}[r['kind']]
        assert p['scores'] == validate_scores(outputs[r['request_id']], r['kind'])
        assert p['choice'] == choose(p['scores'])
    jobs = read(OUT / 'jobs.json'); responses = lines(run / 'responses.jsonl')
    assert len(predictions) == 12 and len(jobs) == len(responses) == 84
    for j, r, answer in zip(jobs, requests[18:], responses):
        assert all(r[k] == v and answer[k] == v for k, v in j.items())
        payload = revision_payload(states[j['q_id']], j['added_ids'])
        assert r['payload'] == payload and r['system'] == SYSTEM_PREFIX + REVISION_PROMPT
        assert answer['status'] == 'ok' and answer['answer'] == outputs[r['request_id']]
        check_answer(answer['answer'], [o['quote_id'] for o in payload['observations'] + payload['additional_evidence']])
    config = read(OUT / 'config.json'); total = 0.; by_kind = {}
    for r, e in zip(requests, events):
        assert e['accounting'] == 'usage_at_configured_rate_ceiling'
        cfg = role_config(config, e['role'])
        fee = ((e['input_tokens'] - e['cached_input_tokens']) * cfg['input_usd_per_million'] + e['cached_input_tokens'] * cfg['cached_input_usd_per_million'] + e['output_tokens'] * cfg['output_usd_per_million']) / 1e6
        assert abs(fee - e['cost_usd_upper']) < 1e-12
        total += fee; by_kind[r['kind']] = by_kind.get(r['kind'], 0.) + fee
    summary = read(run / 'summary.json')
    assert summary['status'] == 'complete' and abs(total - summary['cost_usd_upper']) < 1e-12 and total <= .20
    verify_lock(OUT / 'judging', 'packet-lock.json')
    answers = read(OUT / 'judging/answers.json'); assignments = read(OUT / 'judging/private-assignments.json')
    assert len(answers) == len(assignments) == 90
    assignments = {a['item_id']: a for a in assignments}; design = read(OUT / 'design.json')
    response_map = {(r['q_id'], r['action'], r['repeat']): r for r in responses}
    for a in answers:
        p = assignments[a['item_id']]; s = states[p['q_id']]
        assert set(a) == {'item_id', 'reference_id', 'question', 'available_observations', 'answer'}
        assert a['question'] == s['question'] and a['reference_id'] == design['reference_ids'][str(p['q_id'])]
        if p['kind'] == 'initial':
            assert a['answer'] == s['initial_answer'] and a['available_observations'] == s['observations']
        else:
            r = response_map[p['q_id'], p['action'], p['repeat']]; payload = revision_payload(s, r['added_ids'])
            assert a['answer'] == r['answer'] and a['available_observations'] == payload['observations'] + payload['additional_evidence']
    identities = []
    for tag in 'ab':
        folder = OUT / 'reviews' / tag
        assert (folder / 'answers.json').read_bytes() == (OUT / 'judging/answers.json').read_bytes()
        review = read(folder / 'grades.json')
        assert review['reviewer_identity']['model'] == models['ab'.index(tag)]
        identity, _, _, _ = validate_review(review, answers, refs, sha256(folder / 'answer-release-lock.json')); identities.append(identity)
    assert identities[0] != identities[1]
    return {'verified': True, 'physical_calls': 102, 'prediction_prefix_before_revisions_verified': True, 'answer_contexts_reconstructed': 90,
            'cost_usd_upper_recomputed': total, 'cost_by_kind': by_kind, 'reviewer_ui_labels': models,
            'legacy_sealed_artifacts_unchanged': legacy, 'scope': 'Provenance/accounting check, not a validation of substantive judge correctness.'}


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--out', type=Path, required=True); a = p.parse_args()
    result = verify(); write_new(a.out, result); print(json.dumps(result, indent=2))
