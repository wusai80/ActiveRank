#!/usr/bin/env python3
"""Validate experiment isolation and ordering without changing any result."""
from datetime import datetime
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.self_context_v11 import (OUT, MODELS, JUDGES, read, write, sha, digest,
                                     check_lock, parse_events, grades_check, make_branches)


def main():
    for name in ['input-lock.json', 'prediction-lock.json', 'answer-lock.json']:
        check_lock(OUT / name)
    legacy = {}
    for name, field in [('evidence-sets-pilot-v8', 'artifact_files'),
                        ('composition-structure-v9', 'artifact_files'),
                        ('composition-prevalence-v10', 'files')]:
        files = read(ROOT / 'outputs' / name / 'seal.json')[field]
        for path, expected in files.items():
            assert sha(ROOT / path) == expected, path
        legacy[name] = len(files)
    assert sha(ROOT / 'scripts/self_context_v11.py') == sha(OUT / 'runner-snapshot.py')
    choices, states, answers = [read(OUT / (n + '.json')) for n in ['choices', 'states', 'answers']]
    assert len(states) == len(choices) == 8
    branches = make_branches(states, choices)
    assert branches == read(OUT / 'branches.json')
    assert len(branches) == len(answers)
    requests, responses = {}, {}
    sessions = []
    for folder in sorted((OUT / 'calls').iterdir()):
        req = read(folder / 'request.json'); resp = read(folder / 'response.json')
        assert digest(req['request']) == req['sha256']
        assert sha(folder / 'events.jsonl') == resp['events_sha256']
        value, init, terminal = parse_events((folder / 'events.jsonl').read_text())
        assert value == resp['value']
        assert init['model'] == resp['actual_model_label']
        assert terminal.get('usage') == resp['usage']
        sessions.append(resp['session_id'])
        requests[folder.name], responses[folder.name] = req, resp
    assert len(sessions) == len(set(sessions)), 'unexpected resumed session'
    assert len(requests) == 8 + 24 + len(branches) + 8
    assert len(requests) <= 176
    for c in choices:
        t, q = c['target'], c['q_id']
        left = requests[f'choose-{t}-{q}-A']['request']
        right = requests[f'choose-{t}-{q}-B']['request']
        assert left['prompt'] == right['prompt'], 'self/external information mismatch'
        assert left['model'] == MODELS['A'] and right['model'] == MODELS['B']
        assert requests[f'initial-A-{q}']['request']['prompt'] == requests[f'initial-B-{q}']['request']['prompt']
    selected_done = max(datetime.fromisoformat(r['ended_utc']) for name, r in responses.items()
                        if name.startswith(('choose-', 'relevance-')))
    first_answer = min(datetime.fromisoformat(r['started_utc']) for name, r in requests.items() if name.startswith('revise-'))
    assert selected_done < first_answer, 'prediction after outcome'
    state_map = {(s['target'], s['state']['q_id']): s['state'] for s in states}
    for a in answers:
        s = state_map[a['target'], a['q_id']]
        lookup = {o['quote_id']: o for o in s['candidates']}
        assert set(a['payload']) == {'question', 'initial_answer', 'observations'}
        assert a['payload']['initial_answer'] == s['initial_answer']
        assert a['payload']['observations'] == s['observations'] + [lookup[i] for i in a['added_ids']]
        assert responses[a['id']]['value'] == a['answer']
    packets, grades = read(OUT / 'grade-packets.json'), read(OUT / 'grades.json')
    inconsistencies = []
    for q, p in packets.items():
        assert set(p) == {'question', 'required_units', 'source_clarifications', 'answers'}
        for a in p['answers']:
            assert set(a) == {'id', 'answer', 'available_observations'}
        for judge in JUDGES:
            g = grades[f'grade-{judge}-{q}']; grades_check(g, p)
            seen = {}
            by_id = {x['id']: x for x in p['answers']}
            for row in g['grades']:
                a = by_id[row['id']]
                key = digest([a['answer'], a['available_observations']])
                profile = [row['credits'], row['extraneous_material_error']]
                if key in seen and seen[key][1] != profile:
                    inconsistencies.append({'judge': judge, 'q_id': q, 'ids': [seen[key][0], row['id']]})
                seen[key] = (row['id'], profile)
    audit = {'passed_structural_checks': True, 'legacy_artifacts_verified': legacy,
                              'unique_fresh_sessions': len(sessions), 'all_selector_inputs_matched': True,
                              'all_predictions_before_revisions': True, 'tool_calls': 0,
                              'identical_answer_grade_inconsistencies': inconsistencies,
                              'does_not_verify': ['latent routing', 'causal model self-knowledge', 'pixel reading', 'grading correctness']}
    if (OUT / 'audit.json').exists():
        assert read(OUT / 'audit.json') == audit, 'audit changed'
    else:
        write(OUT / 'audit.json', audit)
    if (OUT / 'seal.json').exists():
        for name, expected in read(OUT / 'seal.json')['artifact_files'].items():
            assert sha(ROOT / name) == expected, name
    print('Verified', len(sessions), 'fresh calls;', len(inconsistencies), 'identical-answer grading inconsistencies.')


if __name__ == '__main__':
    main()
