"""Integrity verification and analysis of independently generated outputs only."""
import argparse
from collections import Counter
import hashlib
import itertools
import json
from pathlib import Path

from scripts.isolated_reader_state import ROOT, REPO, SOURCE, LEDGER, SEED, read, sha, dump, seal, check_value, stable_json, value_for


def verify_core():
    p = read(ROOT / 'protocol.json')
    assert sha(SOURCE / 'manifest.json') == p['source_manifest_sha256']
    assert sha(LEDGER) == p['previous_ledger_sha256']
    count = 0
    for n, h in read(SOURCE / 'manifest.json').items():
        assert sha(SOURCE / n) == h; count += 1
    for n, h in read(ROOT / 'input-lock.json').items(): assert sha(ROOT / n) == h
    for n, h in read(ROOT / 'runtime-code-lock.json').items(): assert sha(REPO / n) == h
    sampled = sorted(read(LEDGER)['untouched_queries'], key=lambda q: hashlib.sha256((SEED + q).encode()).hexdigest())[:10]
    assert sampled == p['sampling']['selected']
    sessions = []; usages = Counter(); statuses = Counter(); elapsed = 0
    for inpfile in sorted((ROOT / 'inputs').glob('T*.json')):
        inp = read(inpfile); original = read(SOURCE / 'inputs' / (inp['query_id'] + '.json'))
        assert inp['request'] == original['request']
        originals = sorted(original['candidates'], key=lambda d: d['source_ranks']['qwen3'])[:12]
        assert len(inp['candidates']) == 12
        for i, (old, new) in enumerate(zip(originals, inp['candidates']), 1):
            assert new == dict(old, id=f'D{i:03d}') and inp['id_map'][new['id']] == old['id']
    for folder in sorted((ROOT / 'calls').glob('*')):
        assert (folder / 'record.json').exists(), 'call still running or incomplete'
        req = read(folder / 'request.json'); job = req['job']; rec = read(folder / 'record.json')
        assert job == read(ROOT / 'jobs' / (job['name'] + '.json'))
        assert job['prompt'].endswith(stable_json(job['payload']))
        assert sha(folder / 'events.jsonl') == rec['events_sha256']
        assert sha(folder / 'stderr.txt') == rec['stderr_sha256']
        assert req['workspace_initially_empty']
        argv = req['argv']
        assert '--ephemeral' in argv and '--ignore-user-config' in argv
        assert argv[argv.index('--sandbox') + 1] == 'read-only'
        assert 'resume' not in argv and 'fork' not in argv
        assert req['schema_sha256'] == sha(ROOT / 'schemas' / (job['kind'] + '.json'))
        events = [json.loads(line) for line in (folder / 'events.jsonl').read_text().splitlines() if line.strip()]
        for event in events:
            if event['type'].startswith('item.'):
                assert event.get('item', {}).get('type') in ['agent_message', 'reasoning', 'error'], 'tool access observed'
        statuses[rec['status']] += 1; elapsed += rec['elapsed_seconds']
        if rec.get('session_id'): sessions.append(rec['session_id'])
        for k, v in (rec.get('usage') or {}).items():
            if isinstance(v, int): usages[k] += v
        if rec['status'] == 'ok':
            assert sha(folder / 'output.json') == rec['output_sha256']
            check_value(job, read(folder / 'output.json'))
    assert len(sessions) == len(set(sessions)), 'reused session'
    assert len(list((ROOT / 'calls').glob('*'))) <= 70
    for i in range(1, 11):
        sid = f'T{i:02d}'; efile = ROOT / 'jobs' / ('select-' + sid + '-evidence.json')
        sfile = ROOT / 'jobs' / ('select-' + sid + '-state.json')
        if not efile.exists() or not sfile.exists(): continue
        e, s = read(efile)['payload'], read(sfile)['payload']
        assert set(e) == {'instruction', 'request', 'current_documents', 'remaining_candidates'}
        assert {k: s[k] for k in e} == e
        assert set(s) - set(e) == {'tentative_answer', 'unresolved_needs'}
        initial = value_for('initial-' + sid)
        assert s['tentative_answer'] == initial['answer'] and s['unresolved_needs'] == initial['unresolved_needs']
    mapping_file = ROOT / 'final-arm-map.json'
    if mapping_file.exists():
        seen = {}
        for sid, arms in read(mapping_file).items():
            inp = read(ROOT / 'inputs' / (sid + '.json')); byid = {d['id']: d for d in inp['candidates']}
            for arm, slot in arms.items():
                if not isinstance(slot, dict) or 'job' not in slot: continue
                job = read(ROOT / 'jobs' / (slot['job'] + '.json')); payload = job['payload']
                assert set(payload) == {'instruction', 'request', 'documents', 'tentative_answer'}
                assert payload['request'] == inp['request']
                assert payload['tentative_answer'] == value_for('initial-' + sid)['answer']
                ids = ['D001', 'D002', 'D003', 'D004'] + ([] if slot['added_id'] == 'STOP' else [slot['added_id']])
                assert slot['source_ids'] == ids
                assert payload['documents'] == [{'id': d, 'text': byid[d]['text']} for d in ids]
                key = stable_json(payload)
                assert seen.setdefault(key, slot['job']) == slot['job']
                if arm == 'review_only': assert slot['added_id'] == 'STOP'
                if arm == 'ordinary_next': assert slot['added_id'] == 'D005'
                if arm in ['evidence_aware', 'state_aware']:
                    key = 'evidence' if arm == 'evidence_aware' else 'state'
                    assert slot['added_id'] == value_for('select-' + sid + '-' + key)['added_id']
    return {'status': 'passed', 'source_manifest_entries': count, 'call_statuses': dict(statuses),
            'unique_sessions': len(sessions), 'usage': dict(usages), 'sum_call_elapsed_seconds': round(elapsed, 3),
            'actual_benchmark_queries': len(list((ROOT / 'calls').glob('initial-T*'))),
            'no_observed_tool_access': True, 'limits': ['Runtime identity based on fixed CLI model parameter; backend revisions not independently verified.',
             'All provider input/cache/output tokens are measured, dollar charges and Kimi usage are unavailable.']}


def validate_judge(sid):
    folder = ROOT / 'judge' / sid
    for n, h in read(folder / 'input-lock.json').items(): assert sha(folder / n) == h
    packet = read(folder / 'packet.json'); value = read(folder / 'result.json')
    assert set(value) == {'request_id', 'requirements', 'initial_diagnosis', 'answers', 'pairs'}
    assert value['request_id'] == sid
    assert isinstance(value['requirements'], list) and 3 <= len(value['requirements']) <= 6
    assert all(isinstance(s, str) for s in value['requirements'])
    diagnosis = value['initial_diagnosis']
    assert set(diagnosis) == {'category', 'reason', 'errors'}
    assert diagnosis['category'] in ['sufficient', 'missing_evidence', 'misused_evidence', 'both', 'uncertain']
    ids = {d['id'] for d in packet['sources']}
    def errors(items):
        assert isinstance(items, list)
        for item in items:
            assert set(item) == {'claim', 'source_ids', 'explanation'}
            assert isinstance(item['claim'], str) and isinstance(item['explanation'], str)
            assert isinstance(item['source_ids'], list) and set(item['source_ids']) <= ids
    errors(diagnosis['errors'])
    answers = {a['id']: a for a in value['answers']}
    expected = {a['id'] for a in packet['candidate_answers']}
    assert set(answers) == expected and len(answers) == len(value['answers'])
    for answer in answers.values():
        assert set(answer) == {'id', 'coverage', 'unsupported_claim_count', 'errors', 'missing_or_lost', 'rationale'}
        assert type(answer['coverage']) is int and 0 <= answer['coverage'] <= 4
        assert type(answer['unsupported_claim_count']) is int and answer['unsupported_claim_count'] >= 0
        errors(answer['errors'])
        assert answer['unsupported_claim_count'] == len(answer['errors'])
        assert isinstance(answer['missing_or_lost'], list) and all(isinstance(x, str) for x in answer['missing_or_lost'])
    pairs = set()
    for pair in value['pairs']:
        assert set(pair) == {'left', 'right', 'verdict', 'reason', 'source_ids'}
        assert pair['left'] in expected and pair['right'] in expected and pair['left'] != pair['right']
        key = tuple(sorted([pair['left'], pair['right']]))
        assert key not in pairs; pairs.add(key)
        assert pair['verdict'] in ['better', 'tie', 'worse', 'incomparable']
        assert set(pair['source_ids']) <= ids
    assert pairs == set(itertools.combinations(sorted(expected), 2))
    return value


def judge_status():
    records = []
    for folder in sorted((ROOT / 'judge').glob('T*')):
        record = {'request_id': folder.name, 'status': 'pending'}
        if (folder / 'result.json').exists():
            try:
                validate_judge(folder.name)
                record.update(status='valid', result_sha256=sha(folder / 'result.json'))
            except (ValueError, AssertionError, KeyError, TypeError) as error:
                record.update(status='invalid', error=str(error) or 'schema/coverage check failed', result_sha256=sha(folder / 'result.json'))
        records.append(record)
    return records


def analyze():
    verification = verify_core(); statuses = judge_status()
    dump(ROOT / 'verification.json', verification)
    dump(ROOT / 'judge-validation.json', statuses)
    mapping = read(ROOT / 'final-arm-map.json'); hidden = read(ROOT / 'judge-hidden-map.json')
    contrasts = [('state_aware', 'evidence_aware'), ('state_aware', 'review_only'), ('state_aware', 'ordinary_next'), ('evidence_aware', 'ordinary_next')]
    totals = {a + '_vs_' + b: Counter() for a, b in contrasts}
    classifications = Counter(); rows = []; unsupported = Counter(); coverage = Counter()
    for i in range(1, 11):
        sid = f'T{i:02d}'; row = {'request_id': sid, 'query_id': read(ROOT / 'inputs' / (sid + '.json'))['query_id']}
        try:
            judge = validate_judge(sid)
        except (OSError, ValueError, AssertionError, KeyError, TypeError):
            row['status'] = 'judge_missing_or_invalid'; rows.append(row)
            for key in totals: totals[key]['unknown'] += 1
            continue
        aliases = {job: alias for alias, job in hidden[sid].items()}
        grades = {a['id']: a for a in judge['answers']}
        classifications[judge['initial_diagnosis']['category']] += 1
        row.update(status='judged', initial_category=judge['initial_diagnosis']['category'], arms={}, comparisons={})
        for arm, slot in mapping[sid].items():
            if not isinstance(slot, dict) or slot.get('job') not in aliases: continue
            alias = aliases[slot['job']]; grade = grades[alias]
            row['arms'][arm] = {'added_id': slot['added_id'], 'answer_alias': alias,
                                'coverage': grade['coverage'], 'unsupported_claims': grade['unsupported_claim_count']}
            unsupported[arm] += grade['unsupported_claim_count']; coverage[arm] += grade['coverage']
        for left, right in contrasts:
            key = left + '_vs_' + right
            if left not in row['arms'] or right not in row['arms']:
                verdict, reason = 'unknown', 'Missing arm'
            else:
                a, b = row['arms'][left]['answer_alias'], row['arms'][right]['answer_alias']
                if a == b:
                    verdict, reason = 'identical', 'Same ordered context and shared answer, not independent quality tie.'
                else:
                    pair = next(p for p in judge['pairs'] if {p['left'], p['right']} == {a, b})
                    verdict = pair['verdict'] if pair['left'] == a else {'better': 'worse', 'worse': 'better', 'tie': 'tie', 'incomparable': 'incomparable'}[pair['verdict']]
                    reason = pair['reason']
            totals[key][verdict] += 1
            row['comparisons'][key] = {'verdict': verdict, 'reason': reason}
        rows.append(row)
    total = totals['state_aware_vs_evidence_aware']
    valid = sum(s['status'] == 'valid' for s in statuses)
    signal = (valid == 10 and total['unknown'] == 0 and total['better'] >= 3 and total['better'] > total['worse']
              and unsupported['state_aware'] <= unsupported['evidence_aware'] and totals['state_aware_vs_review_only']['better'] >= 1)
    changed = sum(mapping[s].get('state_aware', {}).get('added_id') != mapping[s].get('evidence_aware', {}).get('added_id')
                  for s in mapping if 'added_id' in mapping[s].get('state_aware', {}) and 'added_id' in mapping[s].get('evidence_aware', {}))
    dump(ROOT / 'results.json', {'rows': rows, 'comparisons': {k: dict(v) for k, v in totals.items()},
         'initial_categories': dict(classifications), 'coverage_sums_not_calibrated': dict(coverage),
         'unsupported_claims_by_arm': dict(unsupported), 'reader_state_selection_changes': changed,
         'valid_independent_judges': valid, 'predeclared_exploratory_signal': signal,
         'scope': 'Different-model method-blinded assessment, not human ground truth or statistical confirmation.'})
    previous = read(LEDGER)
    exposed = [read(ROOT / 'inputs' / (p.name.replace('initial-', '') + '.json'))['query_id'] for p in sorted((ROOT / 'calls').glob('initial-T*'))]
    remaining = [q for q in previous['untouched_queries'] if q not in exposed]
    dump(ROOT / 'development-exclusions.json', {'excluded_queries': previous['excluded_queries'] + exposed,
         'newly_exposed_queries': exposed, 'untouched_queries': remaining, 'untouched_queries_remaining': len(remaining)})
    print(json.dumps({'valid_judges': valid, 'state_selection_changes': changed, 'comparisons': {k: dict(v) for k, v in totals.items()},
          'exploratory_signal': signal, 'usage': verification['usage'], 'untouched': len(remaining)}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('stage', choices=['verify', 'judge-status', 'analyze'])
    stage = parser.parse_args().stage
    if stage == 'verify': print(json.dumps(verify_core(), indent=2))
    elif stage == 'judge-status': print(json.dumps(judge_status(), indent=2))
    else: analyze()
