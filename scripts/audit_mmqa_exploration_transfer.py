"""Verify frozen transfer inputs, model scopes, local decisions and support scores."""
from collections import Counter
from pathlib import Path
import json

import mmqa_exploration_transfer as run
from inspect_mmqa_library_structure import DEV, records, sha
from mmqa_need_guided import save


def main():
    out = run.OUT
    load = run.load
    protocol = run.verify()
    assert load(out / 'status.json')['phase'] == 'completed'
    for name, digest in load(out / 'manifest.json').items():
        assert sha(out / name) == digest
    exclusions = load(out / 'exclusion-audit.json')
    for name, digest in exclusions['sources'].items():
        assert sha(name) == digest
    assert not ({q['qid'] for q in protocol['questions']} & set(exclusions['excluded_qids']))
    original = load(run.previous.OUT / 'protocol.json')
    assert original['code'][str(Path(run.policy.__file__))] == sha(run.policy.__file__)
    pools = load(out / 'pools.json')
    rankings = load(run.source.SOURCE / 'rankings.json')
    selected = {r['qid']: r for r in load(out / 'selection-audit-only.json')}
    gold = {}
    population = Counter()
    for q in records(DEV):
        support = {(s['doc_part'], s['doc_id']) for s in q['supporting_context']}
        if {lib for lib, did in support} == {'table', 'image'}:
            counts = Counter(lib for lib, did in support)
            population[(counts['table'], counts['image'])] += 1
        if q['qid'] in selected:
            gold[q['qid']] = support
    case_reports = []
    sessions = []
    for row in load(out / 'evaluation/results.json'):
        qid, job, x = row['qid'], row['job_id'], row['preview_x']
        call = out / 'calls' / job
        validated = load(call / 'validated.json')
        start = load(call / 'started.json')
        assert start['prompt'] == protocol['prompts'][str(x)] == run.prompt(x)
        assert start['model'] == protocol['model']
        assert start['input_sha256'] == sha(out / 'inputs' / (job + '.json'))
        assert validated['trace_sha256'] == sha(call / 'stdout.jsonl')
        replay = run.transport.validate_trace(call / 'stdout.jsonl', run.WORK / job, True)
        assert replay['response'] == validated['response'] == row['response']
        assert replay['opened_images'] == x
        sessions.append(validated['session_id'])
        payload = load(out / 'inputs' / (job + '.json'))
        assert set(payload) == {'question', 'budget_records', 'libraries', 'retrieval_description', 'documents', 'images'}
        assert payload['budget_records'] == 7
        assert len(payload['documents']) == len(payload['images']) == x
        assert payload['question'] == selected[qid]['question']
        assert all(len(d['content'].split()) <= 120 for d in payload['documents'])
        assert pools[qid] == {'table': rankings[qid]['table'][:7], 'image': rankings[qid][run.VIEW][:7]}
        solution = run.allocate(row['response'], payload, {'table': 7, 'image': 7}, budget=7)
        assert solution == row['allocation']
        needed = {lib: max(rankings[qid]['table' if lib == 'table' else run.VIEW].index(did) + 1
                          for k, did in gold[qid] if k == lib) for lib in ('table', 'image')}
        assert needed == selected[qid]['views'][run.VIEW]['min_prefix_depths']
        assert min(needed.values()) > x and sum(needed.values()) <= 7
        expected = all(solution['quotas'][lib] >= needed[lib] for lib in needed)
        assert row['evaluation']['all_support'] == expected
        for arm, quotas in protocol['fixed_comparators'].items():
            assert row['fixed_comparators'][arm]['all_support'] == all(quotas[lib] >= needed[lib] for lib in needed)
        case_reports.append({'qid': qid, 'question': payload['question'], 'preview_x': x,
                             'official_support_counts': dict(Counter(lib for lib, did in gold[qid])),
                             'required_prefixes_audit_only': needed, 'allocation': solution,
                             'all_support': expected,
                             'missed_queues': [lib for lib in needed if solution['quotas'][lib] < needed[lib]],
                             'queue_judgments': row['response']['queues'],
                             'preview_titles': {lib: [d['title'] for d in payload['documents'] + payload['images'] if d['library'] == lib] for lib in ('table', 'image')}})
    assert len(sessions) == len(set(sessions)) == protocol['call_cap']
    primary = [r for r in case_reports if r['preview_x'] == 1]
    primary_action_pairs = Counter(tuple(r['queue_judgments'][lib]['action'] for lib in ('table', 'image')) for r in primary)
    report = {'audit_passed': True, 'new_calls': len(sessions), 'all_model_reads_within_supplied_previews': True,
              'allocator_matches_frozen_parent_bytes': True, 'model_output_retries': 0,
              'primary_action_pairs': [{'table': t, 'image': i, 'count': n} for (t, i), n in sorted(primary_action_pairs.items())],
              'official_support_structure_all485': [{'tables': t, 'images': i, 'questions': n} for (t, i), n in sorted(population.items())],
              'selection_limitation': 'All7 selected questions have one annotated table and one annotated image. More depth is needed to reach ranked evidence, not to accumulate multiple annotated records within each queue. The entire485 table-image population has exactly one annotated supporting table per query.',
              'interpretation': 'This tests one-shot search-depth allocation from sparse previews. It does not test balanced multi-record evidence accumulation, answer accuracy, sequential feedback, or population generalization. Official support absence can have alternative-evidence exceptions.',
              'case_reports': case_reports}
    save(out / 'interpretation-audit.json', report)
    save(out / 'audit-manifest.json', {'interpretation-audit.json': sha(out / 'interpretation-audit.json'), str(Path(__file__).resolve()): sha(__file__)})
    print(json.dumps({k: v for k, v in report.items() if k != 'case_reports'}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
