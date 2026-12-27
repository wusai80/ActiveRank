"""Read-only replay audit and paired diagnostic report after frozen inference."""
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from activeprobe.exploration_budget import allocate
from inspect_mmqa_library_structure import sha
from mmqa_need_guided import save
import mmqa_exploration_budget_pilot as pilot


def audit():
    out = pilot.OUT
    load = pilot.load
    protocol = pilot.verify()
    assert load(out / 'status.json')['phase'] == 'completed'
    for root in (out, pilot.PARENT, pilot.PREVIOUS):
        for name, digest in load(root / 'manifest.json').items():
            assert sha(root / name) == digest, str(root / name)
    jobs = load(out / 'estimator-jobs.json')
    mappings = load(out / 'reader-mappings.json')
    actual = load(out / 'evaluation/results.json')
    direct = {r['qid']: r for r in load(pilot.PARENT / 'evaluation/results.json') if r['arm'] == 'preview'}
    curves = {r['qid']: r for r in load(pilot.PREVIOUS / 'evaluation/results.json')}
    questions = {q['qid']: q['question'] for q in protocol['questions']}
    pools = load(pilot.PARENT / 'pools.json')
    tables = load(pilot.PARENT / 'table-catalog.json')
    images = load(pilot.PARENT / 'image-catalog.json')
    png = load(pilot.PARENT / 'png-receipts.json')
    reports = []
    for row in actual:
        qid = row['qid']
        job = next(j for j in jobs if j['qid'] == qid)
        call = out / 'calls' / job['job_id']
        validated = load(call / 'validated.json')
        assert sha(call / 'stdout.jsonl') == validated['trace_sha256']
        start = load(call / 'started.json')
        assert start['prompt'] == protocol['prompt'] and start['model'] == protocol['model']
        assert start['input_sha256'] == job['workspace_files']['input.json']
        # Audit original transcript again, without generating a new response.
        replay = pilot.transport.validate_trace(call / 'stdout.jsonl', pilot.WORK / job['job_id'], True)
        assert replay['response'] == validated['response'] and replay['opened_images'] == 4
        payload = load(out / 'inputs' / (job['job_id'] + '.json'))
        solution = allocate(validated['response'], payload, {'table': 8, 'image': 8})
        assert solution == load(out / 'allocations' / (qid + '.json'))
        assert solution['quotas'] == row['quotas']
        assert row['doc_ids'] == pilot.direct.prefix(pools[qid], row['quotas'])
        # Reconstruct byte-identical reader context, including all image hashes.
        reader_payload = {'question': questions[qid], 'documents': [], 'images': []}
        hashes = {}
        i = 0
        for did in sorted(row['doc_ids']['table']):
            i += 1
            reader_payload['documents'].append(dict(id=f'E{i:02d}', **tables[did]))
        for did in sorted(row['doc_ids']['image']):
            i += 1
            name = f'E{i:02d}.png'
            reader_payload['images'].append({'id': f'E{i:02d}', 'title': images[did]['title'], 'file': name})
            hashes[name] = sha(png[did]['path'])
        sig = hashlib.sha256(json.dumps({'payload': reader_payload, 'image_sha256': hashes}, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        assert sig == row['context_sha256']
        reader_root = Path(row['call_root'])
        reader_call = reader_root / 'calls' / row['call_id']
        reader = load(reader_call / 'validated.json')
        reader_start = load(reader_call / 'started.json')
        assert load(reader_root / 'inputs' / (row['call_id'] + '.json')) == reader_payload
        assert reader_start['prompt'] == protocol['reader_prompt'] and reader_start['model'] == protocol['model']
        assert reader['trace_sha256'] == sha(reader_call / 'stdout.jsonl')
        assert row['response'] == reader['response']
        reports.append({'qid': qid, 'question': questions[qid], 'queues': validated['response']['queues'],
                        'needs': validated['response']['needs'], 'allocation': solution,
                        'em': row['scores']['list_em'], 'all_support': row['all_support'],
                        'direct': {'quotas': direct[qid]['quotas'], 'em': direct[qid]['scores']['list_em'], 'all_support': direct[qid]['all_support']},
                        'curves': {'quotas': curves[qid]['quotas'], 'em': curves[qid]['scores']['list_em'], 'all_support': curves[qid]['all_support']}})
    pairs = {}
    for other in ('direct', 'curves'):
        pairs[other] = {
            'answer_wins': [r['qid'] for r in reports if r['em'] > r[other]['em']],
            'answer_losses': [r['qid'] for r in reports if r['em'] < r[other]['em']],
            'support_gains': [r['qid'] for r in reports if r['all_support'] and not r[other]['all_support']],
            'support_losses': [r['qid'] for r in reports if not r['all_support'] and r[other]['all_support']]}
    report = {'audit_passed': True, 'questions': len(reports), 'paired_comparisons': pairs,
              'correct_with_all_official_support': sum(r['em'] == 1 and r['all_support'] for r in reports),
              'exploration_slots': sum(s['kind'] == 'exploration' for r in reports for s in r['allocation']['steps']),
              'filler_slots': sum(s['kind'] == 'fixed_budget_filler' for r in reports for s in r['allocation']['steps']),
              'queries_with_competing_exploration_queues': sum(sum(v > 0 for v in r['allocation']['exploration_weights'].values()) >= 2 for r in reports),
              'queries_with_one_exploration_queue': sum(sum(v > 0 for v in r['allocation']['exploration_weights'].values()) == 1 for r in reports),
              'attribution_caution': 'When only one queue has exploration pressure, its numeric priority cannot affect relative allocation: observed anchor floors and the action choice determine the result. Such cases do not validate relative exploration-value estimation.',
              'case_reports': reports,
              'limitations': ['Exposed diagnostic cases; method was developed after inspecting prior failures.',
                              'No blinded held-out efficacy claim; reader context caching removes same-context rerun variation but not context sensitivity.',
                              'Same4-record previews;1-2-record previews and sequential observation updates remain untested.',
                              'Ordinal policy weights and diminishing shares are uncalibrated; this is a mechanism prototype.']}
    save(out / 'interpretation-audit.json', report)
    save(out / 'interpretation-audit-manifest.json', {'interpretation-audit.json': sha(out / 'interpretation-audit.json'),
                                                   str(Path(__file__)): sha(__file__)})
    print(json.dumps({k: v for k, v in report.items() if k != 'case_reports'}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    audit()
