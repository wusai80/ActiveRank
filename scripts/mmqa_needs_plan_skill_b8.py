"""Frozen one-call needs-planning intervention, same exposed16 B8 comparison."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import threading
import time

import mmqa_corrected_common_budget8 as base
from activeprobe.evidence_needs_plan import validate_needs_plan
from audit_mmqa_corrected_common_budget6 import audit_trace

e = base.e
ROOT = e.ROOT
PARENT = base.OUT
OUT = ROOT / 'outputs/mmqa-needs-plan-skill-b8-20261118'
WORK = Path('/private/tmp/activerank-mmqa-needs-plan-skill-b8-20261118')
SKILL = ROOT / 'skills/evidence-needs-planning'
save = base.save
LOCK = threading.Lock()
ATTEMPTS = 0
RETRIES = 0


def prompt():
    return (base.PROMPT + '\nBefore the existing source judgments and quotas, generate a minimal needs_plan. '
            'Add needs_plan to the same JSON object. Keep all existing fields. This is one planning-and-allocation call, not an extra search. '
            'Every source judgment must be consistent with needs_plan and its source_need_ids. '
            'Use only visible evidence IDs T01,T02,I01,I02,C01. Empty text/image source mappings are allowed when no requirement needs that source.\n\n'
            + (SKILL / 'references/planning-guide.md').read_text()
            + '\n\n' + (SKILL / 'references/output-contract.md').read_text()
            + '\n\nThe separate reader will receive exactly this unchanged instruction (provided here only to understand its evidence standard):\n<reader_contract>\n'
            + e.READER + '\n</reader_contract>\nYou remain the selector: return empty answers/evidence_ids and insufficient_evidence=true, plus needs_plan, sources, quotas and allocation_reason. Do not execute the reader task.')


def bind():
    e.OUT = OUT; e.WORK = WORK; e.save = save; e.transport.OUT = OUT
    sys.path.insert(0, str(base.b6.prior.shared.WHEEL))


def jid(stage, key):
    return hashlib.sha256(('needs-plan-skill-B8-v1:' + stage + ':' + key).encode()).hexdigest()[:20]


def prepare():
    assert not OUT.exists()
    bind()
    for name, digest in e.load(PARENT / 'delivery-manifest.json').items():
        assert e.sha(PARENT / name) == digest, name
    old = e.load(PARENT / 'protocol.json')
    assert old['reader_prompt'] == e.READER and old['model'] == e.transport.MODEL
    tables = e.load(PARENT / 'common-tables.json')
    oldjobs = {j['qid']: j['job_id'] for j in e.load(PARENT / 'selector-jobs.json')}
    jobs = []
    for q in old['questions']:
        qid = q['qid']; previous = oldjobs[qid]
        payload = e.load(PARENT / 'inputs' / f'{previous}.json')
        _, files, _ = e.evidence(qid, {'text': 2, 'image': 2})
        base.check_table(payload, tables[qid])
        job = jid('selector', qid); e.packet(job, payload, files)
        assert e.load(OUT / 'workspace-locks' / f'{job}.json') == e.load(PARENT / 'workspace-locks' / f'{previous}.json')
        jobs.append({'qid': qid, 'job_id': job, 'previous_job': previous})
    save(OUT / 'selector-jobs.json', sorted(jobs, key=lambda j: j['job_id']))
    for name in ('common-tables.json', 'labels-audit-only.json', 'sample-lock.json', 'sample-audit-only.json'):
        save(OUT / name, e.load(PARENT / name))
    code = [Path(__file__).resolve(), ROOT / 'activeprobe/evidence_needs_plan.py',
            ROOT / 'scripts/audit_mmqa_corrected_common_budget6.py', *[p for p in SKILL.rglob('*') if p.is_file()]]
    protocol = dict(questions=old['questions'], model=old['model'], selector_prompt=prompt(), reader_prompt=e.READER,
        intervention='Append generalized question-grounded needs planning and the actual reader contract to the original B8 selector prompt. Same one call and existing source-state judgments/quotas. No case-specific worked examples, former decisions, labels or outcomes supplied.',
        scope='Same16 exposed development questions. Prompt informed by previous failure audit. Not a held-out evaluation or an independent semantic review.',
        controls='All original B8 arms reused unchanged. Exact same input JSON/PNG bytes, rankings, preview2+2, common table and historical priors. Reader receives only original selected prefix evidence and C01; never the new plan.',
        cache='Reuse a prior B8 reader only when qid, selected IDs, prompt/model and complete workspace filename-to-byte-hash mapping match. Shared observations, not independent repetitions. No result-dependent reuse.',
        metrics='Official EM/F1 primary across all16; annotation coverage, abstention, quota changes separately. No oracle target allocation. Semantic review is exposed and qualitative, not independent correctness labels.',
        semantic_review=['question condition coverage', 'scope versus optional verification', 'premature entity commitment', 'material ambiguity and contradictions', 'reader-contract risks', 'source judgment consistent with plan'],
        maximum_new_selectors=16, maximum_new_readers=16, max_total_started_attempts=35, repeats=1, concurrency=3,
        retry='At most1 retry/job and3 total, exclusively empty stream plus exact pre-TLS disconnect. Archive original artifacts. Stop dispatch and drain on all other errors, including schema failures. No output-dependent repeats.',
        inputs={**old['inputs'], str(PARENT / 'delivery-manifest.json'): e.sha(PARENT / 'delivery-manifest.json')},
        code={**old['code'], **{str(p): e.sha(p) for p in code}})
    save(OUT / 'protocol.json', protocol)
    save(OUT / 'preflight-audit.json', {'identical_selector_workspaces': 16, 'unchanged_reader': True, 'same_sample': True, 'no_model_calls': True})
    save(OUT / 'prepared-manifest.json', {str(p.relative_to(OUT)): e.sha(p) for p in OUT.rglob('*') if p.is_file()})
    print(json.dumps({'prepared': True, 'questions': 16, 'max_successful_new_calls': 32}), flush=True)


def call(job, instruction):
    global ATTEMPTS, RETRIES
    folder = OUT / 'calls' / job
    def once():
        global ATTEMPTS
        with LOCK:
            if not (folder / 'validated.json').exists():
                assert ATTEMPTS < 35
                ATTEMPTS += 1
        e.verify_workspace(job)
        result = e.transport.call(job, WORK / job, instruction, True)
        e.verify_workspace(job)
        return result['response']
    try:
        return once()
    except Exception:
        with LOCK:
            target = OUT / 'failed-attempts' / job
            allowed = ((folder / 'failed.json').exists() and (folder / 'stdout.jsonl').read_bytes() == b''
                       and (folder / 'stderr.txt').read_text().strip() == base.TLS_ERROR and not target.exists() and RETRIES < 3)
            if not allowed:
                raise
            hashes = {p.name: e.sha(p) for p in folder.iterdir()}
            target.parent.mkdir(parents=True, exist_ok=True); folder.rename(target); RETRIES += 1
            save(OUT / 'retry-receipts' / f'{job}.json', {'reason': 'predeclared empty pre-TLS retry', 'hashes': hashes})
        print(json.dumps({'event': 'empty_pre_tls_retry', 'job_id': job}), flush=True)
        return once()


def validate_response(response, payload):
    base.validate(response['quotas'])
    assert response['answers'] == response['evidence_ids'] == [] and response['insufficient_evidence'] is True
    assert set(response['sources']) == {'text', 'image'} and isinstance(response['allocation_reason'], str)
    for source in response['sources'].values():
        probabilities = source['state_probabilities']
        assert set(probabilities) == {'sufficient_now', 'recoverable_within_horizon', 'outside_horizon'}
        assert all(type(v) in (int, float) and math.isfinite(v) and 0 <= v <= 1 for v in probabilities.values())
        assert abs(sum(probabilities.values()) - 1) < 1e-6
        assert all(isinstance(source[k], str) for k in ('required_information', 'established_information', 'missing_information', 'reason'))
    return validate_needs_plan(response['needs_plan'], payload['question'], [d['id'] for d in payload['documents'] + payload['images']])


def selectors(protocol):
    def one(j):
        response = call(j['job_id'], protocol['selector_prompt'])
        validation = validate_response(response, e.load(WORK / j['job_id'] / 'input.json'))
        save(OUT / 'decisions' / f"{j['qid']}.json", dict(j, response=response, structural_validation=validation))
        print(json.dumps({'stage': 'selector', 'qid': j['qid'], 'quotas': response['quotas']}), flush=True)
    base.batch(e.load(OUT / 'selector-jobs.json'), one)


def readers(protocol):
    prior = e.load(PARENT / 'reader-mappings.json'); tables = e.load(OUT / 'common-tables.json')
    mappings = []; jobs = []
    for q in protocol['questions']:
        qid = q['qid']; decision = e.load(OUT / 'decisions' / f'{qid}.json'); quota = decision['response']['quotas']
        payload, files, ids = e.evidence(qid, quota, reader=True)
        payload['question'] = q['question']; payload['documents'].append(base.table_record(tables[qid]))
        base.check_table(payload, tables[qid]); assert len(payload['documents']) + len(payload['images']) == 9
        job = jid('reader', json.dumps([qid, ids])); e.packet(job, payload, files)
        ref = {'root': str(OUT), 'work': str(WORK), 'call_id': job}; reused = False
        for previous in prior:
            if previous['qid'] != qid or previous['selected_doc_ids'] != ids:
                continue
            candidate = previous['reader']; root = Path(candidate['root']); oldjob = candidate['call_id']
            assert e.load(root / 'workspace-locks' / f'{oldjob}.json') == e.load(OUT / 'workspace-locks' / f'{job}.json')
            started = e.load(root / 'calls' / oldjob / 'started.json')
            assert started['model'] == protocol['model'] and started['prompt'] == e.READER
            ref = candidate; reused = True; break
        if not reused:
            jobs.append({'qid': qid, 'job_id': job})
        mappings.append({'qid': qid, 'arm': 'skill_llm', 'quotas': quota, 'selected_doc_ids': ids,
            'reader': ref, 'reused': reused, 'materialized_job': job, 'selector_call': decision['job_id']})
    save(OUT / 'reader-mappings.json', mappings); save(OUT / 'reader-jobs.json', jobs)
    print(json.dumps({'stage': 'readers', 'new': len(jobs), 'reused': 16 - len(jobs)}), flush=True)
    base.batch(jobs, lambda j: call(j['job_id'], e.READER))


def evaluate():
    labels = e.load(OUT / 'labels-audit-only.json'); mappings = e.load(OUT / 'reader-mappings.json')
    references = {qid: [[str(a['answer']) for a in label['answers']]] for qid, label in labels.items()}
    predictions = {r['qid']: base.receipt(r['reader'])['response']['answers'] for r in mappings}
    aggregate, scores = e.metric_functions()['evaluate_predictions'](predictions, references)
    rows = [dict(r, answers=predictions[r['qid']], scores=scores[r['qid']],
        candidate_support_covered={s.split(':')[1] for s in labels[r['qid']]['support_ids']} <= set(r['selected_doc_ids']),
        candidate_preview_union=sum(max(2, k) for k in r['quotas'].values()), reader_total_records=9) for r in mappings]
    old = e.load(PARENT / 'evaluation/results.json'); comparisons = {}
    for arm in base.ARMS:
        before = {r['qid']: r for r in old if r['arm'] == arm}
        comparisons[arm] = {'quota_changes': sum(r['quotas'] != before[r['qid']]['quotas'] for r in rows),
            **{key: {'wins': sum(r['scores'][key] > before[r['qid']]['scores'][key] for r in rows),
                     'losses': sum(r['scores'][key] < before[r['qid']]['scores'][key] for r in rows)} for key in ('list_em', 'list_f1')}}
    summary = {'n': 16, 'skill_llm': {**aggregate, 'exact_correct': sum(r['scores']['list_em'] == 1 for r in rows),
        'candidate_support_covered': sum(r['candidate_support_covered'] for r in rows), 'abstentions': sum(not r['answers'] for r in rows)},
        'controls': e.load(PARENT / 'evaluation/summary.json')['arms'], 'paired_comparisons': comparisons,
        'new_selectors': 16, 'new_readers': len(e.load(OUT / 'reader-jobs.json')), 'reused_readers': sum(r['reused'] for r in rows),
        'started_attempts': ATTEMPTS, 'empty_pre_tls_failures': RETRIES,
        'limitations': ['Same exposed16; development check only.', 'One reader observation/context; cache shares observations with controls.',
                        'Planner prompt and explicit visibility of reader contract change together.', 'Plans are not sent to reader; fixing a planning explanation alone cannot change an identical reader context.']}
    save(OUT / 'evaluation/results.json', rows); save(OUT / 'evaluation/summary.json', summary)
    print(json.dumps(base.b6.prior.shared.parent.native(summary)), flush=True)


def audit():
    bind(); protocol = e.verify(); sessions = set(); audited_readers = set()
    for j in e.load(OUT / 'selector-jobs.json'):
        job = j['job_id']; payload = e.load(WORK / job / 'input.json')
        assert e.load(OUT / 'workspace-locks' / f'{job}.json') == e.load(PARENT / 'workspace-locks' / f"{j['previous_job']}.json")
        response = e.load(OUT / 'decisions' / f"{j['qid']}.json")['response']
        assert response == e.load(OUT / 'calls' / job / 'validated.json')['response']
        validate_response(response, payload)
        session = audit_trace(OUT, WORK, job, protocol['selector_prompt']); assert session not in sessions; sessions.add(session)
    tables = e.load(OUT / 'common-tables.json'); questions = {q['qid']: q['question'] for q in protocol['questions']}
    labels = e.load(OUT / 'labels-audit-only.json'); rows = e.load(OUT / 'evaluation/results.json')
    predictions = {}
    for r in rows:
        qid = r['qid']; ref = r['reader']; root = Path(ref['root']); work = Path(ref['work']); job = ref['call_id']
        payload, _, ids = e.evidence(qid, r['quotas'], reader=True)
        payload['question'] = questions[qid]; payload['documents'].append(base.table_record(tables[qid]))
        assert payload == e.load(work / job / 'input.json') and ids == r['selected_doc_ids']
        assert r['quotas'] == e.load(OUT / 'decisions' / f'{qid}.json')['response']['quotas']
        assert e.load(root / 'workspace-locks' / f'{job}.json') == e.load(OUT / 'workspace-locks' / f"{r['materialized_job']}.json")
        assert {p.name: e.sha(p) for p in (work / job).iterdir()} == e.load(root / 'workspace-locks' / f'{job}.json')
        if (str(root), job) not in audited_readers:
            session = audit_trace(root, work, job, e.READER); assert session not in sessions; sessions.add(session)
            audited_readers.add((str(root), job))
        predictions[qid] = base.receipt(ref)['response']['answers']; assert predictions[qid] == r['answers']
        assert r['candidate_support_covered'] == ({s.split(':')[1] for s in labels[qid]['support_ids']} <= set(ids))
    aggregate, scores = e.metric_functions()['evaluate_predictions'](predictions, {q: [[str(a['answer']) for a in l['answers']]] for q, l in labels.items()})
    summary = e.load(OUT / 'evaluation/summary.json')
    assert all(summary['skill_llm'][k] == v for k, v in aggregate.items())
    assert all(r['scores'] == scores[r['qid']] for r in rows) and len(rows) == 16
    assert not list((OUT / 'calls').glob('*/failed.json'))
    failures = list((OUT / 'failed-attempts').glob('*/started.json'))
    for f in failures:
        folder = f.parent
        assert {p.name: e.sha(p) for p in folder.iterdir()} == e.load(OUT / 'retry-receipts' / f'{folder.name}.json')['hashes']
        assert (folder / 'stdout.jsonl').read_bytes() == b'' and (folder / 'stderr.txt').read_text().strip() == base.TLS_ERROR
    completed = len(list((OUT / 'calls').glob('*/validated.json')))
    assert completed == 16 + summary['new_readers']
    assert completed + len(failures) == summary['started_attempts'] <= 35
    assert len(failures) == summary['empty_pre_tls_failures'] <= 3
    result = {'verified_selector_contexts': 16, 'verified_reader_contexts': 16, 'official_scores_verified': 16,
        'new_successful_calls': completed, 'full_reads_and_images_verified': len(sessions),
        'identical_preview_bytes': True, 'unchanged_reader': True, 'no_labels_in_model_inputs': True,
        'semantic_correctness_verified': False, 'no_output_dependent_retries': True}
    save(OUT / 'execution-audit.json', result); print(json.dumps(result), flush=True)


def run():
    global ATTEMPTS, RETRIES
    bind(); protocol = e.verify()
    RETRIES = len(list((OUT / 'failed-attempts').glob('*/started.json')))
    ATTEMPTS = len(list((OUT / 'calls').glob('*/started.json'))) + RETRIES
    def status(phase, **kwargs):
        (OUT / 'status.json').write_text(json.dumps(dict(phase=phase, time=time.time(), **kwargs)) + '\n')
    try:
        status('selectors'); selectors(protocol); e.verify()
        status('readers'); readers(protocol); e.verify()
        status('evaluation'); evaluate(); audit(); status('complete')
        save(OUT / 'manifest.json', {str(p.relative_to(OUT)): e.sha(p) for p in OUT.rglob('*') if p.is_file()})
    except Exception as exc:
        status('stopped', error=str(exc)); raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('command', choices=('prepare', 'run', 'audit'))
    globals()[parser.parse_args().command]()
