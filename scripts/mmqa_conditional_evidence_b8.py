"""Candidate-conditioned one-call prefix allocation on the frozen exposed16."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import statistics

import mmqa_needs_plan_skill_b8 as runner
from activeprobe.conditional_evidence import validate_conditional_response

e = runner.e; base = runner.base; ROOT = runner.ROOT
ORIGINAL = base.OUT
PREVIOUS = runner.OUT
OUT = ROOT / 'outputs/mmqa-conditional-evidence-b8-20261118'
WORK = Path('/private/tmp/activerank-mmqa-conditional-evidence-b8-20261118')
INSTALLED = Path('/Users/wusai/.codex/skills/evidence-needs-planning')
HOLD = Path('/private/tmp/activerank-conditional-evidence-skill-hold-20261118')
save = runner.save

CONDITIONAL = '''
Replace a source-global needs judgment with a candidate-conditioned condition
matrix. One hypothesis is one internally consistent assignment of the unresolved
entities/relations in the question; it may contain multiple entities for a
comparison or a chain. Do not treat each half of a comparison as a complete
hypothesis. Do not merge a supported condition of H1 with a condition of H2.

Use 1 to 4 material hypotheses. If different visible records support different
partial candidates, preserve those candidate interpretations when they could
change which source is missing information. An unresolved variable is allowed;
do not invent candidate names or unseen evidence. Do not manufacture alternatives
for spelling, ordinary synonyms or routine arithmetic unless a substantive
conflict makes them material. The most salient visible match is not automatically
the final candidate. Absence of evidence is open, not conflicted.

List a small common set of requirements, anchored to exact question spans.
Kinds: explicit_constraint, given_scope, computation. Sources are any subset of
text,image,table, including [] for given framing or pure computation. The fixed
table cannot be deepened. A source listed for an unresolved requirement means it
could supply that fact, not that every listed source must prove it independently.

For EVERY hypothesis include EVERY requirement once. Condition statuses:
supported (visible evidence supports it FOR THIS SAME hypothesis), open (missing),
conflicted (visible evidence conflicts), given (only given_scope), compute (only
computation, to execute once its input facts are resolved). Supported/conflicted
conditions must cite visible evidence IDs. Given and compute may cite nothing.
Do not silently declare an answer constraint given to make a branch complete.

For each source, open_hypotheses MUST list exactly all hypothesis IDs with at
least one open/conflicted condition whose requirement lists that source, including
deprioritized hypotheses. If the source is complete for H1 and incomplete for H2,
H2 stays on this list. Explain recovery prospects for these candidate-specific
gaps using visible heads and the unchanged advisory priors. An open condition
does not prove that the horizon contains its evidence.

Choose which hypotheses to protect and which to deprioritize, with reasons. At
least one must be protected. The final prefixes MUST retain all text/image
records cited by supported/given conditions of every protected hypothesis.
Question scope and the table are fixed; citations to C01 consume no candidate
budget. A deprioritized hypothesis need not have its records retained, but its
open needs cannot be hidden from source_decisions. Choose joint quotas directly,
not by enumerating all quota splits. Prefer evidence that could complete one
consistent interpretation or distinguish the competing interpretations; do not
close a source globally just because it meets a condition for a different one.
The program audits these invariants but does NOT repair your choice or rerank.

Return only ONE JSON object with exactly these fields:
answers: []; evidence_ids: []; insufficient_evidence: true;
requirements: list of {id, question_span, kind, relation, sources};
hypotheses: list of {id, interpretation, anchor_ids, priority, priority_reason,
  conditions: [{requirement_id, status, evidence_ids, note}]};
source_decisions: {text: {open_hypotheses, recovery_reason},
                   image: {open_hypotheses, recovery_reason}};
quotas: {text: integer, image: integer}; allocation_reason: string.

anchor_ids are visible records supporting a partial interpretation, or [] for an
unbound variable. They do not assert a final answer. priority is protected or
deprioritized. Keep each condition note under20 words, each priority/recovery
reason under50 words, allocation_reason under100 words. These are concise audit
statements, not a transcript of deliberation. Use only T01,T02,I01,I02,C01 as
evidence IDs. Keep answers/evidence_ids empty; do not perform the reader task.
'''


def prompt():
    return (base.PROMPT.split('For each source provide')[0]
            + (runner.SKILL / 'references/planning-guide.md').read_text()
            + '\n\n' + CONDITIONAL
            + '\nThe separate answer reader uses this unchanged contract:\n<reader_contract>\n'
            + e.READER + '\n</reader_contract>\nYou are the selector. Return the conditional schema above, not a reader answer.')


def tree(path):
    return {str(p.relative_to(path)): e.sha(p) for p in path.rglob('*') if p.is_file()}


def jid(stage, key):
    return hashlib.sha256(('conditional-evidence-B8-v1:' + stage + ':' + key).encode()).hexdigest()[:20]


def configure():
    runner.OUT = OUT; runner.WORK = WORK; runner.PARENT = ORIGINAL
    runner.jid = jid; runner.validate_response = validate_conditional_response
    runner.selectors = selectors; runner.readers = readers; runner.evaluate = evaluate
    runner.bind()


def prepare():
    assert not OUT.exists(); configure()
    for root in (ORIGINAL, PREVIOUS):
        for name, digest in e.load(root / 'delivery-manifest.json').items():
            assert e.sha(root / name) == digest, (root, name)
    old = e.load(ORIGINAL / 'protocol.json')
    assert old['model'] == e.transport.MODEL and old['reader_prompt'] == e.READER
    jobs = []
    for j in e.load(ORIGINAL / 'selector-jobs.json'):
        payload = e.load(ORIGINAL / 'inputs' / f"{j['job_id']}.json")
        _, images, _ = e.evidence(j['qid'], {'text': 2, 'image': 2})
        job = jid('selector', j['qid']); e.packet(job, payload, images)
        assert e.load(OUT / 'workspace-locks' / f'{job}.json') == e.load(ORIGINAL / 'workspace-locks' / f"{j['job_id']}.json")
        jobs.append({'qid': j['qid'], 'job_id': job, 'previous_job': j['job_id']})
    diagnostic = ['c81c4000f886ed9ebe29f8989088575e', 'f7739df52f119fe84b28397227f758b7', 'c74dd894346bf5f67c12380dbfe635ea']
    jobs.sort(key=lambda j: (diagnostic.index(j['qid']) if j['qid'] in diagnostic else 3, j['job_id']))
    save(OUT / 'selector-jobs.json', jobs)
    for name in ('common-tables.json', 'labels-audit-only.json', 'sample-lock.json', 'sample-audit-only.json'):
        save(OUT / name, e.load(ORIGINAL / name))
    code = [Path(__file__).resolve(), ROOT / 'activeprobe/conditional_evidence.py', Path(runner.__file__).resolve(),
            ROOT / 'scripts/audit_mmqa_corrected_common_budget6.py', runner.SKILL / 'references/planning-guide.md']
    protocol = dict(questions=old['questions'], model=old['model'], selector_prompt=prompt(), reader_prompt=e.READER,
        method='candidate_conditioned_llm',
        intervention='Replace flat source needs with candidate-by-requirement states, explicit protected/deprioritized branches, candidate-conditioned open-source sets and enforced retention of observed evidence supporting protected branches. LLM directly chooses quotas in the same call; no quota enumeration, automatic quota repair, reranking or extra planning call.',
        scope='Same16 exposed development questions. First3 previous diagnostic failures run as a structural integration gate before remaining13; no selection of outcomes and no prompt changes based on the gate. Gate checks formal invariants, not semantic truth. Full16 is the outcome denominator.',
        controls='OriginalB8 and previous planning-skill arm, unchanged. Identical preview2+2 text/image bytes, C01, rankings, historical priors, final8 plus table, model and reader. No plans sent to reader.',
        limitations=['Not held-out and only one observation/context.', 'Prompt/schema and retention invariant change together, not a clean single-factor causal isolation.', 'Formal candidate bookkeeping cannot ensure semantic truth, exhaustive candidates, calibrated recovery or correct interpretation.', 'Source lists are possible information providers; two listed sources do not imply both are necessary.', 'One source closed for one candidate is not globally closed. No forced balanced allocation.'],
        metrics='Official EM/F1 first; annotation coverage, abstention, quota changes, conditional closure and retention floors separately. No answer/label repair.',
        cache='Frozen reader responses may be reused across both completedB8 pools only if qid, selected IDs, model, prompt and exact workspace filename-byte hashes match. Reuse is a shared observation, not a replication.',
        new_selectors=16, max_new_readers=16, max_total_started_attempts=35, concurrency=3, repeats=1,
        retry='At most1 per job and3 total solely empty stream plus exact pre-TLS error. No retries for poor decisions, schema violations or answers. Stop/drain on other failures.',
        skill_isolation={'installed': str(INSTALLED), 'temporary_hold': str(HOLD), 'hashes': tree(INSTALLED), 'rule': 'Temporarily move only the experimental skill before inference; restore exact bytes in finally. Never modify unrelated skills or global config.'},
        inputs={**old['inputs'], **{str(root / 'delivery-manifest.json'): e.sha(root / 'delivery-manifest.json') for root in (ORIGINAL, PREVIOUS)}},
        code={**old['code'], **{str(p): e.sha(p) for p in code}})
    save(OUT / 'protocol.json', protocol)
    save(OUT / 'preflight-audit.json', {'same16': True, 'identical_selector_workspace_hashes': 16, 'unchanged_reader': True, 'conditional_invariant_tests': 7})
    save(OUT / 'prepared-manifest.json', tree(OUT))
    print(json.dumps({'prepared': True, 'questions': 16, 'first_gate': diagnostic, 'max_new_calls': 32}), flush=True)


def selectors(protocol):
    jobs = e.load(OUT / 'selector-jobs.json')
    def one(j):
        response = runner.call(j['job_id'], protocol['selector_prompt'])
        validation = validate_conditional_response(response, e.load(WORK / j['job_id'] / 'input.json'))
        save(OUT / 'decisions' / f"{j['qid']}.json", dict(j, response=response, structural_validation=validation))
        print(json.dumps({'stage': 'selector', 'qid': j['qid'], 'quotas': response['quotas'], 'open': validation['open_hypotheses_by_source']}), flush=True)
    base.batch(jobs[:3], one)
    save(OUT / 'mechanism-gate.json', {'formal_invariants_passed': 3, 'semantic_correctness_verified': False, 'no_outcome_based_gate': True})
    base.batch(jobs[3:], one)


def readers(protocol):
    pool = [r for root in (ORIGINAL, PREVIOUS) for r in e.load(root / 'reader-mappings.json')]
    tables = e.load(OUT / 'common-tables.json'); jobs = []; mappings = []
    for q in protocol['questions']:
        qid = q['qid']; decision = e.load(OUT / 'decisions' / f'{qid}.json'); quota = decision['response']['quotas']
        payload, files, selected = e.evidence(qid, quota, reader=True)
        payload['question'] = q['question']; payload['documents'].append(base.table_record(tables[qid]))
        base.check_table(payload, tables[qid]); assert len(payload['documents']) + len(payload['images']) == 9
        job = jid('reader', json.dumps([qid, selected])); e.packet(job, payload, files)
        ref = {'root': str(OUT), 'work': str(WORK), 'call_id': job}; reused = False
        for old in pool:
            if old['qid'] != qid or old['selected_doc_ids'] != selected: continue
            candidate = old['reader']; root = Path(candidate['root']); oldjob = candidate['call_id']
            assert e.load(root / 'workspace-locks' / f'{oldjob}.json') == e.load(OUT / 'workspace-locks' / f'{job}.json')
            started = e.load(root / 'calls' / oldjob / 'started.json')
            assert started['model'] == protocol['model'] and started['prompt'] == e.READER
            ref = candidate; reused = True; break
        if not reused: jobs.append({'qid': qid, 'job_id': job})
        mappings.append({'qid': qid, 'arm': 'candidate_conditioned_llm', 'quotas': quota, 'selected_doc_ids': selected,
            'reader': ref, 'reused': reused, 'materialized_job': job, 'selector_call': decision['job_id']})
    save(OUT / 'reader-mappings.json', mappings); save(OUT / 'reader-jobs.json', jobs)
    print(json.dumps({'stage': 'readers', 'new': len(jobs), 'reused': 16 - len(jobs)}), flush=True)
    base.batch(jobs, lambda j: runner.call(j['job_id'], e.READER))


def evaluate():
    labels = e.load(OUT / 'labels-audit-only.json'); maps = e.load(OUT / 'reader-mappings.json')
    refs = {q: [[str(a['answer']) for a in l['answers']]] for q, l in labels.items()}
    predictions = {r['qid']: base.receipt(r['reader'])['response']['answers'] for r in maps}
    aggregate, scores = e.metric_functions()['evaluate_predictions'](predictions, refs)
    rows = [dict(r, answers=predictions[r['qid']], scores=scores[r['qid']],
                 candidate_support_covered={s.split(':')[1] for s in labels[r['qid']]['support_ids']} <= set(r['selected_doc_ids']),
                 candidate_preview_union=sum(max(2, k) for k in r['quotas'].values()), reader_total_records=9) for r in maps]
    pools = {arm: [r for r in e.load(ORIGINAL / 'evaluation/results.json') if r['arm'] == arm] for arm in base.ARMS}
    pools['previous_needs_skill'] = e.load(PREVIOUS / 'evaluation/results.json')
    controls = {}; paired = {}
    for name, rr in pools.items():
        before = {r['qid']: r for r in rr}
        metrics, _ = e.metric_functions()['evaluate_predictions']({r['qid']: r['answers'] for r in rr}, refs)
        controls[name] = dict(metrics, exact_correct=sum(r['scores']['list_em'] == 1 for r in rr), candidate_support_covered=sum(r['candidate_support_covered'] for r in rr))
        paired[name] = {'quota_changes': sum(r['quotas'] != before[r['qid']]['quotas'] for r in rows),
            **{k: {'wins': sum(r['scores'][k] > before[r['qid']]['scores'][k] for r in rows),
                    'losses': sum(r['scores'][k] < before[r['qid']]['scores'][k] for r in rows)} for k in ('list_em', 'list_f1')}}
    metrics = dict(aggregate, exact_correct=sum(r['scores']['list_em'] == 1 for r in rows),
                   candidate_support_covered=sum(r['candidate_support_covered'] for r in rows), abstentions=sum(not r['answers'] for r in rows))
    # The inherited context/score auditor expects the legacy skill_llm key.
    # Method and row labels explicitly identify this new arm.
    summary = dict(n=16, method='candidate_conditioned_llm', skill_llm=metrics, controls=controls,
                   paired_comparisons=paired, new_selectors=16, new_readers=len(e.load(OUT / 'reader-jobs.json')),
                   reused_readers=sum(r['reused'] for r in rows), started_attempts=runner.ATTEMPTS, empty_pre_tls_failures=runner.RETRIES)
    save(OUT / 'evaluation/results.json', rows); save(OUT / 'evaluation/summary.json', summary)
    print(json.dumps(base.b6.prior.shared.parent.native(summary)), flush=True)


def run():
    configure(); protocol = e.verify()
    if (OUT / 'status.json').exists() and e.load(OUT / 'status.json')['phase'] == 'complete':
        raise ValueError('Completed trial; do not repeat inference')
    expected = protocol['skill_isolation']['hashes']
    assert INSTALLED.is_dir() and tree(INSTALLED) == expected and not HOLD.exists()
    shutil.move(str(INSTALLED), str(HOLD))
    original_verify = e.verify
    def verify():
        p = original_verify()
        assert not INSTALLED.exists() and tree(HOLD) == expected
        return p
    e.verify = verify
    try:
        runner.run()
    finally:
        assert not INSTALLED.exists() and tree(HOLD) == expected
        shutil.move(str(HOLD), str(INSTALLED)); assert tree(INSTALLED) == expected
        save(OUT / 'skill-installation-restored.json', {'restored': True, 'hashes': expected})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('command', choices=('prepare', 'run'))
    globals()[parser.parse_args().command]()
