"""Prospective training-free four-arm confirmation, at most90 model calls.

Original initial planning/filtering and pilot aggregation remain immutable.
No support labels are loaded until all30 terminal selections are sealed.
"""
import argparse
from collections import Counter
from copy import deepcopy
import fcntl
import gzip
import json
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, '/private/tmp/activerank-wide-eval-deps-20261124')
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT/'scripts'))
import mmqa_wide64_dynamic as old
from activeprobe.aggregate_once import pack, validate
from activeprobe.aggregate_comparison import METHODS, prepare_selection, compare

POOL = ROOT/'outputs/mmqa-aggregate30-pool-20261126'
OUT = ROOT/'outputs/mmqa-aggregate30-run-20261126'
PRIOR = ROOT/'outputs/mmqa-confirmation37-run-20261125'
PROMPT = ROOT/'prompts/aggregate-once-v1.txt'
load, sha, write, save = old.load, old.sha, old.write, old.save


def status(stage, **extra):
    obj = dict(status=stage, updated_unix=time.time(), assigned=30,
        completed=len(list((OUT/'terminal').glob('*.json'))),
        valid_model_returns=len(list((OUT/'calls').glob('*/validated.json'))),
        attempts=len(old.attempts()), **extra)
    tmp = OUT/'status.next.json'; tmp.write_text(json.dumps(obj, indent=2)+'\n'); tmp.replace(OUT/'status.json')


def verify(protocol):
    for name, digest in protocol['input_hashes'].items(): assert sha(name) == digest, name


def prepare():
    assert not OUT.exists()
    for lock in ('preparation-lock.json', 'corpus-lock.json'):
        for n, h in load(POOL/lock)['hashes'].items(): assert sha(POOL/n) == h
    assert sha(POOL/'rankings.json') == load(POOL/'rankings-lock.json')['rankings_sha256']
    qs = load(POOL/'inference-questions.json')
    assert len(qs) == 30 and all(set(q) == {'index', 'qid', 'question'} for q in qs)
    OUT.mkdir()
    table_map = {t['id']: dict(title=t['title'], table_name=t['table']['table_name'],
        header=[c['column_name'] for c in t['table']['header']],
        rows=[[c['text'] for c in row] for row in t['table']['table_rows']]) for t in load(POOL/'common-tables.json')}
    write(OUT/'common-tables.json', {q['qid']: table_map[q['metadata']['table_id']] for q in load(POOL/'questions.json')})
    shutil.copyfile(PRIOR/'legacy-initial-config.json', OUT/'legacy-initial-config.json')
    original = load(PRIOR/'protocol.json')
    proto = dict(questions=qs, model=old.native.MODEL, effort=old.native.EFFORT,
        config=original['config'], needs_prompt=original['needs_prompt'], parameter_prompt=original['parameter_prompt'],
        aggregation_prompt=PROMPT.read_text(), total_paid_budget=30, metadata_horizon=36,
        initial_depths=dict(text=2, image=2), checkpoint_paid=8, methods=list(METHODS),
        max_model_calls=90, max_attempts=94, max_no_output_transport_retries=4,
        request_start_spacing_seconds=15, concurrency=1,
        transport='Serial, same GPT model/effort. Minimum15seconds between starts; no concurrent calls. Timing is transport-only, no selector changes. At most4 verified no-output retries, never retry a semantic response.',
        authorization='User explicitly chose original pipeline with maximum60 shared initial+30feedback calls on20261126.',
        selection=load(POOL/'sample-lock.json'),
        initial_procedure='Original two-call needs/parameter planning on2+2, B30/H36 rebase, original v4 need-conditioned filters and source quotas. No model training or parameter tuning.',
        feedback_procedure='Same pilot prompt and validator after8 static-jump selections. One shared fresh response; no answer generation. If original initial plan uses fewer than8 records, all arms retain it and omit feedback; never exclude or replace that query.',
        comparisons={'static_jump':'Original initial quotas, frozen cheap-cue jump.',
            'candidate_only':'Feedback ordinal candidate priorities, original source quotas; ignore feedback stop.',
            'candidate_stop':'Same as candidate_only, but honor supported feedback stop at shared8.',
            'joint_dynamic':'Same priorities and stop, plus direct feedback source quotas under B30.'},
        budget='Same B30 ceiling, H36, irrevocable paid checkpoint. Original early stops retained. For initial plans8..29, joint may spend more than baseline; report actual counts and full30-static subset separately. Metadata-only previews free of record slots, not free of inference tokens.',
        failure='Initial semantic failure: identical raw15+15 fallback in all4 arms. Feedback semantic failure: identical baseline in all4. No repair/resampling. Three consecutive initial contract failures block for audit. Transport failure pauses dispatch unless positively verified no-output retry is available.',
        scoring='All official text/image supports covered; no final reader/accuracy calls. Continuations are offline selected-record plans. Gold loaded only after every terminal is sealed. Cost includes all fresh initial and feedback calls.',
        diagnostic='After plan sealing, measure fixed-quota versus freely allocated oracle feasibility with all8 checkpoint records irrevocable. Oracle never influences inputs or selection.',
        limitations=['Question-disjoint official train questions, some shared documents; no pretraining or source-component independence claim.',
            'Ablations reuse one jointly elicited response; no independently elicited fixed-quota judgments.',
            'Aggregation also entails rereading and H36 metadata exposure; not isolated proof of aggregation alone.'])
    pins = [Path(__file__), Path(old.__file__), Path(old.native.__file__), PROMPT,
            ROOT/'scripts/mmqa_conditional_acquisition_pilot.py',
            ROOT/'configs/need-conditioned-dependencies-v4.json',
            OUT/'common-tables.json', OUT/'legacy-initial-config.json', PRIOR/'protocol.json']
    pins += list((ROOT/'activeprobe').glob('*.py'))
    pins += [POOL/n for n in ('protocol.json', 'sample-lock.json', 'inference-questions.json', 'questions.json',
        'rankings.json', 'rankings-lock.json', 'image-embeddings.json', 'image-receipts.json',
        'asset-quality.json', 'text-catalog.json', 'image-catalog.json', 'corpus-lock.json')]
    pins += [old.MATCH_MODEL/n for n in ('model.safetensors', 'config.json', 'tokenizer.json')]
    proto['input_hashes'] = {str(p): sha(p) for p in pins}
    write(OUT/'protocol.json', proto); status('prepared')
    print(json.dumps(dict(prepared=30, max_model_calls=90, training=False)), flush=True)


def invoke(job, data, files, prompt, protocol):
    """Archived immutable transport, configured serial spacing and hard caps."""
    folder = old.packet(job, data, files); call_dir = OUT/'calls'/job
    manifest = load(OUT/'input-locks'/f'{job}.json')
    def checked(receipt):
        assert {p.name: sha(p) for p in folder.iterdir()} == manifest
        assert load(call_dir/'request.json')['core_prompt'] == prompt
        return receipt
    if (call_dir/'validated.json').exists(): return checked(old.native.call(job, folder, prompt, False))
    while True:
        if not (call_dir/'started.json').exists():
            assert len(old.attempts()) < protocol['max_attempts']
            assert len(list((OUT/'calls').glob('*/started.json'))) < protocol['max_model_calls']
            while True:
                wait = max((load(p)['started_unix'] for p in old.attempts()), default=0) + protocol['request_start_spacing_seconds'] - time.time()
                if wait <= 0: break
                status('spacing_calls', active_job=job, wait_seconds=round(wait)); time.sleep(min(10, wait))
            status('model_running', active_job=job)
            try: return checked(old.native.call(job, folder, prompt, False))
            except Exception as exc: error = str(exc)
        else:
            try:
                receipt = old.native.validate_trace(call_dir/'stdout.jsonl', folder, False)
                receipt['wall_seconds'] = None; write(call_dir/'validated.json', receipt)
                return checked(receipt)
            except Exception as exc: error = str(exc)
        archives = list((OUT/'transport-failure-archive').glob('*/started.json'))
        if len(archives) < protocol['max_no_output_transport_retries'] and old.definitely_no_model_output(call_dir):
            target = OUT/'transport-failure-archive'/f'{job}-{len(archives)+1}'
            target.parent.mkdir(exist_ok=True); call_dir.rename(target)
            print(json.dumps(dict(job=job, verified_empty_retry=True)), flush=True); continue
        raise old.TransportBlocked(f'{job}: {error}; no silent replay or semantic retry')


def initial_failure(q, job, exc):
    failure = dict(stage='initial', job=job, error=repr(exc), fallback='shared unfiltered15+15', repaired=False)
    save(OUT/'failures'/f'{job}.json', failure)
    save(OUT/'initial-failures'/f"{q['qid']}.json", failure)
    return None


def run_question(q, protocol):
    target = OUT/'terminal'/f"{q['qid']}.json"
    if target.exists(): return load(target)
    failed = OUT/'initial-failures'/f"{q['qid']}.json"
    a = None if failed.exists() else old.initial(q, protocol)
    failure = None; response = None; no_feedback = None; cp = None
    if a is None:
        failure = load(failed); no_feedback = 'shared_initial_failure'
        raw = {s: [dict(r, action='read') for r in rows] for s, rows in old.record_lists(q).items()}
        baseline = pack(raw, {s: [r['id'] for r in rows[:15]] for s, rows in raw.items()})
        methods = {m: baseline for m in METHODS}
    else:
        timeline = old.timelines(q, a, protocol['config'])
        initial_plan = old.plan(a['state'], a['parameters'], timeline, protocol['config'], a['acquisition'], a['priorities'])
        save(OUT/'initial-plans'/f"{q['qid']}.json", initial_plan)
        baseline, cp = prepare_selection(timeline, initial_plan['paid_counts'], protocol['config'])
        save(OUT/'checkpoints'/f"{q['qid']}.json", dict(baseline=baseline, paid=cp))
        if sum(map(len, cp.values())) < 8:
            no_feedback = 'original_initial_plan_below_eight'
        else:
            data, files = old.evidence(q, cp)
            assert len(data['documents'])+len(data['images'])-1 == 8
            fields = ('id', 'title', 'rank', 'scope_match', 'question_match', 'cross_source_match')
            remaining = {s: [{k: r[k] for k in fields if k in r} for r in rows
                if r['action'] == 'read' and r['id'] not in cp[s]] for s, rows in timeline.items()}
            data.update(initial_requirements=a['state']['requirements'], remaining_metadata=remaining,
                total_paid_budget=30, already_paid_counts={s: len(cp[s]) for s in cp}, remaining_budget=22,
                metadata_horizon=36, common_table_is_fixed_background=True,
                original_total_quotas=baseline['paid_counts'],
                ledger='All supplied text/image candidates already charged once. Only unread titles/ranks are free metadata. No unseen bodies/pixels exposed.')
            job = f"A{q['index']:02d}F"
            receipt = invoke(job, data, files, protocol['aggregation_prompt'], protocol)
            try: response = validate(receipt['response'], data)
            except Exception as exc:
                failure = dict(stage='feedback_contract', job=job, error=repr(exc), fallback='shared static_jump', repaired=False)
                save(OUT/'failures'/f'{job}.json', failure)
        methods = compare(timeline, cp, baseline, response, protocol['config'])
    result = dict(**q, methods=methods, failure=failure, no_feedback_reason=no_feedback,
        feedback_calls=int(no_feedback is None), feedback_valid=response is not None,
        feedback_stop=response['stop'] if response else None, checkpoint_paid=cp)
    write(target, result)
    print(json.dumps(dict(index=q['index'], terminal=True, failure=failure, no_feedback=no_feedback,
        stop=result['feedback_stop'], paid={m: v['paid_counts'] for m, v in methods.items()})), flush=True)
    return result


def oracle(timeline, cp, gold, original_quotas):
    minimum = {}; obstacles = []
    for s, rows in timeline.items():
        docs = {r['doc_id']: r for r in rows}; required = set(cp[s]); blocked = False
        for did in gold[s]:
            r = docs.get(did)
            if r is None or r['action'] in ('near_discard', 'low_match_discard'):
                obstacles.append(dict(source=s, doc_id=did, reason='outside_horizon' if r is None else r['action']))
                blocked = True; continue
            required.add(r['representative'] if r['action'] == 'exact_alias' else r['id'])
        minimum[s] = None if blocked else len(required)
    reachable = all(v is not None for v in minimum.values())
    return dict(minimum_paid=minimum, obstacles=obstacles,
        dynamic_feasible=reachable and sum(minimum.values()) <= 30,
        fixed_quota_feasible=reachable and all(minimum[s] <= original_quotas[s] for s in minimum))


def evaluate(protocol):
    targets = [OUT/'terminal'/f"{q['qid']}.json" for q in protocol['questions']]
    assert all(p.exists() for p in targets); verify(protocol)
    save(OUT/'inference-lock.json', {str(p.relative_to(OUT)): sha(p) for p in targets})
    ids = {q['qid'] for q in protocol['questions']}
    with gzip.open(ROOT/'data/mmqa/MMQA_train.jsonl.gz', 'rt') as f:
        gold = {q['qid']: q['supporting_context'] for line in f if (q := json.loads(line))['qid'] in ids}
    rows = []; failures = []; usage = Counter(); initial_usage = Counter(); feedback_usage = Counter()
    for target in targets:
        t = load(target); support = {s: {r['doc_id'] for r in gold[t['qid']] if r['doc_part'] == s} for s in ('text', 'image')}
        outcomes = {m: dict(covered=all(want <= set(v['selected_doc_ids'][s]) for s, want in support.items()),
            paid_counts=v['paid_counts']) for m, v in t['methods'].items()}
        diagnostic = None
        if t['checkpoint_paid'] is not None:
            diagnostic = oracle(load(OUT/'timelines'/f"{t['qid']}.json"), t['checkpoint_paid'], support,
                t['methods']['static_jump']['paid_counts'])
            if outcomes['joint_dynamic']['covered']: assert diagnostic['dynamic_feasible']
        rows.append(dict(index=t['index'], qid=t['qid'], outcomes=outcomes, oracle=diagnostic,
            feedback_calls=t['feedback_calls'], feedback_valid=t['feedback_valid'], stop=t['feedback_stop'],
            no_feedback_reason=t['no_feedback_reason'], failure=t['failure']))
        if t['failure']: failures.append(dict(index=t['index'], **t['failure']))
    for p in (OUT/'calls').glob('*/validated.json'):
        v = load(p)['usage']; usage.update(v)
        (feedback_usage if p.parent.name.startswith('A') else initial_usage).update(v)
    def contrast(a, b, cohort):
        return dict(wins=[r['index'] for r in cohort if r['outcomes'][b]['covered'] and not r['outcomes'][a]['covered']],
                    losses=[r['index'] for r in cohort if not r['outcomes'][b]['covered'] and r['outcomes'][a]['covered']])
    full = [r for r in rows if sum(r['outcomes']['static_jump']['paid_counts'].values()) == 30]
    summary = dict(assigned=30, methods={m: dict(covered=sum(r['outcomes'][m]['covered'] for r in rows),
        paid=sum(sum(r['outcomes'][m]['paid_counts'].values()) for r in rows)) for m in METHODS},
        comparisons={'candidate_selection': contrast('static_jump','candidate_only',rows),
            'stopping': contrast('candidate_only','candidate_stop',rows),
            'source_quota': contrast('candidate_stop','joint_dynamic',rows),
            'total': contrast('static_jump','joint_dynamic',rows)},
        full_initial_budget_subset=dict(n=len(full), methods={m: sum(r['outcomes'][m]['covered'] for r in full) for m in METHODS},
            source_quota_contrast=contrast('candidate_stop','joint_dynamic',full)),
        feedback_calls=sum(r['feedback_calls'] for r in rows), feedback_valid=sum(r['feedback_valid'] for r in rows),
        feedback_stops=[r['index'] for r in rows if r['stop']],
        wrong_stops_by_annotation=[r['index'] for r in rows if r['stop'] and not r['outcomes']['candidate_stop']['covered']],
        omitted_feedback=dict(Counter(r['no_feedback_reason'] for r in rows if r['no_feedback_reason'])),
        failures=failures, valid_model_returns=len(list((OUT/'calls').glob('*/validated.json'))), attempts=len(old.attempts()),
        usage=dict(usage), initial_usage=dict(initial_usage), feedback_usage=dict(feedback_usage),
        allocation_opportunity_indices=[r['index'] for r in rows if r['oracle'] and r['oracle']['dynamic_feasible'] and not r['oracle']['fixed_quota_feasible']],
        dynamic_oracle_feasible=sum(bool(r['oracle'] and r['oracle']['dynamic_feasible']) for r in rows),
        fixed_quota_oracle_feasible=sum(bool(r['oracle'] and r['oracle']['fixed_quota_feasible']) for r in rows),
        answer_accuracy_measured=False, training=False, labels_loaded_after_terminal_seal=True)
    save(OUT/'results.json', rows); save(OUT/'summary.json', summary); status('complete', summary=summary)
    print(json.dumps(summary), flush=True)


def install():
    old.OUT = OUT; old.POOL = POOL; old.native.OUT = OUT; old.native.command = old.command
    old.status = status; old.invoke = invoke; old.initial_failure = initial_failure


def run():
    protocol = load(OUT/'protocol.json'); verify(protocol)
    with (OUT/'runner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (OUT/'summary.json').exists(): print('Already complete.'); return
        try:
            failures = 0
            for q in protocol['questions']:
                t = run_question(q, protocol)
                failures = failures+1 if t['failure'] and t['failure']['stage'] == 'initial' else 0
                status('question_complete', active_index=q['index'])
                if failures >= 3: raise RuntimeError('Three consecutive initial contract failures; audit required')
            evaluate(protocol)
        except BaseException as exc:
            status('blocked', error=repr(exc)); raise


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('action', choices=['prepare', 'run', 'evaluate']); args = p.parse_args()
    install()
    if args.action == 'prepare': prepare()
    elif args.action == 'run': run()
    else: evaluate(load(OUT/'protocol.json'))
