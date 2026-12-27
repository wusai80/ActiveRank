"""Final bounded on-policy dynamic attempt; fixed v4 scores, fresh feedback."""
import argparse
from copy import deepcopy
import gzip
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from activeprobe.need_conditioned_online import plan, entity_key
from activeprobe.online_evidence_feedback import commit, accept_feedback
from activeprobe.dependency_routing import restore_priorities
import mmqa_gpt_native_transport as native
from mmqa_conditional_acquisition_pilot import command

OUT = ROOT / 'outputs/mmqa-last-dynamic4-20261124'
BASE = ROOT / 'outputs/mmqa-exploration-v2-guarded-replay35-20261124'
SOURCE = ROOT / 'outputs/mmqa-gpt-b30-h36-screened26-20261123'
TRANSFER = ROOT / 'outputs/mmqa-locked-filter-transfer10-20261124'
POOL = ROOT / 'outputs/mmqa-scale36-pool-20261122'
PROMPT = ROOT / 'prompts/final-dynamic-v4.txt'
CASES = (14, 22, 20, 36)


def load(p): return json.loads(p.read_text())
def write(p, value): native.write(p, value)
def status(**value): (OUT / 'status.json').write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def prepare():
    OUT.mkdir(exist_ok=False)
    cfgfile = ROOT / 'configs/need-conditioned-dependencies-v4.json'
    cfg = load(cfgfile)
    allrows = {r['index']: r for r in load(BASE / 'timelines.json')}
    known = {r['index']: r for r in load(BASE / 'results.json') if r['method'] == 'exploration_v2_guarded'}
    cases = []
    pins = [Path(__file__), cfgfile, PROMPT, ROOT / 'activeprobe/need_conditioned_online.py',
            ROOT / 'activeprobe/online_evidence_feedback.py', ROOT / 'activeprobe/conditional_acquisition.py',
            ROOT / 'activeprobe/dependency_routing.py', BASE / 'timelines.json']
    for index in CASES:
        row = allrows[index]
        folder = SOURCE if index != 36 else TRANSFER
        initial = folder / ('initial' if index != 36 else 'valid-subset/allocations-b30') / (row['qid'] + '.json')
        a = load(initial)
        response_file = (ROOT / 'outputs/mmqa-single-gpt-scale36-20261123' if index != 36 else TRANSFER) / 'calls' / f'S{index:02d}P/validated.json'
        priorities = restore_priorities(a['state'], a['parameters'], load(response_file)['response'])
        table = load(folder / 'common-tables.json')[row['qid']]
        question = next(q['question'] for q in load(folder / 'protocol.json')['questions'] if q['qid'] == row['qid'])
        baseline = plan(a['state'], a['parameters'], row['sources'], cfg, hypothesis_priorities=priorities)
        assert baseline['paid_counts'] == known[index]['paid_counts']
        assert baseline['scan_depths'] == known[index]['scan_depths']
        item = dict(index=index, qid=row['qid'], question=question, table=table, timelines=row['sources'],
                    initial=a, initial_priorities=priorities, baseline=baseline)
        write(OUT / 'cases' / f'S{index:02d}.json', item)
        pins += [initial, response_file, folder / 'common-tables.json']
        cases.append(dict(index=index, qid=row['qid']))
    pins += list((OUT / 'cases').glob('*.json'))
    write(OUT / 'protocol.json', dict(cases=cases, config=cfg, model=native.MODEL, effort=native.EFFORT,
        feedback_paid_batches=[2, 6], max_valid_calls=8, max_attempts=9, no_output_transport_retries_total=1,
        request_start_spacing_seconds=90, budget=30, horizon=36, frozen_filter_policy=True,
        success_rule='At least one of14/22 gains full annotated coverage versus frozen initial allocation; both20/36 retain coverage; all four pipelines have valid semantic completion without fallback failures.',
        if_unsuccessful='Stop local tuning and proceed to a larger question-disjoint retrieval/headroom test.',
        fresh_feedback_only=True, initial_semantics_reused=True, full_reader_accuracy_measured=False,
        input_hashes={str(f): native.sha(f) for f in pins}, prompt_sha256=native.sha(PROMPT)))
    status(status='prepared', completed=0)
    print('Prepared4; at most8 effective calls; frozen success criterion.', flush=True)


def evidence(case, state, timelines, folder):
    cats = {s: {r['id']: r for r in load(POOL / (s + '-catalog.json'))} for s in ('text', 'image')}
    scan = state.get('observed_scan_depths', state['observed_prefix_depths'])
    paid = state.get('observed_paid_counts', state['observed_prefix_depths'])
    data = dict(question=case['question'], documents=[], images=[], exact_aliases=[],
        frozen_requirements=state['requirements'], current_hypotheses=state['hypotheses'],
        observed_paid_counts=paid, observed_scan_depths=scan, total_paid_budget=30)
    folder.mkdir(parents=True, exist_ok=False)
    for s in timelines:
        for r in timelines[s][:scan[s]]:
            if r['action'] == 'exact_alias':
                data['exact_aliases'].append(dict(id=r['id'], title=r['title'], source=s, representative=r['representative']))
            elif r['action'] == 'read':
                base = dict(id=r['id'], library=s, title=r['title'], rank=r['rank'])
                if s == 'text':
                    data['documents'].append(dict(base, content=cats[s][r['doc_id']]['text']))
                else:
                    filename = r['id'] + '.png'
                    paths = [SOURCE / 'canonical-images' / (r['doc_id'] + '.png'), TRANSFER / 'canonical-images' / (r['doc_id'] + '.png')]
                    src = next(p for p in paths if p.exists())
                    shutil.copyfile(src, folder / filename)
                    data['images'].append(dict(base, file=filename))
    table = case['table']
    content = '\n'.join([table['title'], table['table_name'], ' | '.join(table['header'])] + [' | '.join(r) for r in table['rows']])
    data['documents'].append(dict(id='C01', library='table', title=table['title'], content=content))
    assert len(data['images']) == paid['image']
    assert len([r for r in data['documents'] if r['library'] == 'text']) == paid['text']
    data['routing_preview'] = {s: [{k: r[k] for k in ('rank', 'title', 'scope_match', 'question_match', 'cross_source_match', 'action')}
        for r in rows[scan[s]:]] for s, rows in timelines.items()}
    return data


def attempts():
    return list((OUT / 'calls').glob('*/started.json')) + list((OUT / 'transport-failure-archive').glob('*/started.json'))


def invoke(job, folder, protocol):
    def cooldown():
        existing = attempts()
        if existing:
            wait = max(load(p)['started_unix'] for p in existing) + 90 - time.time()
            while wait > 0:
                status(status='spacing_calls', job=job, wait_seconds=round(wait))
                time.sleep(min(25, wait)); wait = max(load(p)['started_unix'] for p in attempts()) + 90 - time.time()
    cooldown()
    assert len(attempts()) < protocol['max_attempts']
    native.OUT = OUT; native.command = command
    try:
        return native.call(job, folder, PROMPT.read_text(), False)
    except Exception:
        failed = OUT / 'calls' / job
        if (OUT / 'one-transport-retry.json').exists(): raise
        events = [json.loads(line) for line in (failed / 'stdout.jsonl').read_text().splitlines() if line.strip()]
        for e in events:
            if e.get('type', '').startswith('item.'):
                assert e['item']['type'] == 'error' and e['item']['message'] in native.STARTUP_WARNINGS
            elif e.get('type') in ('error', 'turn.failed'):
                message = e.get('message') or e['error']['message']
                assert message.startswith(('Connection failed:', 'stream disconnected before completion:'))
            else:
                assert e.get('type') in ('thread.started', 'turn.started')
        request_hash = native.sha(failed / 'request.json')
        write(OUT / 'one-transport-retry.json', dict(job=job, no_model_content=True, request_sha256=request_hash,
              archive_hashes={p.name: native.sha(p) for p in failed.iterdir()}))
        archive = OUT / 'transport-failure-archive' / job
        archive.parent.mkdir(exist_ok=True); failed.rename(archive)
        print(json.dumps(dict(job=job, no_output_transport_retry=True)), flush=True)
        cooldown()
        assert len(attempts()) < protocol['max_attempts']
        result = native.call(job, folder, PROMPT.read_text(), False)
        assert native.sha(failed / 'request.json') == request_hash
        return result


def run():
    p = load(OUT / 'protocol.json')
    for name, digest in p['input_hashes'].items(): assert native.sha(Path(name)) == digest
    for q in p['cases']:
        terminal = OUT / 'terminal' / f"S{q['index']:02d}.json"
        if terminal.exists(): continue
        case = load(OUT / 'cases' / f"S{q['index']:02d}.json")
        a = deepcopy(case['initial']); a.update(acquisition=None, priorities=case['initial_priorities'])
        timelines = deepcopy(case['timelines'])
        final = case['baseline']; failure = None; feedback = 0
        for turn, batch in enumerate(p['feedback_paid_batches'], 1):
            job = f"S{q['index']:02d}F{turn}"
            checkpoint = OUT / 'checkpoints' / (job + '.json')
            if checkpoint.exists():
                saved = load(checkpoint); a = saved['allocation']; timelines = saved['timelines']; final = saved['plan']; feedback += 1
                continue
            committed = commit(a['state'], final, timelines, batch)
            if not committed['new_paid'] or sum(committed['state']['observed_paid_counts'].values()) >= 30:
                break
            folder = OUT / 'inputs' / job
            data = evidence(case, committed['state'], timelines, folder)
            data.update(current_parameters=a['parameters'], new_evidence_ids=committed['new_evidence_ids'])
            write(folder / 'input.json', data)
            write(OUT / 'pending' / (job + '.json'), dict(observed_state=committed['state'], new_ids=committed['new_evidence_ids'],
                previous_plan=final, input_hashes={f.name: native.sha(f) for f in folder.iterdir()}))
            status(status='model_running', job=job, paid=committed['state']['observed_paid_counts'])
            try:
                receipt = invoke(job, folder, p)
                observed = accept_feedback(committed['state'], data, receipt['response'])
                # Only actually observed titles can create cross-source links.
                for s, rows in timelines.items():
                    other_titles = {entity_key(r['title']) for r in observed['state']['records'] if r['source'] not in (s, None)}
                    for r in rows:
                        r['cross_source_match'] = entity_key(r['title']) in other_titles
                a = observed
                final = plan(a['state'], a['parameters'], timelines, p['config'], a['acquisition'], a['priorities'])
                write(checkpoint, dict(allocation=a, timelines=timelines, plan=final, trace_sha256=receipt['trace_sha256']))
                feedback += 1
                print(json.dumps(dict(index=q['index'], feedback=feedback, observed=committed['state']['observed_paid_counts'], planned=final['paid_counts'])), flush=True)
            except Exception as exc:
                failure = dict(job=job, error=str(exc), fallback='Execute unchanged pre-update plan; no semantic repair or retry')
                write(OUT / 'failures' / (job + '.json'), failure)
                break
        # Final allocation includes every committed read, even if an update failed.
        selected = {s: [r['doc_id'] for r in timelines[s] if r['id'] in final['selected_evidence_ids'][s]] for s in timelines}
        write(terminal, dict(**q, feedback_calls=feedback, failure=failure, final=final, selected_doc_ids=selected))
        print(json.dumps(dict(index=q['index'], terminal=True, failure=failure, paid=final['paid_counts'])), flush=True)
    evaluate()


def evaluate():
    p = load(OUT / 'protocol.json')
    assert len(list((OUT / 'terminal').glob('*.json'))) == 4
    lock = {str(f.relative_to(OUT)): native.sha(f) for folder in ('terminal', 'checkpoints') for f in (OUT / folder).glob('*.json')}
    write(OUT / 'inference-lock.json', lock)
    ids = {q['qid'] for q in p['cases']}
    with gzip.open(ROOT / 'data/mmqa/MMQA_train.jsonl.gz', 'rt') as stream:
        labels = {q['qid']: q for line in stream if (q := json.loads(line))['qid'] in ids}
    results = []
    for q in p['cases']:
        case = load(OUT / 'cases' / f"S{q['index']:02d}.json")
        terminal = load(OUT / 'terminal' / f"S{q['index']:02d}.json")
        for method, planned in [('static', case['baseline']), ('dynamic', terminal['final'])]:
            sources = {}
            for s, rows in case['timelines'].items():
                picked = {r['doc_id'] for r in rows if r['id'] in planned['selected_evidence_ids'][s]}
                gold = {e['doc_id'] for e in labels[q['qid']]['supporting_context'] if e['doc_part'] == s}
                sources[s] = dict(hits=len(gold & picked), total=len(gold), covered=gold <= picked)
            results.append(dict(**q, method=method, covered=all(x['covered'] for x in sources.values()), sources=sources,
                paid_counts=planned['paid_counts'], scan_depths=planned['scan_depths'], pipeline_failure=terminal['failure'] if method == 'dynamic' else None))
    by = {(r['index'], r['method']): r for r in results}
    wins = [i for i in CASES if by[i, 'dynamic']['covered'] and not by[i, 'static']['covered']]
    losses = [i for i in CASES if not by[i, 'dynamic']['covered'] and by[i, 'static']['covered']]
    failures = [r['index'] for r in results if r['pipeline_failure']]
    success = bool(set(wins) & {14, 22}) and not losses and not failures
    summary = dict(static_covered=sum(by[i, 'static']['covered'] for i in CASES),
        dynamic_covered=sum(by[i, 'dynamic']['covered'] for i in CASES), n=4, wins=wins, losses=losses,
        pipeline_failures=failures, prespecified_success=success,
        next_action='continue_frozen_method_validation' if success else 'stop_local_tuning_expand_questions',
        valid_model_returns=len(list((OUT / 'calls').glob('*/validated.json'))), attempts=len(attempts()))
    write(OUT / 'results.json', results); write(OUT / 'summary.json', summary)
    for name, digest in lock.items(): assert native.sha(OUT / name) == digest
    for name, digest in p['input_hashes'].items(): assert native.sha(Path(name)) == digest
    status(status='complete', summary=summary)
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('action', choices=['prepare', 'run'])
    prepare() if parser.parse_args().action == 'prepare' else run()
