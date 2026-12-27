"""Frozen v4, shared fresh initial judgments, prospective same-model dynamic64.

No label loading until all64 terminals exist. Model calls are ephemeral, serial,
restartable without repeating completed requests, and bounded by protocol.
"""
import argparse
from collections import Counter
from copy import deepcopy
from functools import cache
import fcntl
import gzip
import json
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# Load installed encoder dependencies before legacy imports; no network needed.
from activeprobe.local_need_match import LocalNeedMatcher, MODEL as MATCH_MODEL
import numpy as np
from PIL import Image, ImageOps
from activeprobe.cheap_queue_metadata import make_preview, metadata_ledger, title_key
from activeprobe.conditional_evidence import validate_conditional_response
from activeprobe.mmqa_parameter_contract_v2 import binding_catalog, parse_parameters_v2
from activeprobe.need_conditioned_online import plan, entity_key, table_keys
from activeprobe.online_evidence_feedback import commit, accept_feedback
from activeprobe.dependency_routing import restore_priorities
from activeprobe.image_redundancy import ImageRedundancy
from activeprobe.text_read_filter import TextScreen
import mmqa_gpt_native_transport as native
from mmqa_conditional_acquisition_pilot import command

OUT = ROOT / 'outputs/mmqa-wide64-dynamic-20261124'
POOL = ROOT / 'outputs/mmqa-wide64-pool-20261124'
SOURCE = ROOT / 'outputs/mmqa-single-gpt-scale36-20261123'
CFG = ROOT / 'configs/need-conditioned-dependencies-v4.json'
PROMPT = ROOT / 'prompts/final-dynamic-v4.txt'
INITIAL = dict(text=2, image=2)
load = lambda p: json.loads(Path(p).read_text())
sha, write = native.sha, native.write


class TransportBlocked(RuntimeError): pass


def save(p, obj):
    if p.exists(): assert load(p) == obj, str(p)
    else: write(p, obj)


def attempts():
    return list((OUT / 'calls').glob('*/started.json')) + list((OUT / 'transport-failure-archive').glob('*/started.json'))


def status(stage, **extra):
    obj = dict(status=stage, updated_unix=time.time(), completed=len(list((OUT / 'terminal').glob('*.json'))),
        questions=64, valid_model_returns=len(list((OUT / 'calls').glob('*/validated.json'))),
        attempts=len(attempts()), **extra)
    temp = OUT / 'status.next.json'; temp.write_text(json.dumps(obj, indent=2) + '\n')
    temp.replace(OUT / 'status.json')


def features(payload, requirements):
    return {s: [dict(rank=r['rank'], title=r['title'], table_match_count=r['table_match_count'],
        title_mentioned_in_question=r['title_mentioned_in_question'], same_title_as_observed=r['same_title_as_observed'],
        need_affinities={n['id']: 61/(60+r['rank']) if r['rank'] <= 30 else 0.0
                        for n in requirements if s in n['sources']}) for r in rows]
        for s, rows in payload['cheap_metadata_preview']['sources'].items()}


def prepare():
    assert not OUT.exists()
    ranking_lock = load(POOL / 'rankings-lock.json')
    assert sha(POOL / 'rankings.json') == ranking_lock['rankings_sha256']
    for name, digest in load(POOL / 'corpus-lock.json')['hashes'].items(): assert sha(POOL / name) == digest
    sample = load(POOL / 'questions.json')
    # Strict allowlist: native metadata contains intermediate answers. Never
    # copy that metadata, pseudo-queries, answer entities or labels to inference.
    qs = [{k: q[k] for k in ('index', 'qid', 'question')} for q in sample]
    assert len(qs) == 64 and [q['qid'] for q in qs] == load(POOL / 'sample-lock.json')['qids']
    tables = {}
    for t in load(POOL / 'common-tables.json'):
        tables[t['id']] = dict(title=t['title'], table_name=t['table']['table_name'],
            header=[c['column_name'] for c in t['table']['header']],
            rows=[[c['text'] for c in row] for row in t['table']['table_rows']])
    OUT.mkdir()
    write(OUT / 'common-tables.json', {q['qid']: tables[q['metadata']['table_id']] for q in sample})
    old = load(SOURCE / 'protocol.json')
    write(OUT / 'legacy-initial-config.json', load(SOURCE / 'allocator-config.json'))
    pins = [Path(__file__), CFG, PROMPT, Path(native.__file__),
        ROOT / 'scripts/mmqa_conditional_acquisition_pilot.py', SOURCE / 'protocol.json',
        OUT / 'common-tables.json', OUT / 'legacy-initial-config.json']
    pins += list((ROOT / 'activeprobe').glob('*.py'))
    pins += [POOL / n for n in ('questions.json', 'sample-lock.json', 'corpus-lock.json', 'rankings.json',
        'rankings-lock.json', 'image-embeddings.json', 'image-receipts.json', 'asset-quality.json',
        'text-catalog.json', 'image-catalog.json')]
    pins += [MATCH_MODEL / n for n in ('model.safetensors', 'config.json', 'tokenizer.json')]
    write(OUT / 'protocol.json', dict(questions=qs, model=native.MODEL, effort=native.EFFORT,
        config=load(CFG), total_paid_budget=30, metadata_horizon=36, initial_depths=INITIAL,
        feedback_paid_batches=[2, 6], max_model_calls=256, max_attempts=260,
        max_no_output_transport_retries=4, request_start_spacing_seconds=90, concurrency=1,
        needs_prompt=old['needs_prompt'], parameter_prompt=old['parameter_prompt'], dynamic_prompt=PROMPT.read_text(),
        initial_process='Preserve the development procedure exactly: two fresh same-model calls on2+2; legacy B8 needs quota discarded, B12/H12 ordinal semantic state then deterministic B30/H36 rebase. Both compared arms share this identical fresh initial state. No historical model judgments reused.',
        comparison='Primary: initial-only v4 frozen plan versus at most2 fresh v4 updates after2 and6 additional paid records. Same frozen initial need-based filters. Supplemental equal15+15 with same filters.',
        scoring='Complete annotated support coverage; no final answer calls. Previously inspected records always charged, deterministic unread skips free. Original C01 common background outside candidate budget.',
        failures='Initial semantic failure: both primary arms use identical unfiltered15+15 fallback, report separately and retain in assigned64 denominator. Dynamic semantic failure: retain last valid plan, report fallback. No semantic repair or resampling. Transport failure pauses dispatch; at most4 total verified no-output retries. Three consecutive initial contract failures pause for implementation audit.',
        selection='All64 frozen fixed-hash question-disjoint train cases; no result-based subsetting/replacement.44 share historical metadata resources. Raw-prefix headroom already inspected; no retuning thereafter.',
        label_isolation='Inference question allowlist only index/qid/question. Never send native QA metadata, intermediate answers, pseudo-language queries, labels, gold ranks or evaluator output. Model tools/memory/network disabled; source evidence treated as data.',
        input_hashes={str(p): sha(p) for p in pins}, answer_accuracy_measured=False))
    status('prepared')
    print(json.dumps(dict(prepared=64, max_model_calls=256, budget=30)), flush=True)


@cache
def resources():
    ranks = load(POOL / 'rankings.json')
    cats = {s: {r['id']: r for r in load(POOL / (s + '-catalog.json'))} for s in INITIAL}
    receipts = load(POOL / 'image-receipts.json')['files']
    raw = load(POOL / 'image-embeddings.json')
    matrix = np.asarray(raw['image_embeddings'], dtype=np.float64)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    return ranks, cats, receipts, load(OUT / 'common-tables.json'), dict(zip(raw['image_ids'], matrix))


@cache
def canonical(did):
    receipt = resources()[2][did]
    assert sha(receipt['path']) == receipt['sha256']
    target = OUT / 'canonical-images' / (did + '.png')
    if not target.exists():
        target.parent.mkdir(exist_ok=True)
        with Image.open(receipt['path']) as im:
            rgba = ImageOps.exif_transpose(im).convert('RGBA')
            rgb = Image.alpha_composite(Image.new('RGBA', rgba.size, 'white'), rgba).convert('RGB')
            tmp = target.with_suffix('.tmp'); rgb.save(tmp, format='PNG'); tmp.replace(target)
    return target


def record_lists(q):
    ranks, cats, _, _, _ = resources(); ranked = ranks[q['qid']]
    return {s: [dict(id=('T' if s == 'text' else 'I') + f'{i:02d}', rank=i, doc_id=did,
        title=cats[s][did]['title'], **({'content': cats[s][did]['text']} if s == 'text' else {}))
        for i, did in enumerate(ranked['image_clip' if s == 'image' else 'text'][:36], 1)] for s in INITIAL}


def evidence(q, selected, aliases=None):
    data = dict(question=q['question'], documents=[], images=[]); files = {}
    for s, rows in record_lists(q).items():
        for r in rows:
            if r['id'] not in selected[s]: continue
            base = dict(id=r['id'], library=s, title=r['title'], rank=r['rank'])
            if s == 'text': data['documents'].append(dict(base, content=r['content']))
            else:
                filename = r['id'] + '.png'; files[filename] = canonical(r['doc_id'])
                data['images'].append(dict(base, file=filename))
    t = resources()[3][q['qid']]
    content = '\n'.join([t['title'], t['table_name'], ' | '.join(t['header'])] + [' | '.join(r) for r in t['rows']])
    data['documents'].append(dict(id='C01', library='table', title=t['title'], content=content))
    if aliases is not None: data['exact_aliases'] = aliases
    return data, files


def packet(job, data, files):
    folder = OUT / 'inputs' / job; folder.mkdir(parents=True, exist_ok=True)
    save(folder / 'input.json', data)
    for name, source in files.items():
        target = folder / name
        if target.exists(): assert sha(target) == sha(source)
        else: shutil.copyfile(source, target)
    manifest = {p.name: sha(p) for p in folder.iterdir()}
    save(OUT / 'input-locks' / (job + '.json'), manifest)
    return folder


def definitely_no_model_output(folder):
    path = folder / 'stdout.jsonl'
    if not path.exists(): return False
    try: events = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    except ValueError: return False
    failure = False
    for e in events:
        if e.get('type', '').startswith('item.'):
            if e['item'].get('type') != 'error' or e['item'].get('message') not in native.STARTUP_WARNINGS: return False
        elif e.get('type') in ('error', 'turn.failed'):
            message = e.get('message') or e.get('error', {}).get('message', '')
            if not message.startswith(('Connection failed:', 'stream disconnected before completion:')): return False
            failure = True
        elif e.get('type') not in ('thread.started', 'turn.started'): return False
    return failure


def invoke(job, data, files, prompt, protocol):
    folder = packet(job, data, files); call_dir = OUT / 'calls' / job
    manifest = load(OUT / 'input-locks' / (job + '.json'))
    def checked(result):
        assert {p.name: sha(p) for p in folder.iterdir()} == manifest
        assert load(call_dir / 'request.json')['core_prompt'] == prompt
        return result
    if (call_dir / 'validated.json').exists(): return checked(native.call(job, folder, prompt, False))
    while True:
        if not (call_dir / 'started.json').exists():
            assert len(attempts()) < protocol['max_attempts']
            while True:
                wait = max((load(p)['started_unix'] for p in attempts()), default=0) + 90 - time.time()
                if wait <= 0: break
                status('spacing_calls', active_job=job, wait_seconds=round(wait)); time.sleep(min(25, wait))
            status('model_running', active_job=job)
            try: return checked(native.call(job, folder, prompt, False))
            except Exception as exc: error = str(exc)
        else:
            # Crash recovery can validate a fully completed trace offline, never
            # submit a second inference merely because the receipt is missing.
            try:
                receipt = native.validate_trace(call_dir / 'stdout.jsonl', folder, False)
                receipt['wall_seconds'] = None
                write(call_dir / 'validated.json', receipt)
                return checked(receipt)
            except Exception as exc: error = str(exc)
        archives = list((OUT / 'transport-failure-archive').glob('*/started.json'))
        if len(archives) < protocol['max_no_output_transport_retries'] and definitely_no_model_output(call_dir):
            target = OUT / 'transport-failure-archive' / (job + '-' + str(len(archives)+1))
            target.parent.mkdir(exist_ok=True); call_dir.rename(target)
            print(json.dumps(dict(job=job, verified_empty_transport_retry=True)), flush=True)
            continue
        raise TransportBlocked(f'{job}: {error}; no semantic repair or silent replay')


def initial(q, protocol):
    target = OUT / 'initial' / (q['qid'] + '.json')
    if target.exists(): return load(target)
    selected = dict(text=['T01', 'T02'], image=['I01', 'I02'])
    data, files = evidence(q, selected)
    data.update(reader_candidate_budget=8, common_table_is_fixed_background=True,
        observed_candidate_depths=INITIAL, statistical_reference=dict(available=False, reason='No prior supplied to LLM.'))
    job = f"W{q['index']:02d}N"
    receipt = invoke(job, data, files, protocol['needs_prompt'], protocol)
    try:
        validation = validate_conditional_response(receipt['response'], data)
        save(OUT / 'needs' / (q['qid'] + '.json'), dict(response=receipt['response'], validation=validation))
    except Exception as exc: return initial_failure(q, job, exc)
    needs = receipt['response']['requirements']
    ranks, cats, _, tables, _ = resources()
    order = dict(text=ranks[q['qid']]['text'], image=ranks[q['qid']]['image_clip'])
    data, files = evidence(q, selected)
    preview = make_preview(order, cats, INITIAL, 12, q['question'], tables[q['qid']], horizon=12)
    data.update(frozen_requirements=needs, observed_prefix_depths=INITIAL, total_candidate_budget=12,
        queue_lengths={s: len(v) for s, v in order.items()}, cheap_metadata_preview=preview,
        budget_ledgers=dict(raw_evidence=dict(limit=12, consumed=4, remaining=8), routing_metadata=metadata_ledger(preview)))
    data['native_title_catalog'] = binding_catalog(data)
    job = f"W{q['index']:02d}P"
    receipt = invoke(job, data, files, protocol['parameter_prompt'], protocol)
    try:
        state, params = parse_parameters_v2(data, receipt['response'], features(data, needs), load(OUT / 'legacy-initial-config.json'))
        state['total_candidate_budget'] = 30
        priorities = restore_priorities(state, params, receipt['response'])
        wide = make_preview(order, cats, INITIAL, 30, q['question'], tables[q['qid']], horizon=36)
        result = dict(state=state, parameters=params, priorities=priorities, acquisition=None,
            preview=features(dict(cheap_metadata_preview=wide), needs))
        write(target, result)
        return result
    except Exception as exc: return initial_failure(q, job, exc)


def initial_failure(q, job, exc):
    failure = dict(stage='initial', job=job, error=repr(exc), fallback='both primary arms unfiltered15+15', repaired=False)
    save(OUT / 'failures' / (job + '.json'), failure)
    ranks = resources()[0][q['qid']]
    selection = dict(paid_counts=dict(text=15, image=15), scan_depths=dict(text=15, image=15),
        selected_doc_ids=dict(text=ranks['text'][:15], image=ranks['image_clip'][:15]))
    save(OUT / 'terminal' / (q['qid'] + '.json'), dict(**q, failure=failure, feedback_calls=0,
        methods={name: selection for name in ('static', 'dynamic', 'uniform')}))
    print(json.dumps(dict(index=q['index'], initial_contract_failure=repr(exc))), flush=True)
    return None


@cache
def matcher(): return LocalNeedMatcher()


def timelines(q, a, cfg):
    target = OUT / 'timelines' / (q['qid'] + '.json')
    if target.exists(): return load(target)
    records = record_lists(q); vectors = resources()[4]
    notes = [dict(id='original_question', text=q['question'])] + [dict(id=r['id'], text=r['question_span'] + ' ' + r['relation'])
        for r in a['state']['requirements'] if r['kind'] != 'computation' and 'text' in r['sources']]
    bound = {title_key(t) for h in a['parameters']['hypotheses'].values() for p in h.values() for t in p['entity_titles']}
    protected_ranks = {r['rank'] for r in a['preview']['text'] if r['table_match_count'] or r['title_mentioned_in_question']
                       or r['same_title_as_observed'] or title_key(r['title']) in bound}
    protected = {r['id'] for r in records['text'] if r['rank'] in protected_ranks}
    detail = [dict(id=r['id'], rank=r['rank'], per_need=matcher().score(r['content'], notes), protected=r['id'] in protected)
              for r in records['text']]
    scores = {r['id']: max(r['per_need'].values()) for r in detail}
    save(OUT / 'profiles' / (q['qid'] + '.json'), dict(notes=notes, scores=detail))
    scope = table_keys(resources()[3][q['qid']]); result = {}
    for s, rows in records.items():
        first = [r['id'] for r in rows[:2]]
        if s == 'text': screen = TextScreen(rows, first, scores, protected, near=cfg['text_near'], low=cfg['text_low'])
        else: screen = ImageRedundancy({r['id']: sha(canonical(r['doc_id'])) for r in rows},
            {r['id']: vectors[r['doc_id']] for r in rows}, first, threshold=cfg['image_similarity'])
        preview = {r['rank']: r for r in a['preview'][s]}; output = []
        for r in rows:
            if r['rank'] <= 2: d = dict(action='read')
            else:
                d = screen.decide(r['id']) if s == 'text' else screen.classify(r['id'])
                if d['action'] == 'read':
                    if s == 'text': screen.paid.append(r['id'])
                    else: screen.add(r['id'])
            v = preview.get(r['rank'], {})
            output.append(dict(**{k: r[k] for k in ('id', 'rank', 'doc_id', 'title')}, **d,
                scope_match=v.get('table_match_count', 0) > 0 or entity_key(r['title']) in scope,
                question_match=v.get('title_mentioned_in_question', False),
                cross_source_match=any(ref['source'] != s for ref in v.get('same_title_as_observed', []))))
        result[s] = output
    write(target, result)
    return result


def selection(planned, timeline):
    return dict(paid_counts=planned['paid_counts'], scan_depths=planned['scan_depths'],
        selected_doc_ids={s: [r['doc_id'] for r in rows if r['id'] in planned['selected_evidence_ids'][s]] for s, rows in timeline.items()})


def uniform_selection(timeline):
    picked, paid, scans = {}, {}, {}
    for s, rows in timeline.items():
        picked[s] = []; paid[s] = 0; scans[s] = 0
        for r in rows:
            if paid[s] >= 15: break
            scans[s] = r['rank']
            if r['action'] in ('read', 'exact_alias'): picked[s].append(r['doc_id'])
            paid[s] += r['action'] == 'read'
    return dict(paid_counts=paid, scan_depths=scans, selected_doc_ids=picked)


def feedback_payload(q, committed, timeline, a):
    state = committed['state']; scan = state['observed_scan_depths']; paid = state['observed_paid_counts']
    selected = {s: [r['id'] for r in rows[:scan[s]] if r['action'] == 'read'] for s, rows in timeline.items()}
    aliases = [dict(id=r['id'], source=s, title=r['title'], representative=r['representative'])
               for s, rows in timeline.items() for r in rows[:scan[s]] if r['action'] == 'exact_alias']
    data, files = evidence(q, selected, aliases)
    assert len(data['images']) == paid['image'] and len(data['documents'])-1 == paid['text']
    data.update(frozen_requirements=state['requirements'], current_hypotheses=state['hypotheses'],
        current_parameters=a['parameters'], observed_paid_counts=paid, observed_scan_depths=scan,
        total_paid_budget=30, new_evidence_ids=committed['new_evidence_ids'],
        routing_preview={s: [{k: r[k] for k in ('rank', 'title', 'scope_match', 'question_match', 'cross_source_match', 'action')}
            for r in rows[scan[s]:]] for s, rows in timeline.items()})
    return data, files


def run_question(q, protocol):
    target = OUT / 'terminal' / (q['qid'] + '.json')
    if target.exists(): return load(target)
    a = initial(q, protocol)
    if a is None: return load(target)
    status('local_filtering', active_index=q['index'])
    timeline = timelines(q, a, protocol['config'])
    initial_plan = plan(a['state'], a['parameters'], timeline, protocol['config'], hypothesis_priorities=a['priorities'])
    save(OUT / 'static-plans' / (q['qid'] + '.json'), initial_plan)
    baseline = selection(initial_plan, timeline); uniform = uniform_selection(timeline)
    current = initial_plan; failure = None; feedback = 0
    for turn, batch in enumerate(protocol['feedback_paid_batches'], 1):
        job = f"W{q['index']:02d}F{turn}"; checkpoint = OUT / 'checkpoints' / (job + '.json')
        if checkpoint.exists():
            saved = load(checkpoint); a = saved['allocation']; timeline = saved['timeline']; current = saved['plan']; feedback += 1
            continue
        committed = commit(a['state'], current, timeline, batch)
        if not committed['new_paid'] or sum(committed['state']['observed_paid_counts'].values()) >= 30: break
        data, files = feedback_payload(q, committed, timeline, a)
        receipt = invoke(job, data, files, protocol['dynamic_prompt'], protocol)
        try:
            updated = accept_feedback(committed['state'], data, receipt['response'])
            new_timeline = deepcopy(timeline)
            for s, rows in new_timeline.items():
                other_titles = {entity_key(r['title']) for r in updated['state']['records'] if r['source'] not in (s, None)}
                for r in rows: r['cross_source_match'] = entity_key(r['title']) in other_titles
            new_plan = plan(updated['state'], updated['parameters'], new_timeline, protocol['config'], updated['acquisition'], updated['priorities'])
            # All prior paid records and aliases stay in the final selection.
            assert all(new_plan['paid_counts'][s] >= committed['state']['observed_paid_counts'][s] for s in INITIAL)
            save(checkpoint, dict(allocation=updated, timeline=new_timeline, plan=new_plan))
            a, timeline, current = updated, new_timeline, new_plan; feedback += 1
            print(json.dumps(dict(index=q['index'], feedback=feedback, planned=current['paid_counts'])), flush=True)
        except Exception as exc:
            failure = dict(stage='feedback', job=job, error=repr(exc), repaired=False, fallback='last valid plan')
            save(OUT / 'failures' / (job + '.json'), failure)
            break
    result = dict(**q, failure=failure, feedback_calls=feedback,
        methods=dict(static=baseline, dynamic=selection(current, timeline), uniform=uniform))
    assert all(sum(v['paid_counts'].values()) <= 30 for v in result['methods'].values())
    write(target, result)
    print(json.dumps(dict(index=q['index'], terminal=True, feedback=feedback, failure=failure)), flush=True)
    return result


def evaluate(protocol):
    targets = [OUT / 'terminal' / (q['qid'] + '.json') for q in protocol['questions']]
    assert all(p.exists() for p in targets)
    save(OUT / 'inference-lock.json', {str(p.relative_to(OUT)): sha(p) for p in targets})
    ids = {q['qid'] for q in protocol['questions']}
    with gzip.open(ROOT / 'data/mmqa/MMQA_train.jsonl.gz', 'rt') as f:
        labels = {q['qid']: q for line in f if (q := json.loads(line))['qid'] in ids}
    rows = []
    for target in targets:
        r = load(target)
        for method, selected in r['methods'].items():
            sources = {}
            for s in INITIAL:
                gold = {e['doc_id'] for e in labels[r['qid']]['supporting_context'] if e['doc_part'] == s}
                picked = set(selected['selected_doc_ids'][s])
                sources[s] = dict(hits=len(gold & picked), total=len(gold), covered=gold <= picked)
            rows.append(dict(index=r['index'], qid=r['qid'], method=method, covered=all(v['covered'] for v in sources.values()),
                sources=sources, paid_counts=selected['paid_counts'], failure=r['failure'], feedback_calls=r['feedback_calls']))
    by = {(r['qid'], r['method']): r for r in rows}; usage = Counter()
    for file in (OUT / 'calls').glob('*/validated.json'): usage.update(load(file)['usage'])
    summary = dict(assigned=64, methods={m: dict(covered=sum(r['covered'] for r in rows if r['method'] == m),
        paid=sum(sum(r['paid_counts'].values()) for r in rows if r['method'] == m)) for m in ('static', 'dynamic', 'uniform')},
        dynamic_wins=[q['index'] for q in protocol['questions'] if by[q['qid'], 'dynamic']['covered'] and not by[q['qid'], 'static']['covered']],
        dynamic_losses=[q['index'] for q in protocol['questions'] if by[q['qid'], 'static']['covered'] and not by[q['qid'], 'dynamic']['covered']],
        failures=[dict(index=r['index'], **r['failure']) for r in rows if r['method'] == 'dynamic' and r['failure']],
        valid_model_returns=len(list((OUT / 'calls').glob('*/validated.json'))), attempts=len(attempts()), usage=dict(usage),
        answer_accuracy_measured=False, selected_by_outcome=False)
    for name, digest in protocol['input_hashes'].items(): assert sha(name) == digest
    save(OUT / 'results.json', rows); save(OUT / 'summary.json', summary)
    status('complete', summary=summary); print(json.dumps(summary), flush=True)


def run():
    native.OUT = OUT; native.command = command
    protocol = load(OUT / 'protocol.json')
    for name, digest in protocol['input_hashes'].items(): assert sha(name) == digest, name
    # OS lock released automatically on exit, including crashes.
    with (OUT / 'runner.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (OUT / 'summary.json').exists(): print('Already complete.'); return
        try:
            consecutive_failures = 0
            for q in protocol['questions']:
                result = run_question(q, protocol)
                consecutive_failures = consecutive_failures+1 if result['failure'] and result['failure']['stage'] == 'initial' else 0
                status('question_complete', active_index=q['index'])
                if consecutive_failures >= 3: raise RuntimeError('Three consecutive initial contract failures; pause for implementation audit')
            evaluate(protocol)
        except BaseException as exc:
            status('blocked', error=repr(exc)); print(json.dumps(dict(blocked=repr(exc))), flush=True)
            raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('action', choices=['prepare', 'run'])
    globals()[parser.parse_args().action]()
