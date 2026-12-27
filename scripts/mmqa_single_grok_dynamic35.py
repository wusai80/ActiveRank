"""Same-Grok static versus observed-evidence feedback, fixed35/B12/queues.

No ranking, scoring or schema repair. All labels are opened only by evaluate.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from functools import cache
import json
from pathlib import Path
import shutil
import sys
import threading
import time
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import mmqa_grok_paired35_b12 as previous
from activeprobe.observed_budget_loop import commit_batch, validate_observation_update

SOURCE = previous.OUT
POOL = previous.POOL
OUT = ROOT / 'outputs/mmqa-single-grok-dynamic35-20261122'
WORK = Path('/private/tmp/activerank-single-grok-dynamic35-20261122')
load, write, sha, tree = previous.load, previous.write, previous.sha, previous.tree
app = previous.app
planner = previous.prior.reuse.bound_plan
transport = previous.transport
STOP = threading.Event()
IMAGE_LOCK = threading.Lock()
UPDATE = '''
OBSERVED-EVIDENCE UPDATE: You are the SAME model updating a previous allocation
after an actual execution batch. All current raw records are in this packet;
read every text and visually open EVERY supplied PNG, including the old ones.
new_observation_ids identifies newly committed records. previous_observed_state
and previous_proposed_quotas are revisable model judgments, never evidence.
Update conditions, hypotheses, native-title bindings and ordinal suitability
using actual supplied records. A predicted gain is NOT a resolved condition.
An irrelevant new result alone does not prove the unseen tail has no value.
The program has already paid for all observed_prefix_depths; none can be
refunded. Do not change frozen_requirements, ranks, or question. No numerical
utility estimates, quota choices, extra fields, answers or external knowledge.
Use exactly the parameter-response schema above. In condition notes identify
what new evidence changed, or why a need remains open; cite visible IDs.
No skill, memory, other task, shell, search, OCR, network, delegation or writes.
Only input.json and its supplied PNG files may be read. Return final JSON.
'''


@cache
def resources():
    return (load(OUT / 'rankings.json'),
            {s: {r['id']: r for r in load(POOL / (s + '-catalog.json'))}
             for s in ('text', 'image')},
            load(POOL / 'image-receipts.json')['files'], load(OUT / 'common-tables.json'))


@cache
def canonical_image(did, original_path, original_sha256):
    """Byte-identical historical EXIF/white-background/RGB PNG transport."""
    assert sha(original_path) == original_sha256
    target = OUT / 'canonical-images' / (did + '.png')
    with IMAGE_LOCK:
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(original_path) as im:
                rgba = ImageOps.exif_transpose(im).convert('RGBA')
                Image.alpha_composite(Image.new('RGBA', rgba.size, 'white'), rgba).convert('RGB').save(target)
    return target


def evidence(q, depths):
    ranks, catalogs, receipts, tables = resources()
    data = {'documents': [], 'images': [], 'question': q['question']}
    files, selected = {}, {}
    for source in ('text', 'image'):
        selected[source] = ranks[q['qid']]['image_clip' if source == 'image' else source][:depths[source]]
        for rank, did in enumerate(selected[source], 1):
            key = ('T' if source == 'text' else 'I') + f'{rank:02d}'
            row = {'id': key, 'library': source, 'title': catalogs[source][did]['title'], 'rank': rank}
            if source == 'text':
                row['content'] = catalogs[source][did]['text']; data['documents'].append(row)
            else:
                receipt = receipts[did]
                row['file'] = key + '.png'
                files[row['file']] = canonical_image(did, receipt['path'], receipt['sha256'])
                data['images'].append(row)
    data['documents'].append(previous.prior.base.table_record(tables[q['qid']]))
    return data, files, selected


def payload(q, allocation, commit):
    ranks, catalogs, _, tables = resources()
    depths = commit['after']; state = allocation['state']; qid = q['qid']
    data, files, ids = evidence(q, depths)
    order = {'text': ranks[qid]['text'], 'image': ranks[qid]['image_clip']}
    preview = app.make_preview(order, catalogs, depths, 12, q['question'], tables[qid], horizon=12)
    data.update(frozen_requirements=deepcopy(state['requirements']),
        observed_prefix_depths=dict(depths), total_candidate_budget=12,
        queue_lengths={s: len(v) for s, v in order.items()}, cheap_metadata_preview=preview,
        previous_observed_state=deepcopy(state), previous_proposed_quotas=allocation['plan']['quotas'],
        new_observation_ids=[('T' if r['source'] == 'text' else 'I') + f"{r['rank']:02d}" for r in commit['records']],
        budget_ledgers={'raw_evidence': {'limit': 12, 'consumed': sum(depths.values()), 'remaining': 12-sum(depths.values())},
                       'routing_metadata': app.metadata_ledger(preview)})
    data['native_title_catalog'] = app.binding_catalog(data)
    return data, files, ids


def initial(q):
    p = SOURCE / 'allocations/GG' / (q['qid'] + '.json')
    if not p.exists(): return None
    a = load(p); head = a['plans']['bound']
    return {'state': a['state'], 'preview': a['preview'], 'parameters': head['parameters'], 'plan': head['plan']}


def packet(q, turn, allocation, commit):
    key = f"D{q['index']:02d}R{turn}"
    data, files, ids = payload(q, allocation, commit)
    folder = WORK / key
    index = OUT / 'job-index' / (key + '.json')
    if index.exists():
        j = load(index)
        assert load(folder / 'input.json') == data and tree(folder) == j['input_hashes']
        return j
    folder.mkdir(parents=True, exist_ok=False)
    write(folder / 'input.json', data)
    for name, path in files.items(): shutil.copyfile(path, folder / name)
    write(OUT / 'inputs' / (key + '.json'), data)
    j = {'job': key, 'qid': q['qid'], 'index': q['index'], 'turn': turn, 'workspace': str(folder),
         'input_hashes': tree(folder), 'commit': commit, 'selected_ids': ids}
    write(index, j)
    return j


def full_read_audit(j):
    lines = set(); total = None
    for line in (OUT / 'calls' / j['job'] / 'stdout.jsonl').read_text().splitlines():
        ev = json.loads(line)
        if ev.get('type') != 'tool_call' or ev.get('subtype') != 'completed': continue
        read = ev['tool_call'].get('readToolCall', {})
        if read.get('args', {}).get('path', '').endswith('input.json'):
            ok = read['result']['success']; total = ok['totalLines']; span = ok['readRange']
            lines.update(range(span['startLine'], span['endLine'] + 1))
    assert total and set(range(1, total + 1)) <= lines, 'Input not fully consumed'
    assert tree(Path(j['workspace'])) == j['input_hashes']


def finish(q, status, depths, turns, reason):
    data, files, selected = evidence(q, depths)
    # Final contexts are selected/materialized evidence, not an unmade reader call.
    folder = OUT / 'final-contexts' / q['qid']; folder.mkdir(parents=True, exist_ok=False)
    write(folder / 'input.json', data)
    for name, path in files.items(): shutil.copyfile(path, folder / name)
    result = {'qid': q['qid'], 'index': q['index'], 'status': status,
              'quotas': depths if status == 'complete' else None, 'committed_depths': depths,
              'selected_ids': selected, 'updates': turns, 'reason': reason,
              'final_context_sha256': tree(folder), 'final_reader_called': False}
    write(OUT / 'terminal' / (q['qid'] + '.json'), result)
    print(json.dumps({'index': q['index'], 'status': status, 'updates': turns, 'reason': reason}), flush=True)


def run_question(q, protocol):
    terminal = OUT / 'terminal' / (q['qid'] + '.json')
    if terminal.exists() or STOP.is_set(): return
    allocation = initial(q)
    if allocation is None:
        write(terminal, {'qid': q['qid'], 'index': q['index'], 'status': 'shared_initial_failure',
                         'quotas': None, 'updates': 0, 'committed_depths': {'text': 2, 'image': 2}})
        return
    for turn in range(1, 5):
        commit = commit_batch(allocation['state'], allocation['plan'], 2)
        if commit['action'] != 'commit':
            finish(q, 'complete' if commit['action'] == 'stop' else 'review', commit['after'], turn-1, commit['reason']); return
        if not commit['requires_model_update']:
            write(OUT / 'final-commits' / (q['qid'] + '.json'), commit)
            finish(q, 'complete', commit['after'], turn-1, 'budget_exhausted_selected_final_batch'); return
        if STOP.is_set(): return
        assert turn <= 3
        j = packet(q, turn, allocation, commit); key = j['job']
        done = OUT / 'updates' / (key + '.json')
        if done.exists():
            allocation = load(done)['allocation']; continue
        try:
            result = transport.call(key, Path(j['workspace']), protocol['update_prompt'], True)
            full_read_audit(j)
        except Exception as exc:
            STOP.set()
            write(OUT / 'transport-blocks' / (key + '.json'), {'job': key, 'error': str(exc), 'committed_depths': commit['after']})
            print(json.dumps({'job': key, 'transport_block': str(exc)}), flush=True); return
        try:
            data = load(Path(j['workspace']) / 'input.json')
            preview = previous.prior.reuse.features(data, data['frozen_requirements'])
            state, parameters = app.parse_parameters_v2(data, result['response'], preview, load(OUT / 'allocator-config.json'))
            transition = validate_observation_update(allocation['state'], state, commit)
            assert set(transition['new_evidence_ids']) == set(data['new_observation_ids'])
            plan = planner(state, parameters, preview, load(OUT / 'allocator-config.json'))
            allocation = {'state': state, 'parameters': parameters, 'preview': preview, 'plan': plan}
            write(done, {'job': key, 'qid': q['qid'], 'turn': turn, 'commit': commit,
                         'transition': transition, 'allocation': allocation, 'session_id': result['session_id']})
            print(json.dumps({'job': key, 'status': 'valid_update'}), flush=True)
        except Exception as exc:
            write(OUT / 'failures' / (key + '.json'), {'job': key, 'qid': q['qid'], 'error': str(exc)})
            finish(q, 'contract_failure', commit['after'], turn, str(exc)); return
    raise AssertionError('Loop exceeded cap without termination')


def verify():
    p = load(OUT / 'protocol.json')
    for section in ('code', 'inputs'):
        for name, digest in p[section].items(): assert sha(name) == digest, name
    for name, digest in load(OUT / 'prepared-manifest.json').items(): assert sha(OUT / name) == digest, name
    return p


def prepare():
    assert not OUT.exists() and not WORK.exists()
    for name, digest in load(SOURCE / 'delivery-manifest.json').items(): assert sha(SOURCE / name) == digest
    old = load(SOURCE / 'protocol.json')
    for name in ('rankings.json', 'allocator-config.json', 'common-tables.json', 'ordinary-baselines.json'):
        write(OUT / name, load(SOURCE / name))
    # All potentially reachable image assets are frozen before inference; only
    # committed prefixes are copied into each model's isolated workspace.
    ranks, _, receipts, _ = resources()
    for q in old['questions']:
        for did in ranks[q['qid']]['image_clip'][:10]:
            receipt = receipts[did]
            canonical_image(did, receipt['path'], receipt['sha256'])
    ongoing = []; replays = 0
    for q in old['questions']:
        a = initial(q)
        if a is None: continue
        assert planner(a['state'], a['parameters'], a['preview'], load(OUT / 'allocator-config.json')) == a['plan']
        data, files, _ = evidence(q, {'text': 2, 'image': 2})
        old_input = load(SOURCE / 'inputs' / f"G{q['index']:02d}GG.json")
        assert all(data[k] == old_input[k] for k in ('documents', 'images', 'question'))
        for name, path in files.items():
            old_job = load(SOURCE / 'job-index' / f"G{q['index']:02d}GG.json")
            assert sha(path) == old_job['input_hashes'][name]
        replays += 1
        commit = commit_batch(a['state'], a['plan'])
        if commit['action'] == 'commit':
            ongoing.append(q['index']); packet(q, 1, a, commit)
    code = [Path(__file__), Path(transport.__file__), Path(previous.__file__)]
    code += list((ROOT / 'activeprobe').glob('*.py'))
    code += [ROOT / 'scripts/mmqa_bound_transfer4.py', ROOT / 'scripts/mmqa_kimi_new6_v2.py', ROOT / 'scripts/m3doc_grok_comparison.py']
    inputs = [SOURCE / 'delivery-manifest.json', POOL / 'delivery-manifest.json',
              POOL / 'text-catalog.json', POOL / 'image-catalog.json', POOL / 'image-receipts.json',
              ROOT / 'configs/mmqa-single-llm-dynamic-validation-v1.json']
    write(OUT / 'protocol.json', {
        'questions': old['questions'], 'model': old['model'], 'single_model_only': True,
        'budget': 12, 'initial_prefixes': {'text': 2, 'image': 2}, 'batch_size': 2,
        'execution_order': 'Flatten existing planned prefix actions, execute the first2 records in exact order, possibly crossing sources. No quota enumeration. Final cap batch selected without an extra model call.',
        'max_new_calls': 3 * len(ongoing), 'max_attempts': 3 * len(ongoing), 'concurrency': 4,
        'gate_indices': ongoing[:2], 'continuing_indices': ongoing,
        'update_prompt': old['parameter_prompt'] + UPDATE,
        'shared_initial': 'Reuse exact pure-Grok needs, state, parameters and bound plan from prior run; no KG or Kimi inference/outputs in either arm.',
        'static_arm': 'Archived GG_bound final prefixes, same initial decision as dynamic.',
        'dynamic_arm': 'Actual prefix observations -> same Grok state/ordinal-parameter update -> unchanged bound planner. Forecasts reset from actual evidence each round.',
        'metadata': 'Recompute same native-title cues through fixed horizon12 from actually observed titles; no unseen pixels, bodies, captions or gold.',
        'failure': 'No retries, repairs, replacement, automatic model changes. Contract failure ends that trajectory; all35 denominator. Provider/transport block stops new submissions globally; unfinished cases pending, never scored as model failures.',
        'gate': 'First2 continuing cases in original index order, full trajectories. Gate checks only input/image access, state transition and ledger, never coverage. Shared initial failures/stops retained.',
        'evaluation': 'All35 terminal and inference locked before labels; primary support coverage and paired wins/losses. Common successful subset secondary. Selected raw records, inference exposures and tokens separately. No final QA reader.',
        'scope': 'Exposed35 diagnostic at previously selected B12; no fresh holdout or pure new-information causality claim without same-old-evidence reconsideration control.',
        'code': {str(f): sha(f) for f in code}, 'inputs': {str(f): sha(f) for f in inputs}})
    write(OUT / 'preflight-audit.json', {'initial_plans_replayed': replays, 'initial_evidence_exact': True,
                                       'initial_image_bytes_exact': True, 'update_trajectories': len(ongoing), 'gate_indices': ongoing[:2]})
    write(OUT / 'prepared-manifest.json', tree(OUT))
    print(json.dumps({'replayed': replays, 'max_new_calls': 3*len(ongoing), 'gate_indices': ongoing[:2]}))


def execute(gate=False):
    p = verify(); assert not list((OUT / 'transport-blocks').glob('*.json'))
    transport.OUT = OUT
    if not gate:
        assert (OUT / 'gate-audit.json').exists(), 'Run and validate gate before expansion'
    selected = [q for q in p['questions'] if not gate or q['index'] in p['gate_indices']]
    width = 2 if gate else 4
    with ThreadPoolExecutor(max_workers=width) as pool:
        for start in range(0, len(selected), width):
            if STOP.is_set(): break
            for f in as_completed([pool.submit(run_question, q, p) for q in selected[start:start+width]]): f.result()
    if gate and not STOP.is_set():
        results = [load(OUT / 'terminal' / (q['qid'] + '.json')) for q in selected]
        assert all(r['status'] == 'complete' for r in results), 'Gate did not complete structurally'
        write(OUT / 'gate-audit.json', {'indices': p['gate_indices'], 'terminal_statuses': [r['status'] for r in results],
                                       'updates': sum(r['updates'] for r in results), 'coverage_not_inspected': True})
    print(json.dumps({'terminal': len(list((OUT / 'terminal').glob('*.json'))),
                      'updates': len(list((OUT / 'updates').glob('*.json'))),
                      'failures': len(list((OUT / 'failures').glob('*.json'))),
                      'transport_blocks': len(list((OUT / 'transport-blocks').glob('*.json')))}), flush=True)


def evaluate():
    p = verify(); assert not list((OUT / 'transport-blocks').glob('*.json'))
    terms = {q['qid']: load(OUT / 'terminal' / (q['qid'] + '.json')) for q in p['questions']}
    for t in terms.values():
        if 'final_context_sha256' in t: assert tree(OUT / 'final-contexts' / t['qid']) == t['final_context_sha256']
    write(OUT / 'inference-lock.json', tree(OUT))
    sessions = set(); usage = {}; exposures = 0; replayed = 0
    for f in sorted((OUT / 'job-index').glob('*.json')):
        j = load(f); receipt_path = OUT / 'calls' / j['job'] / 'validated.json'
        if not receipt_path.exists(): continue
        receipt = load(receipt_path)
        fresh = transport.validate_trace(OUT / 'calls' / j['job'] / 'stdout.jsonl', Path(j['workspace']), True)
        assert fresh['response'] == receipt['response'] and fresh['trace_sha256'] == receipt['trace_sha256']
        full_read_audit(j); assert receipt['session_id'] not in sessions; sessions.add(receipt['session_id'])
        for k, v in (receipt.get('usage') or {}).items(): usage[k] = usage.get(k, 0) + v
        exposures += sum(j['commit']['after'].values())
    for q in p['questions']:
        a = initial(q)
        if a is None: continue
        for turn in range(1, 4):
            f = OUT / 'updates' / f"D{q['index']:02d}R{turn}.json"
            if not f.exists(): break
            u = load(f)
            assert commit_batch(a['state'], a['plan']) == u['commit']
            validate_observation_update(a['state'], u['allocation']['state'], u['commit'])
            a = u['allocation']
            assert planner(a['state'], a['parameters'], a['preview'], load(OUT / 'allocator-config.json')) == a['plan']
            replayed += 1
        t = terms[q['qid']]
        if t['status'] == 'complete':
            commit = commit_batch(a['state'], a['plan'])
            assert commit['after'] == t['quotas']
            assert commit['action'] == 'stop' or not commit['requires_model_update']
    labels = {q['qid']: q for q in previous.prior.parent.records(ROOT / 'data/mmqa/MMQA_train.jsonl.gz') if q['qid'] in terms}
    ranks = load(OUT / 'rankings.json'); rows = []
    for q in p['questions']:
        a = initial(q); t = terms[q['qid']]
        arms = {'uniform': {'text': 6, 'image': 6}, 'preset_4_8': {'text': 4, 'image': 8},
                'single_llm_static': a['plan']['quotas'] if a and a['plan']['action'] != 'review' else None,
                'single_llm_dynamic': t['quotas']}
        for arm, quotas in arms.items():
            score = previous.prior.parent.coverage(labels[q['qid']], ranks[q['qid']], quotas, 12)
            if quotas is not None:
                wanted = {s: {x['doc_id'] for x in labels[q['qid']]['supporting_context'] if x['doc_part'] == s} for s in ('text', 'image')}
                selected = {s: set(ranks[q['qid']]['image_clip' if s == 'image' else s][:quotas[s]]) for s in ('text', 'image')}
                assert score['covered'] == all(wanted[s] <= selected[s] for s in wanted)
            rows.append({'qid': q['qid'], 'index': q['index'], 'arm': arm, 'quotas': quotas, **score})
    summary = {arm: dict(previous.prior.parent.summarize([r for r in rows if r['arm'] == arm]),
                        selected_raw_records=sum(sum(r['quotas'].values()) for r in rows if r['arm'] == arm and r['quotas'] is not None)) for arm in arms}
    by = {(r['qid'], r['arm']): r for r in rows}; paired = {}
    for scope in ('all_assigned', 'common_completed'):
        ids = [q for q in terms if scope == 'all_assigned' or all(by[q, a]['quotas'] is not None for a in ('single_llm_static', 'single_llm_dynamic'))]
        wins = [q for q in ids if by[q, 'single_llm_dynamic']['covered'] is True and by[q, 'single_llm_static']['covered'] is not True]
        losses = [q for q in ids if by[q, 'single_llm_static']['covered'] is True and by[q, 'single_llm_dynamic']['covered'] is not True]
        paired[scope] = {'n': len(ids), 'wins': wins, 'losses': losses, 'net': len(wins)-len(losses)}
    write(OUT / 'evaluation/results.json', rows); write(OUT / 'evaluation/summary.json', summary)
    write(OUT / 'paired-comparisons.json', paired)
    write(OUT / 'execution-audit.json', {'new_calls': len(sessions), 'valid_updates_replayed': replayed,
          'coverage_rows_independently_checked': len(rows), 'usage_fields_not_additive': usage,
          'raw_record_exposures_in_update_calls': exposures, 'contract_failures': len(list((OUT / 'failures').glob('*.json'))),
          'no_retries': True, 'all_image_and_full_input_reads_verified': True,
          'final_cap_batch_materialized_not_model_read': True})
    print(json.dumps({'summary': summary, 'paired': paired, 'updates': replayed}, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('command', choices=['prepare', 'verify', 'gate', 'run', 'evaluate'])
    args = parser.parse_args()
    if args.command == 'gate': execute(True)
    elif args.command == 'run': execute(False)
    else: globals()[args.command]()
