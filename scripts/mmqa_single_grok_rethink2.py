"""Two post-selected mechanism cases; same Grok, three old-evidence rethinks.

All evidence/metadata stays at the initial2+2. Only this control's own previous
judgment is carried forward. No new dynamic-stage observations or judgments.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
import shutil
import threading
import mmqa_single_grok_dynamic35 as dynamic

ROOT = dynamic.ROOT
INITIAL = dynamic.SOURCE
SOURCE = dynamic.OUT
OUT = ROOT / 'outputs/mmqa-single-grok-rethink2-20261122'
WORK = Path('/private/tmp/activerank-single-grok-rethink2-20261122')
load, write, sha, tree = dynamic.load, dynamic.write, dynamic.sha, dynamic.tree
STOP = threading.Event()
RETHINK = '''
OLD-EVIDENCE RECONSIDERATION: Reconsider the previous allocation using ONLY the
same original raw evidence, common table and native-title preview in this packet.
There are NO newly observed records. Read all input.json and visually open BOTH
I01.png and I02.png again. No other files or image pixels are available.
previous_observed_state and previous_proposed_quotas are revisable judgments
from this same old-evidence branch, never evidence. Reassess conditions,
hypotheses, native-title bindings and ordinal suitability from the supplied
records. Preserve frozen_requirements. Do not manufacture new observations,
relationships, resolved needs or reasons to change just to show adaptation.
Unread titles do not establish facts. No outside knowledge may fill a gap.
Use exactly the parameter-response schema above, no extra fields or answers.
No skill, memory, other task, shell, search, OCR, network, delegation or writes.
Only input.json and the two supplied PNGs may be read. Return final JSON.
'''


def reconsideration_payload(base, allocation):
    data = deepcopy(base)
    data.update(previous_observed_state=deepcopy(allocation['state']),
                previous_proposed_quotas=deepcopy(allocation['plan']['quotas']),
                new_observation_ids=[])
    validate_payload(data, base, allocation)
    return data


def validate_payload(data, base, allocation):
    extra = {'previous_observed_state', 'previous_proposed_quotas', 'new_observation_ids'}
    assert set(data) == set(base) | extra
    assert all(data[k] == v for k, v in base.items()), 'Frozen old evidence or metadata changed'
    assert data['new_observation_ids'] == []
    assert data['observed_prefix_depths'] == {'text': 2, 'image': 2}
    assert allocation['state']['observed_prefix_depths'] == data['observed_prefix_depths']
    assert data['previous_observed_state'] == allocation['state']
    assert data['previous_proposed_quotas'] == allocation['plan']['quotas']
    assert allocation['state']['requirements'] == data['frozen_requirements']
    expected = [{'id': x['id'], 'source': x['library'] if x['library'] in ('text', 'image') else None,
                 'rank': x.get('rank'), 'title': x.get('title', '')} for x in data['documents'] + data['images']]
    assert allocation['state']['records'] == expected, 'Unseen evidence leaked through prior state'


def packet(q, turn, allocation):
    key = f"O{q['index']:02d}R{turn}"; base = load(OUT / 'base-inputs' / (q['qid'] + '.json'))
    data = reconsideration_payload(base, allocation); folder = WORK / key
    index = OUT / 'job-index' / (key + '.json')
    if index.exists():
        j = load(index)
        assert load(folder / 'input.json') == data and tree(folder) == j['input_hashes']
        return j
    folder.mkdir(parents=True, exist_ok=False); write(folder / 'input.json', data)
    for name in ('I01.png', 'I02.png'): shutil.copyfile(OUT / 'base-images' / str(q['index']) / name, folder / name)
    write(OUT / 'inputs' / (key + '.json'), data)
    j = {'job': key, 'qid': q['qid'], 'index': q['index'], 'turn': turn,
         'workspace': str(folder), 'input_hashes': tree(folder)}
    write(index, j); return j


def audit_full_input(j):
    total = None; lines = set()
    for line in (OUT / 'calls' / j['job'] / 'stdout.jsonl').read_text().splitlines():
        ev = json.loads(line)
        if ev.get('type') != 'tool_call' or ev.get('subtype') != 'completed': continue
        call = ev['tool_call'].get('readToolCall', {})
        if call.get('args', {}).get('path', '').endswith('input.json'):
            ok = call['result']['success']; total = ok['totalLines']; span = ok['readRange']
            lines.update(range(span['startLine'], span['endLine'] + 1))
    assert total and set(range(1, total + 1)) <= lines
    assert tree(Path(j['workspace'])) == j['input_hashes']


def prepare():
    assert not OUT.exists() and not WORK.exists()
    for source in (INITIAL, SOURCE):
        for name, digest in load(source / 'delivery-manifest.json').items(): assert sha(source / name) == digest
    old = load(INITIAL / 'protocol.json')
    questions = [q for q in old['questions'] if q['index'] in (17, 19)]
    for name in ('rankings.json', 'allocator-config.json'): write(OUT / name, load(INITIAL / name))
    for q in questions:
        key = f"G{q['index']:02d}GG"; j = load(INITIAL / 'job-index' / (key + '.json'))
        base = load(INITIAL / 'inputs' / (key + '.json')); a = dynamic.initial(q)
        write(OUT / 'base-inputs' / (q['qid'] + '.json'), base)
        write(OUT / 'initial' / (q['qid'] + '.json'), a)
        folder = OUT / 'base-images' / str(q['index']); folder.mkdir(parents=True)
        for name in ('I01.png', 'I02.png'):
            source = Path(j['workspace']) / name; assert sha(source) == j['input_hashes'][name]
            shutil.copyfile(source, folder / name)
        packet(q, 1, a)
    files = [Path(__file__), Path(dynamic.__file__), Path(dynamic.transport.__file__),
             ROOT / 'scripts/mmqa_grok_paired35_b12.py', ROOT / 'scripts/mmqa_bound_transfer4.py']
    files += list((ROOT / 'activeprobe').glob('*.py'))
    write(OUT / 'protocol.json', {
        'questions': questions, 'model': old['model'], 'single_model_only': True,
        'rounds': 3, 'max_new_calls': 6, 'concurrency': 2, 'budget_cap': 12,
        'prompt': old['parameter_prompt'] + RETHINK,
        'selection': 'Post-selected cases17 (dynamic coverage gain) and19 (new early stop), not a representative or held-out effectiveness sample.',
        'arms': ['archived_static', 'archived_dynamic', 'old_evidence_rethink_final_round'],
        'evidence': 'Same initial2 text+2 image, common table, full original title-only preview and original native-title catalog each round; exact image bytes. No dynamic-stage state, notes, new evidence or label enters packets.',
        'history': 'Round1 exact archived pure-Grok initial state/proposal; later rounds only this rethink branch previous state/proposal.',
        'round_rule': 'Exactly3 valid reconsiderations per case, even if an intermediate proposal stops/reviews. Final round only is the primary control output; all intermediate outputs retained, never best-of-three.',
        'failure': 'No repairs/retries/replacements. Contract failure ends case. Transport failure stops all new dispatch. Pending jobs not model failures.',
        'budget': 'No new raw records observed between calls, so no invented debit/refund; depth stays2+2. Only final proposed prefixes selected. This leaves control more allocation flexibility than irrevocable dynamic reads.',
        'confounds': 'Call-count matched, not token/context-size or committed-path matched. Different host task wording needed to state no new observations. One stochastic run, outcome-selected cases. Not a pure randomized estimate of new-evidence causal effect.',
        'evaluation': 'Freeze all outputs before labels. Compare final quotas, annotated-support coverage, and cited evidence for newly resolved needs. No reader calls, answer accuracy, or total token-saving claim.',
        'code': {str(f): sha(f) for f in files},
        'inputs': {str(source / 'delivery-manifest.json'): sha(source / 'delivery-manifest.json') for source in (INITIAL, SOURCE)}})
    write(OUT / 'prepared-manifest.json', tree(OUT))
    print(json.dumps({'indices': [q['index'] for q in questions], 'max_calls': 6}))


def verify():
    p = load(OUT / 'protocol.json')
    for section in ('code', 'inputs'):
        for name, digest in p[section].items(): assert sha(name) == digest, name
    for name, digest in load(OUT / 'prepared-manifest.json').items(): assert sha(OUT / name) == digest, name
    return p


def run_question(q, p):
    terminal = OUT / 'terminal' / (q['qid'] + '.json')
    if terminal.exists(): return
    a = load(OUT / 'initial' / (q['qid'] + '.json')); cfg = load(OUT / 'allocator-config.json')
    for turn in range(1, 4):
        if STOP.is_set(): return
        j = packet(q, turn, a); key = j['job']; done = OUT / 'updates' / (key + '.json')
        if done.exists(): a = load(done)['allocation']; continue
        try:
            result = dynamic.transport.call(key, Path(j['workspace']), p['prompt'], True)
            audit_full_input(j)
        except Exception as exc:
            STOP.set(); write(OUT / 'transport-blocks' / (key + '.json'), {'job': key, 'error': str(exc)})
            print(json.dumps({'job': key, 'transport_block': str(exc)}), flush=True); return
        try:
            data = load(Path(j['workspace']) / 'input.json')
            preview = dynamic.previous.prior.reuse.features(data, data['frozen_requirements'])
            state, parameters = dynamic.app.parse_parameters_v2(data, result['response'], preview, cfg)
            assert state['records'] == a['state']['records'] and state['observed_prefix_depths'] == {'text': 2, 'image': 2}
            plan = dynamic.planner(state, parameters, preview, cfg)
            a = {'state': state, 'parameters': parameters, 'preview': preview, 'plan': plan}
            write(done, {'job': key, 'qid': q['qid'], 'turn': turn, 'allocation': a, 'session_id': result['session_id']})
            print(json.dumps({'job': key, 'status': 'valid_reconsideration'}), flush=True)
        except Exception as exc:
            write(OUT / 'failures' / (key + '.json'), {'job': key, 'error': str(exc)})
            write(terminal, {'qid': q['qid'], 'index': q['index'], 'status': 'contract_failure', 'quotas': None})
            print(json.dumps({'job': key, 'contract_failure': str(exc)}), flush=True); return
    write(terminal, {'qid': q['qid'], 'index': q['index'], 'status': 'complete', 'rounds': 3,
                     'quotas': a['plan']['quotas'] if a['plan']['action'] != 'review' else None,
                     'action': a['plan']['action'], 'reason': a['plan']['reason']})


def run():
    p = verify(); assert not list((OUT / 'transport-blocks').glob('*.json'))
    dynamic.transport.OUT = OUT
    with ThreadPoolExecutor(max_workers=2) as pool:
        for f in [pool.submit(run_question, q, p) for q in p['questions']]: f.result()
    print(json.dumps({'terminal': len(list((OUT / 'terminal').glob('*.json'))),
                      'valid_updates': len(list((OUT / 'updates').glob('*.json'))),
                      'transport_blocks': len(list((OUT / 'transport-blocks').glob('*.json')))}))


def evaluate():
    p = verify(); assert not list((OUT / 'transport-blocks').glob('*.json'))
    terms = {q['qid']: load(OUT / 'terminal' / (q['qid'] + '.json')) for q in p['questions']}
    write(OUT / 'inference-lock.json', tree(OUT)); sessions = set(); replayed = 0; usage = {}
    for q in p['questions']:
        a = load(OUT / 'initial' / (q['qid'] + '.json')); base = load(OUT / 'base-inputs' / (q['qid'] + '.json'))
        for turn in range(1, 4):
            key = f"O{q['index']:02d}R{turn}"; index = OUT / 'job-index' / (key + '.json')
            if not index.exists(): break
            j = load(index); validate_payload(load(Path(j['workspace']) / 'input.json'), base, a)
            audit_full_input(j)
            receipt = load(OUT / 'calls' / key / 'validated.json')
            fresh = dynamic.transport.validate_trace(OUT / 'calls' / key / 'stdout.jsonl', Path(j['workspace']), True)
            assert receipt['response'] == fresh['response'] and receipt['trace_sha256'] == fresh['trace_sha256']
            assert fresh['session_id'] not in sessions; sessions.add(fresh['session_id'])
            for k, v in (receipt.get('usage') or {}).items(): usage[k] = usage.get(k, 0) + v
            done = OUT / 'updates' / (key + '.json')
            if not done.exists(): break
            a = load(done)['allocation']
            assert dynamic.planner(a['state'], a['parameters'], a['preview'], load(OUT / 'allocator-config.json')) == a['plan']
            replayed += 1
        if terms[q['qid']]['status'] == 'complete':
            assert terms[q['qid']]['quotas'] == (a['plan']['quotas'] if a['plan']['action'] != 'review' else None)
    labels = {q['qid']: q for q in dynamic.previous.prior.parent.records(ROOT / 'data/mmqa/MMQA_train.jsonl.gz') if q['qid'] in terms}
    ranks = load(OUT / 'rankings.json'); rows = []; trajectories = []
    for q in p['questions']:
        qid = q['qid']; quotas = {'archived_static': load(OUT / 'initial' / (qid + '.json'))['plan']['quotas'],
            'archived_dynamic': load(SOURCE / 'terminal' / (qid + '.json'))['quotas'],
            'old_evidence_rethink_final_round': terms[qid]['quotas']}
        for arm, k in quotas.items():
            score = dynamic.previous.prior.parent.coverage(labels[qid], ranks[qid], k, 12)
            if k:
                assert sum(k.values()) <= 12 and min(k.values()) >= 2
                assert score['covered'] == all({x['doc_id'] for x in labels[qid]['supporting_context'] if x['doc_part'] == s} <= set(ranks[qid]['image_clip' if s == 'image' else s][:k[s]]) for s in ('text', 'image'))
            rows.append({'index': q['index'], 'qid': qid, 'arm': arm, 'quotas': k, **score})
        for turn in range(1, 4):
            f = OUT / 'updates' / f"O{q['index']:02d}R{turn}.json"
            if f.exists():
                a = load(f)['allocation']
                trajectories.append({'index': q['index'], 'turn': turn, 'quotas': a['plan']['quotas'],
                                     'action': a['plan']['action'], 'conditions': a['state']['hypotheses']})
    write(OUT / 'evaluation/results.json', rows); write(OUT / 'trajectory-audit.json', trajectories)
    write(OUT / 'execution-audit.json', {'calls': len(sessions), 'plans_replayed': replayed,
          'coverage_rows_independently_checked': len(rows), 'old_evidence_and_metadata_unchanged': True,
          'no_dynamic_state_or_evidence_leakage': True, 'all_input_lines_and_two_images_read': True,
          'usage_fields_not_additive': usage, 'new_unique_raw_observations': 0, 'no_retries': True})
    print(json.dumps({'results': rows, 'calls': len(sessions)}, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('command', choices=['prepare', 'verify', 'run', 'evaluate'])
    globals()[parser.parse_args().command]()
