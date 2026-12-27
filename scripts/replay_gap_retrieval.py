#!/usr/bin/env python3
"""Post-hoc development experiment: gaps drive retrieval, without another planner call.

Reuses successful immutable prefix/assessment outputs from a completed experiment.
Only the new second-batch reader and answer requests incur fresh API charges.
"""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from activeprobe.backend import APIBackend, ModelError
from activeprobe.budget import BudgetExceeded, Ledger
from activeprobe.config import load_credentials
from activeprobe.data import load_dataset, sha256
from activeprobe.eval import score
from activeprobe.explore import summarize_exploration
from activeprobe.index import CheapIndex
from activeprobe.probing import verify_next
from activeprobe.selector import EvidenceStore, render_answer


def next_ids(example, prefix, response, feedback):
    # Fixed K control: when sufficient, spend the remaining quota on original needs.
    queries = response['missing_slots'] if feedback and not response['sufficient'] else prefix['slots']
    remaining = prefix['budget'] - len(prefix['opened_ids'])
    handles = CheapIndex(example, seed=prefix['seed'], mode='balanced').find(
        queries, prefix['opened_ids'], top_r=remaining)
    return queries, handles, [h['quote_id'] for h in handles]


def replay(example, backend, root, prefix, source, feedback):
    started = time.perf_counter()
    reused_cost = backend.ledger.spent_usd_upper
    reused_event_count = len(backend.ledger.events)
    store = EvidenceStore(example, root, backend, prefix['budget'])
    store.opened_ids = list(prefix['opened_ids'])
    store.observations = deepcopy(prefix['observations'])
    response = source['decisions'][-1]['raw_response']
    visible = prefix['observations'] if feedback else []
    old_handles = source['decisions'][-1]['handles']
    verify_next(response, old_handles, visible, prefix['budget']-len(store.opened_ids), True, feedback, prefix['slots'])
    queries, handles, ids = next_ids(example, prefix, response, feedback)
    selected = list(store.opened_ids)
    status, error, answer, citations = 'ok', None, '', []
    try:
        store.open(ids)
        selected.extend(ids)
        result = backend.call('answer', {'question': example.question, 'observations': store.observations})
        answer, citations = render_answer(result, selected)
    except (ModelError, BudgetExceeded, OSError) as exc:
        status = 'budget_exhausted' if isinstance(exc, BudgetExceeded) else 'error'
        error = str(exc)
    # Prefix wall time plus the assessment request; OPEN event latency is nested.
    reused_latency = prefix['latency_ms'] + next(e['latency_ms'] for e in backend.ledger.events[:reused_event_count]
                                                if e['stage'] == 'probe_next')
    return {'q_id': example.q_id, 'method': 'gap_retrieve_fixed' if feedback else 'slot_retrieve_fixed',
            'protocol': 'posthoc_gap_retrieval_v1', 'seed': prefix['seed'], 'open_budget': prefix['budget'],
            'backend': backend.name, 'index_mode': 'balanced', 'clue_chars': 96, 'status': status, 'error': error,
            'matched_open_count': True, 'stop_reason': 'open_budget' if status == 'ok' else status,
            'opened_ids': store.opened_ids, 'selected_ids': selected, 'observations': store.observations,
            'answer': answer, 'citations': citations,
            'rounds': sum(e.get('stage') == 'open' for e in backend.ledger.events),
            'shared_prefix_id': prefix['prefix_id'], 'source_method': source['method'],
            'decisions': [{'handles': prefix['handles'], 'ids': prefix['opened_ids']},
                          {'handles': handles, 'ids': ids, 'queries': queries, 'reused_assessment': response}],
            'cost_usd_upper': backend.ledger.spent_usd_upper,
            'reused_history_cost_usd_upper': reused_cost,
            'incremental_physical_cost_usd_upper': backend.ledger.spent_usd_upper-reused_cost,
            'reused_event_count': reused_event_count, 'trace': backend.ledger.events,
            'attributed_path_latency_ms': reused_latency+(time.perf_counter()-started)*1000,
            'cost_scope': 'Attributed independent path includes reused first selection, reader and gap assessment; '
                          'fresh physical charges include only new second-batch inspection and answer.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('--from-run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--image-root', type=Path, default=Path('data/mmdocrag'))
    parser.add_argument('--key-prompt', action='store_true')
    parser.add_argument('--max-run-usd', type=float, default=.10)
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        parser.error('output must be empty')
    manifest = json.loads((args.from_run/'manifest.json').read_text())
    summary = json.loads((args.from_run/'summary.json').read_text())
    if summary['aborted'] or manifest['backend'] != 'api':
        parser.error('source must be a completed API experiment')
    if sha256(args.dataset) != manifest['dataset_sha256']:
        parser.error('dataset mismatch')
    source_hash = hashlib.sha256(b''.join(p.read_bytes() for p in sorted(
        (Path(__file__).resolve().parents[1]/'activeprobe').glob('*.py')))).hexdigest()
    if source_hash != manifest['source_sha256']:
        parser.error('runtime changed since source experiment; cannot mix reader/answer protocols')
    pairs = list(load_dataset(args.dataset))
    if [e.q_id for e, _ in pairs] != manifest['q_ids']:
        parser.error('complete matching question set required')
    prefixes = {p['q_id']: p for p in map(json.loads, (args.from_run/'prefixes.jsonl').read_text().splitlines())}
    source_rows = {(r['q_id'], r['method']): r for r in map(json.loads, (args.from_run/'trace.jsonl').read_text().splitlines())}
    if any(source_rows[e.q_id, m]['status'] != 'ok' for e, _ in pairs for m in ('blind_fixed','feedback_fixed')):
        parser.error('source controls must all succeed')
    config = manifest['config']
    keys = load_credentials(config, args.key_prompt, roles=('reader','answer'))
    physical = Ledger(args.max_run_usd)
    run_manifest = {'kind': 'posthoc_gap_retrieval', 'created_utc': datetime.now(timezone.utc).isoformat(),
                    'source_run': str(args.from_run), 'source_manifest_sha256': sha256(args.from_run/'manifest.json'),
                    'source_trace_sha256': sha256(args.from_run/'trace.jsonl'), 'script_sha256': sha256(Path(__file__)),
                    'runtime_source_sha256': source_hash, 'dataset_sha256': sha256(args.dataset),
                    'config': config, 'q_ids': manifest['q_ids'], 'max_run_usd': args.max_run_usd,
                    'policy': 'Same first probe and existing assessment; balanced FIND(original slots or observed gaps), '
                              'top_r=remaining OPEN count, then open all returned handles. No new planner call.',
                    'limitations': 'Designed after inspecting this dev sample. Reused assessments saw the frozen original '
                                   'handles, not the newly retrieved ones. Not a held-out validation or fixed-exposure ablation.'}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out/'manifest.json').write_text(json.dumps(run_manifest, indent=2)+'\n')
    rows, aborted = [], False
    rng = random.Random(manifest['seed'])
    with (args.out/'trace.jsonl').open('w') as stream:
        for example, target in pairs:
            order = [False, True]
            rng.shuffle(order)
            for feedback in order:
                source = source_rows[example.q_id, 'feedback_fixed' if feedback else 'blind_fixed']
                history = []
                for event in source['trace']:
                    history.append(deepcopy(event))
                    if event['stage'] == 'probe_next':
                        break
                assert history[-1]['stage'] == 'probe_next'
                reused = sum(e.get('cost_usd_upper', 0) for e in history)
                remaining = args.max_run_usd-physical.spent_usd_upper
                if remaining <= 0:
                    aborted = True
                    break
                ledger = Ledger(min(.10, reused+remaining))
                for event in history:
                    ledger.record(event)
                model = APIBackend(config, keys, ledger, required_roles=('reader','answer'))
                row = replay(example, model, args.image_root, prefixes[example.q_id], source, feedback)
                row.update(dataset_sha256=manifest['dataset_sha256'], config_sha256=manifest['config_sha256'],
                           source_sha256=source_hash, policy_script_sha256=run_manifest['script_sha256'])
                row['metrics'] = score(row, target)
                for event in row['trace'][row['reused_event_count']:]:
                    physical.record(deepcopy(event))
                stream.write(json.dumps(row, ensure_ascii=False)+'\n')
                stream.flush()
                rows.append(row)
                print(f'q={example.q_id} {row["method"]}: {row["status"]}; opened={row["opened_ids"]}; '
                      f'fresh ceiling=${row["incremental_physical_cost_usd_upper"]:.6f}', flush=True)
                if row['status'] != 'ok':
                    aborted = True
                    break
            if aborted:
                break
    result = summarize_exploration(rows, physical, [], aborted)
    result.update(kind='posthoc_gap_retrieval', reused_prefixes=len(prefixes),
                  warning=run_manifest['limitations']+' Costs attribute reused history; physical totals count new calls only.')
    (args.out/'summary.json').write_text(json.dumps(result, indent=2)+'\n')
    print(f'Fresh physical total ceiling=${physical.spent_usd_upper:.6f}; aborted={aborted}')
    if aborted:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
