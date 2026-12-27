"""Development-only shared-prefix experiment. Never silently resume or retry."""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import statistics

from .backend import APIBackend, MockBackend, ModelError
from .budget import BudgetExceeded, Ledger
from .config import load_credentials
from .data import load_dataset, sha256
from .eval import paired_bootstrap, score
from .probing import BRANCHES, prepare_prefix, run_branch, run_one_shot
from .selector import run


def branch_ledger(prefix, path_limit, physical_remaining):
    """The prefix has already been paid; only new requests consume remaining cash."""
    ledger = Ledger(min(path_limit, prefix['cost_usd_upper'] + physical_remaining))
    for event in prefix['trace']:
        ledger.record(deepcopy(event))
    return ledger


def summarize_exploration(rows, physical, prefixes, aborted):
    groups = []
    for method in sorted({r['method'] for r in rows}):
        group = [r for r in rows if r['method'] == method]
        mean = lambda f: statistics.mean(f(r) for r in group)
        groups.append({'method': method, 'n': len(group),
                       'n_ok': sum(r['status'] == 'ok' for r in group),
                       'mean_opened': mean(lambda r: len(r['opened_ids'])),
                       'mean_opened_recall': mean(lambda r: r['metrics']['opened_evidence']['recall']),
                       'mean_opened_f1': mean(lambda r: r['metrics']['opened_evidence']['f1']),
                       'mean_citation_f1': mean(lambda r: r['metrics']['citation']['f1']),
                       'mean_attributed_path_cost_usd_upper': mean(lambda r: r['cost_usd_upper']),
                       'mean_attributed_path_latency_ms': mean(lambda r: r['attributed_path_latency_ms']),
                       'mean_attributed_llm_calls': mean(lambda r: sum(e.get('llm_calls', 0) for e in r['trace'])),
                       'early_stops': sum(r['stop_reason'] == 'sufficient' for r in group)})
    summary = {'kind': 'shared_prefix_development_exploration', 'aborted': aborted, 'groups': groups,
               'actual_physical_cost_usd_upper': physical.spent_usd_upper,
               'actual_physical_llm_calls': sum(e.get('llm_calls', 0) for e in physical.events),
               'prefix_count': len(prefixes),
               'warning': 'Exploratory small dev sample. Evidence overlap is not answer correctness. '
                          'Path costs attribute the reused prefix to every policy; physical totals charge it once. '
                          'Only blind_fixed vs feedback_fixed matches exposure, prefix, and actual OPEN counts.'}
    left = [r for r in rows if r['method'] == 'feedback_fixed']
    right = [r for r in rows if r['method'] == 'blind_fixed']
    if not aborted and len(left) >= 2:
        assert {r['q_id']: r['shared_prefix_id'] for r in left} == {r['q_id']: r['shared_prefix_id'] for r in right}
        summary['feedback_minus_blind_opened_f1'] = paired_bootstrap(left, right)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--backend', choices=('mock', 'api'), default='mock')
    parser.add_argument('--config', type=Path, default=Path('configs/deepseek-flash.json'))
    parser.add_argument('--key-prompt', action='store_true')
    parser.add_argument('--image-root', type=Path, default=Path('data/mmdocrag'))
    parser.add_argument('--budget', type=int, choices=(2, 3, 5), default=3)
    parser.add_argument('--seed', type=int, default=45)
    parser.add_argument('--limit', type=int, default=6)
    parser.add_argument('--max-run-usd', type=float, default=.20)
    parser.add_argument('--max-usd-per-path', type=float, default=.10)
    parser.add_argument('--include-legacy', action='store_true')
    args = parser.parse_args()
    if args.limit <= 0 or 'evaluation' in args.dataset.name.lower():
        parser.error('positive limit and development split required')
    if args.out.exists() and any(args.out.iterdir()):
        parser.error('output directory must be empty')
    physical = Ledger(args.max_run_usd)
    Ledger(args.max_usd_per_path)
    pairs = []
    for pair in load_dataset(args.dataset):
        pairs.append(pair)
        if len(pairs) == args.limit:
            break
    if not pairs:
        parser.error('empty dataset')
    if any(args.budget > len(e.candidates) for e, _ in pairs):
        parser.error('infeasible OPEN budget')
    if args.backend == 'mock' and any(c.modality == 'image' for e, _ in pairs for c in e.candidates):
        parser.error('mock is only for text-only plumbing fixtures')
    config = json.loads(args.config.read_text()) if args.backend == 'api' else None
    credentials = load_credentials(config, args.key_prompt) if config else None
    def backend(ledger):
        return APIBackend(config, credentials, ledger) if config else MockBackend(ledger)
    backend(Ledger(args.max_usd_per_path))  # validate before creating an experiment
    fingerprints = {'dataset_sha256': sha256(args.dataset),
                    'config_sha256': hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
                    'source_sha256': hashlib.sha256(b''.join(p.read_bytes() for p in sorted(Path(__file__).parent.glob('*.py')))).hexdigest()}
    arms = list(BRANCHES) + ['one_shot_fixed'] + (['legacy_active'] if args.include_legacy else [])
    manifest = {'created_utc': datetime.now(timezone.utc).isoformat(), **fingerprints,
                'config': config, 'backend': args.backend, 'q_ids': [e.q_id for e, _ in pairs],
                'methods': arms, 'seed': args.seed, 'budget': args.budget,
                'max_run_usd': args.max_run_usd, 'max_usd_per_path': args.max_usd_per_path,
                'protocol': 'frozen_handles_probe_v1', 'frozen_handles': 6, 'scout_open': max(1, args.budget // 2),
                'order': 'shared prefix first; then seeded random order of all branches and independent baselines',
                'control': 'blind_fixed and feedback_fixed share exact first selection, readout, handles and call limits; '
                           'blind hides readout only during next selection; final answers see all their opened evidence',
                'legacy_caveat': 'legacy_active uses adaptive FIND and a different first-batch size; not a matched feedback ablation',
                'accounting': 'prefix physically executed once; attributed once to each branch; incremental cost charged separately'}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    rows, prefixes, aborted = [], [], False
    rng = random.Random(args.seed)
    with (args.out / 'trace.jsonl').open('w') as traces, (args.out / 'prefixes.jsonl').open('w') as prefix_file:
        for example, target in pairs:
            remaining = args.max_run_usd - physical.spent_usd_upper
            if remaining <= 0:
                aborted = True
                break
            prefix_backend = backend(Ledger(min(args.max_usd_per_path, remaining)))
            try:
                prefix = prepare_prefix(example, prefix_backend, args.image_root, args.budget, args.seed)
            except (BudgetExceeded, ModelError, OSError) as exc:
                prefix = {'q_id': example.q_id, 'status': 'error', 'error': str(exc),
                          'cost_usd_upper': prefix_backend.ledger.spent_usd_upper,
                          'trace': prefix_backend.ledger.events}
                aborted = True
            for event in prefix_backend.ledger.events:
                physical.record(deepcopy(event))
            prefix_file.write(json.dumps(prefix, ensure_ascii=False) + '\n')
            prefix_file.flush()
            prefixes.append(prefix)
            if aborted:
                print(f'q={example.q_id} shared prefix failed: {prefix["error"]}', flush=True)
                break
            order = list(arms)
            rng.shuffle(order)
            for method in order:
                remaining = args.max_run_usd - physical.spent_usd_upper
                if remaining <= 0:
                    aborted = True
                    break
                if method in BRANCHES:
                    model = backend(branch_ledger(prefix, args.max_usd_per_path, remaining))
                    row = run_branch(example, model, args.image_root, prefix, method)
                    new_events = row['trace'][len(prefix['trace']):]
                else:
                    model = backend(Ledger(min(args.max_usd_per_path, remaining)))
                    if method == 'one_shot_fixed':
                        row = run_one_shot(example, model, args.image_root, args.budget, args.seed)
                    else:
                        row = run(example, model, 'active', args.budget, args.image_root, args.seed, index_mode='balanced')
                        row.update(method=method, protocol='legacy_adaptive_find',
                                   attributed_path_latency_ms=row['latency_ms'], shared_prefix_id=None,
                                   incremental_physical_cost_usd_upper=row['cost_usd_upper'])
                    new_events = row['trace']
                for event in new_events:
                    physical.record(deepcopy(event))
                row.update(fingerprints)
                row['metrics'] = score(row, target)  # targets are used only after inference
                traces.write(json.dumps(row, ensure_ascii=False) + '\n')
                traces.flush()
                rows.append(row)
                print(f'q={example.q_id} {method}: {row["status"]}; OPEN={len(row["opened_ids"])}; '
                      f'path ceiling=${row["cost_usd_upper"]:.6f}', flush=True)
                if row['status'] != 'ok':
                    aborted = True
                    break
            if aborted:
                break
    summary = summarize_exploration(rows, physical, prefixes, aborted)
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(f'Physical total ceiling=${physical.spent_usd_upper:.6f}; aborted={aborted}', flush=True)
    if aborted:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
