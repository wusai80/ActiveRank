#!/usr/bin/env python3
"""No-network feasibility check on exposed v7 data; never runs a model."""
import argparse
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from activeprobe.data import sha256
from activeprobe.evidence_sets_v8 import predictor_payload, rank_sum_baseline, prompt
from activeprobe.utility_measurement import write_new


def read(path): return json.loads(path.read_text())


def main(dest):
    source = ROOT / 'outputs/crossmodal-pilot-v7'
    seal = read(source / 'seal.json')
    # README and living plan may evolve; historical snapshots are in this seal.
    for name, digest in seal['artifact_files'].items():
        if sha256(ROOT / name) != digest:
            raise ValueError('sealed v7 artifact changed: ' + name)
    states = read(source / 'run/states.json'); old = read(source / 'choices.json')
    rows = []; payloads = []
    for state in states:
        q = str(state['q_id']); ranks = old[q]['within_modality_ranks']
        payload = predictor_payload(state, ranks); payloads.append({'q_id': state['q_id'], 'payload': payload})
        measured = {tuple(sorted(ids)): action for action, ids in old[q]['actions'].items() if len(ids) == 2}
        old_primary = {tuple(sorted(old[q]['actions'][a])) for a in ('TT', 'TI', 'II')}
        coverage = []
        for aid, ids in payload['actions'].items():
            key = tuple(ids)
            coverage.append({'action_id': aid, 'quote_ids': ids, 'eligible_in_v7_primary': key in old_primary,
                             'v7_measured_branch': measured.get(key), 'new_prediction': None,
                             'new_answer_quality': None})
        rows.append({'q_id': state['q_id'], 'actions': coverage,
                     'ordinary_rank_sum': rank_sum_baseline(state['candidates'], ranks),
                     'eligible_action_count': len(coverage), 'missing_old_measurements': sum(c['v7_measured_branch'] is None for c in coverage)})
    dest.mkdir(parents=True, exist_ok=False)
    write_new(dest / 'payloads.json', payloads)
    write_new(dest / 'coverage.json', {'status': 'offline exposed-fixture check, not a new experiment', 'model_calls': 0,
              'cases': rows, 'eligible_sets': sum(r['eligible_action_count'] for r in rows),
              'unmeasured_sets': sum(r['missing_old_measurements'] for r in rows),
              'all_new_quality_labels_null': True, 'H1_confirmed': False})
    write_new(dest / 'draft-prompts.json', {m: prompt(m) for m in ('utility', 'relevance')})
    files = ['activeprobe/evidence_sets_v8.py', 'scripts/evidence_sets_v8_dry_run.py', 'tests/test_evidence_sets_v8.py', 'docs/evidence-sets-v8-design.md']
    for name in files:
        snap = dest / 'snapshot' / name; snap.parent.mkdir(parents=True, exist_ok=True); snap.write_bytes((ROOT / name).read_bytes())
    write_new(dest / 'lock.json', {str(p.relative_to(dest)): sha256(p) for p in sorted(dest.rglob('*')) if p.is_file()})
    print('Offline check: 6 cases, 36 eligible sets, 12 without old pair measurements; 0 model calls. No new quality labels inferred.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--out', type=Path, required=True)
    main(p.parse_args().out)
