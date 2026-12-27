"""Prepare source queues for new experiments using the adopted fusion default.

Old experiment scripts remain frozen reproductions. New allocation/reader runs
must consume this output's rankings and rebuild their inputs, not reuse decisions.
No provider calls or label loading occur here.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from activeprobe.need_coverage_fusion import fuse_need_coverage


def load(p): return json.loads(p.read_text())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    config_path = ROOT / 'configs/mmqa-active-fusion.json'
    cfg = load(config_path)
    assert cfg['active_method'] == 'need_coverage_v1'
    for artifact in cfg['artifacts'].values():
        assert sha(ROOT / artifact['path']) == artifact['sha256'], artifact['path']
    parent = ROOT / cfg['parent']
    for name, digest in load(parent / 'delivery-manifest.json').items():
        assert sha(parent / name) == digest, name
    traces = load(parent / 'retrieval-traces.json')
    fallback = load(ROOT / cfg['fallback'])
    jobs = {r['qid']: r['job_id'] for r in load(parent / 'query-jobs.json')}
    rankings = {}
    for qid, trace in traces.items():
        needs = load(parent / 'inputs' / f'{jobs[qid]}.json')['frozen_requirements']
        queries = load(parent / 'queries' / f'{qid}.json')['response']['queries']
        rankings[qid] = {}
        for source, key in [('text', 'text'), ('image', 'image_clip')]:
            assert len(queries[source]) == len(trace[source])
            assert all(q['query'] == r['query'] for q, r in zip(queries[source], trace[source]))
            rows = [dict(q, ranking=r['ranking']) for q, r in zip(queries[source], trace[source])]
            rankings[qid][key], _ = fuse_need_coverage(rows, fallback[qid][key],
                [n['id'] for n in needs], **cfg['parameters'])
    validated = ROOT / cfg['artifacts']['validated_rankings']['path']
    assert rankings == load(validated), 'Adopted queues must reproduce the validated version exactly'
    out = args.output or ROOT / cfg['default_output']
    out.mkdir(parents=True, exist_ok=False)
    (out / 'rankings.json').write_bytes(validated.read_bytes())
    (out / 'affinity-traces-no-labels.json').write_bytes(
        (ROOT / cfg['artifacts']['validated_traces']['path']).read_bytes())
    (out / 'active-config.json').write_bytes(config_path.read_bytes())
    metadata = {'method': cfg['active_method'], 'question_count': len(rankings),
        'source_queues_exactly_reproduced': sum(len(r) for r in rankings.values()),
        'rankings_for_allocator_and_reader': str((out / 'rankings.json').resolve()),
        'baseline_rankings': str(parent / 'rankings.json'),
        'needs_and_public_evidence_parent': str(parent),
        'inputs_must_be_rebuilt': True, 'old_decisions_or_answers_copied': False,
        'zero_gain_is_stop_rule': False, 'new_model_calls': 0,
        'code_sha256': sha(Path(__file__)),
        'parent_manifest_sha256': sha(parent / 'delivery-manifest.json')}
    (out / 'activation.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + '\n')
    (out / 'delivery-manifest.json').write_text(json.dumps(
        {p.name: sha(p) for p in sorted(out.iterdir()) if p.is_file()}, indent=2) + '\n')
    print(json.dumps(metadata, ensure_ascii=False))


if __name__ == '__main__':
    main()
