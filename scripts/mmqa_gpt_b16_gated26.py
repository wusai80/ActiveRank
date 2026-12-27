"""B16 gated feedback with frozen GPT initial semantics; fresh dynamic inputs.

Static baseline is a budget-only replan. No B12 feedback response is reused.
Serial, at least90s between request starts, no automatic transport retry.
"""
import argparse
from copy import deepcopy
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import mmqa_single_grok_scale36 as engine
import mmqa_gpt_native_transport as native
import mmqa_gpt_http_resume as http
from activeprobe.conditioned_bound_prefix_plan import plan_static
from activeprobe.evidence_gated_budget import gate_update
from activeprobe.budget_failure_recovery import recover_previous_plan, validate_final_prefix
from mmqa_gpt_interim26_audit import score

SOURCE = ROOT / 'outputs/mmqa-single-gpt-scale36-20261123'
STATIC = ROOT / 'outputs/mmqa-b16-frozen-state26-20261123'
OUT = ROOT / 'outputs/mmqa-gpt-b16-gated26-20261123'
WORK = Path('/private/tmp/activerank-gpt-b16-gated26-20261123')
load, write, sha, tree = engine.load, engine.write, engine.sha, engine.tree


def status(value, **kwargs):
    (OUT / 'status.json').write_text(json.dumps(dict(status=value, updated_unix=time.time(), **kwargs), indent=2) + '\n')


def prepare():
    OUT.mkdir(exist_ok=False)
    protocol = load(SOURCE / 'protocol.json')
    ids = load(ROOT / 'outputs/mmqa-gpt-interim26-20261123/pre-scoring-lock.json')['qids']
    qs = [q for q in protocol['questions'] if q['qid'] in ids]
    assert len(qs) == 26
    for name in ('rankings.json', 'common-tables.json', 'allocator-config.json'):
        write(OUT / name, load(SOURCE / name))
    config = load(OUT / 'allocator-config.json')
    initial_hashes = {}
    predictions = {r['qid']: r for r in load(STATIC / 'predictions.json')}
    for q in qs:
        path = SOURCE / 'initial' / (q['qid'] + '.json')
        a = load(path); initial_hashes[str(path)] = sha(path)
        a['state']['total_candidate_budget'] = 16
        a['plan'] = plan_static(a['state'], a['parameters'], a['preview'], config)
        assert a['plan'] == predictions[q['qid']]['plan']
        write(OUT / 'initial' / path.name, a)
    # Preserve byte-identical existing image transport, without writing to SOURCE.
    (OUT / 'canonical-images').mkdir()
    for f in (SOURCE / 'canonical-images').glob('*.png'):
        os.link(f, OUT / 'canonical-images' / f.name)
    files = [Path(__file__), ROOT / 'activeprobe/evidence_gated_budget.py',
             ROOT / 'activeprobe/observed_budget_loop.py', ROOT / 'activeprobe/conditioned_bound_prefix_plan.py',
             Path(native.__file__), Path(http.__file__), Path(engine.__file__)]
    write(OUT / 'protocol.json', dict(questions=qs, model=native.MODEL, effort=native.EFFORT,
          budget=16, metadata_horizon=12, initial_depths={'text': 2, 'image': 2}, batch_size=2,
          max_feedback_per_question=5, max_model_calls=130, concurrency=1,
          min_seconds_between_request_starts=90, automatic_transport_retries=0,
          prompt=protocol['dynamic_prompt'], code={str(f): sha(f) for f in files},
          source_initial_hashes=initial_hashes,
          initial_semantics='Frozen B12 GPT initial needs/state/ordinal parameters; only allocator cap changes to16, metadata horizon stays12. Not fresh initial B16 elicitation.',
          dynamic='Fresh same-model feedback on every B16 execution prefix; evidence gate rejects unsupported updates then executes previous valid plan to completion.',
          failure='Any transport/429 stops. Semantic contract failure uses previous valid plan. No semantic repair or output resampling.',
          known_outcomes='All26 B12 outcomes and the separate frozen-state B16 static results already viewed. This is exposed-set diagnostic testing, not held-out evaluation.',
          endpoint='Annotated support coverage, not QA accuracy. No final reader calls.'))
    write(OUT / 'prepared-lock.json', tree(OUT))
    status('prepared', completed=0, questions=26)
    print('Prepared B16 same26, frozen initial semantics, fresh gated feedback.', flush=True)


def bind():
    engine.OUT = OUT; engine.WORK = WORK
    engine.resources.cache_clear(); engine.canonical_image.cache_clear()
    native.OUT = OUT; native.command = http.command; native.validate_trace = http.validate_trace


def payload(q, a, commit):
    depths = commit['after']
    data, files, selected = engine.evidence(q, depths)
    ranks, catalogs, _, tables = engine.resources()
    order = {'text': ranks[q['qid']]['text'], 'image': ranks[q['qid']]['image_clip']}
    preview = engine.app.make_preview(order, catalogs, depths, 16, q['question'], tables[q['qid']], horizon=12)
    data.update(frozen_requirements=deepcopy(a['state']['requirements']),
        observed_prefix_depths=dict(depths), total_candidate_budget=16,
        queue_lengths={s: len(v) for s, v in order.items()}, cheap_metadata_preview=preview,
        previous_observed_state=deepcopy(a['state']), previous_proposed_quotas=deepcopy(a['plan']['quotas']),
        new_observation_ids=[('T' if r['source'] == 'text' else 'I') + f"{r['rank']:02d}" for r in commit['records']],
        budget_ledgers={'raw_evidence': {'limit': 16, 'consumed': sum(depths.values()), 'remaining': 16 - sum(depths.values())},
                       'routing_metadata': engine.app.metadata_ledger(preview)})
    data['native_title_catalog'] = engine.app.binding_catalog(data)
    return data, files, selected


def finish(q, quotas, observed, calls, reason):
    validate_final_prefix(quotas, observed, 16, load(OUT / 'initial' / (q['qid'] + '.json'))['state']['queue_lengths'])
    data, files, selected = engine.evidence(q, quotas)
    folder = OUT / 'final-contexts' / q['qid']; folder.mkdir(parents=True, exist_ok=False)
    write(folder / 'input.json', data)
    for name, source in files.items():
        shutil.copyfile(source, folder / name)
    write(OUT / 'terminal' / (q['qid'] + '.json'), dict(**q, quotas=quotas, committed=observed,
          feedback_calls=calls, reason=reason, selected_ids=selected, context_hashes=tree(folder)))
    print(json.dumps({'index': q['index'], 'terminal': True, 'feedback_calls': calls, 'reason': reason}), flush=True)


def run_question(q, p, cfg):
    a = load(OUT / 'initial' / (q['qid'] + '.json'))
    for turn in range(1, 7):
        commit = engine.commit_batch(a['state'], a['plan'], 2)
        if commit['action'] == 'stop' or not commit['requires_model_update']:
            finish(q, commit['after'], commit['after'], turn - 1, 'initial_or_updated_stop' if commit['action'] == 'stop' else 'cap_final_batch')
            return
        assert turn <= 5
        job = f"B16S{q['index']:02d}D{turn}"
        done = OUT / 'updates' / (job + '.json')
        if done.exists():
            saved = load(done)
            assert saved['commit'] == commit
            result = saved['gate']; a = result['allocation']
        else:
            data, files, _ = payload(q, a, commit)
            j = engine.packet(q, job, data, files, p['prompt'])
            assert tree(Path(j['workspace'])) == j['input_hashes']
            prior = list((OUT / 'calls').glob('*/started.json'))
            assert len(prior) < p['max_model_calls']
            if prior:
                last = max(load(f)['started_unix'] for f in prior)
                remaining = last + p['min_seconds_between_request_starts'] - time.time()
                if remaining > 0:
                    status('cooling_down', active_job=job, wait_seconds=remaining,
                           completed=len(list((OUT / 'terminal').glob('*.json'))))
                    while remaining > 0:
                        time.sleep(min(30, remaining)); remaining = last + p['min_seconds_between_request_starts'] - time.time()
            status('running', active_job=job, completed=len(list((OUT / 'terminal').glob('*.json'))))
            receipt = native.call(job, Path(j['workspace']), p['prompt'], True)
            assert tree(Path(j['workspace'])) == j['input_hashes']
            try:
                proposed = engine.parse_allocation(data, receipt['response'], cfg)
                result = gate_update(a, proposed, commit, cfg)
            except Exception as exc:
                write(OUT / 'failures' / (job + '.json'), {'error': str(exc), 'model_output_repaired': False})
                recovery = recover_previous_plan(a['state'], a['plan'], commit['after'], 'feedback_contract_failure')
                finish(q, recovery['quotas'], commit['after'], turn, 'feedback_contract_failure_retains_plan')
                return
            write(done, {'commit': commit, 'gate': result, 'response_trace_sha256': receipt['trace_sha256']})
            a = result['allocation']
        if result['finish_without_more_feedback']:
            finish(q, a['plan']['quotas'], commit['after'], turn, 'evidence_gate_retains_plan')
            return
    raise AssertionError('Missing terminal')


def evaluate(p):
    assert len(list((OUT / 'terminal').glob('*.json'))) == 26
    write(OUT / 'inference-lock.json', tree(OUT))
    ids = {q['qid'] for q in p['questions']}
    with gzip.open(ROOT / 'data/mmqa/MMQA_train.jsonl.gz', 'rt') as f:
        labels = {q['qid']: q for line in f if (q := json.loads(line))['qid'] in ids}
    ranks = load(OUT / 'rankings.json'); rows = []
    for q in p['questions']:
        terminal = load(OUT / 'terminal' / (q['qid'] + '.json'))
        assert tree(OUT / 'final-contexts' / q['qid']) == terminal['context_hashes']
        for arm, quotas in [('gated_dynamic', terminal['quotas']),
                            ('frozen_initial', load(OUT / 'initial' / (q['qid'] + '.json'))['plan']['quotas']),
                            ('uniform_8_8', {'text': 8, 'image': 8})]:
            value = score(labels[q['qid']], ranks[q['qid']], quotas)
            minimum = value['minimum_budget_with_initial2_each']
            value['annotation_feasible'] = minimum is not None and minimum <= 16
            rows.append(dict(**q, arm=arm, quotas=quotas, **value))
    write(OUT / 'evaluation/results.json', rows)
    summary = {arm: dict(n=26, covered=sum(r['covered'] for r in rows if r['arm'] == arm),
                         selected_records=sum(sum(r['quotas'].values()) for r in rows if r['arm'] == arm))
               for arm in ('gated_dynamic', 'frozen_initial', 'uniform_8_8')}
    write(OUT / 'evaluation/summary.json', summary)
    status('complete', completed=26, summary=summary)
    print(json.dumps(summary), flush=True)


def run():
    p = load(OUT / 'protocol.json')
    for key in ('code', 'source_initial_hashes'):
        for name, digest in p[key].items():
            assert sha(Path(name)) == digest
    for name, digest in load(OUT / 'prepared-lock.json').items():
        assert sha(OUT / name) == digest
    cfg = load(OUT / 'allocator-config.json')
    try:
        for q in p['questions']:
            if not (OUT / 'terminal' / (q['qid'] + '.json')).exists():
                run_question(q, p, cfg)
        evaluate(p)
    except Exception as exc:
        status('blocked', error=str(exc), completed=len(list((OUT / 'terminal').glob('*.json'))),
               valid_responses=len(list((OUT / 'calls').glob('*/validated.json'))))
        print(json.dumps({'blocked': str(exc)}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('command', choices=['prepare', 'run'])
    args = parser.parse_args(); bind(); globals()[args.command]()
