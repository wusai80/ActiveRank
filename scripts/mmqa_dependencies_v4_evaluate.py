"""Frozen dependency/priority probe,35 initial regressions, and B32 control."""
from copy import deepcopy
import gzip
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from activeprobe.need_conditioned_dependencies import plan as plan_v4
from activeprobe.need_conditioned_acquisition import plan as plan_v3
from activeprobe.need_conditioned_exploration_guarded import plan as plan_v2
from activeprobe.dependency_routing import restore_priorities

OUT = ROOT / 'outputs/mmqa-dependencies-v4-evaluation-20261124'
BASE = ROOT / 'outputs/mmqa-exploration-v2-guarded-replay35-20261124'
PILOT = ROOT / 'outputs/mmqa-conditional-acquisition-pilot3-20261124'
SOURCE = ROOT / 'outputs/mmqa-gpt-b30-h36-screened26-20261123'
TRANSFER = ROOT / 'outputs/mmqa-locked-filter-transfer10-20261124'


def load(p): return json.loads(p.read_text())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def write(name, value): (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def main():
    OUT.mkdir(exist_ok=False)
    configs = {v: load(ROOT / 'configs' / f) for v, f in [('v4', 'need-conditioned-dependencies-v4.json'),
              ('v3', 'need-conditioned-acquisition-v3.json'), ('v2', 'need-conditioned-exploration-v2-guarded.json')]}
    hashes = {}
    def pinned(path):
        hashes[str(path)] = sha(path)
        return load(path)
    for path in [Path(__file__), ROOT / 'activeprobe/need_conditioned_dependencies.py',
                 ROOT / 'activeprobe/dependency_routing.py', ROOT / 'configs/need-conditioned-dependencies-v4.json']:
        hashes[str(path)] = sha(path)
    timelines = {r['index']: r for r in pinned(BASE / 'timelines.json')}
    oldresults = {r['index']: r for r in pinned(BASE / 'results.json') if r['method'] == 'exploration_v2_guarded'}
    oldplans = {r['index']: r['result'] for r in pinned(BASE / 'plans.json')}
    warmplans = {(r['index'], r['method']): r['plan'] for r in pinned(PILOT / 'evaluation/plans.json')}
    cases = {}
    selections, plans = [], []
    write('protocol.json', dict(config=configs['v4'], new_llm_calls=0, budget=30, horizon=36,
        development_replay=True, parameter_grid_search=False, outcome_optimized_constants=False,
        full_initial_questions=35, conditional_checkpoints=[14, 20, 22], regression_control=36,
        extra_budget_control=dict(index=13, budget=32),
        limitations='All cases exposed. Initial35 tests restored priorities, not new35 model feedback. Conditional3 starts at identical historical checkpoints. Gold ranks never enter allocator.'))

    def selection(index, cohort, method, state, rows, result):
        qid = timelines[index]['qid']
        selections.append(dict(index=index, qid=qid, cohort=cohort, method=method,
            observed_paid=state['observed_prefix_depths'], paid_counts=result['paid_counts'], scan_depths=result['scan_depths'],
            selected_doc_ids={s: [r['doc_id'] for r in rows[s] if r['id'] in result['selected_evidence_ids'][s]] for s in rows}))
        plans.append(dict(index=index, cohort=cohort, method=method, plan=result))

    for index, row in sorted(timelines.items()):
        folder = SOURCE / 'initial' if index <= 25 or index == 27 else TRANSFER / 'valid-subset/allocations-b30'
        a = pinned(folder / (row['qid'] + '.json'))
        cases[index] = a
        annotation = None
        for source in ('mmqa-single-gpt-scale36-20261123', 'mmqa-locked-filter-transfer10-20261124'):
            path = ROOT / 'outputs' / source / 'calls' / f'S{index:02d}P' / 'validated.json'
            if path.exists():
                response = pinned(path)['response']
                try:
                    annotation = restore_priorities(a['state'], a['parameters'], response)
                    break
                except (AssertionError, KeyError):
                    pass
        assert annotation is not None, index
        selection(index, 'initial35', 'v2', a['state'], row['sources'], oldplans[index])
        result = plan_v4(a['state'], a['parameters'], row['sources'], configs['v4'], hypothesis_priorities=annotation)
        selection(index, 'initial35', 'v4', a['state'], row['sources'], result)

    for index in (14, 20, 22):
        a = pinned(PILOT / 'inputs' / f'S{index:02d}' / 'checkpoint.json')
        acquisition = pinned(PILOT / 'annotations' / f'S{index:02d}.json')
        response = pinned(SOURCE / 'calls' / f'B30H36S{index:02d}D1' / 'validated.json')['response']
        priorities = restore_priorities(a['state'], a['parameters'], response)
        rows = deepcopy(timelines[index]['sources'])
        for s in rows:
            depth = a['state']['observed_prefix_depths'][s]
            # If an earlier filter skipped any now-read record, its entire
            # subsequent filter trajectory would need rebuilding. Refuse it.
            assert all(r['action'] == 'read' for r in rows[s][:depth])
            preview = {r['rank']: r for r in a['preview'][s]}
            for r in rows[s][depth:]:
                v = preview[r['rank']]
                r['question_match'] = v['title_mentioned_in_question']
                r['cross_source_match'] = any(x['source'] != s for x in v['same_title_as_observed'])
        old = plan_v3(a['state'], a['parameters'], rows, configs['v3'], acquisition)
        assert old == warmplans[index, 'v3_acquisition'], index
        selection(index, 'checkpoint3', 'v3', a['state'], rows, old)
        result = plan_v4(a['state'], a['parameters'], rows, configs['v4'], acquisition, priorities)
        selection(index, 'checkpoint3', 'v4', a['state'], rows, result)

    a = deepcopy(cases[13])
    a['state']['total_candidate_budget'] = 32
    result = plan_v2(a['state'], a['parameters'], timelines[13]['sources'], configs['v2'])
    selection(13, 'budget_control', 'v2_B32', a['state'], timelines[13]['sources'], result)
    write('selections.json', selections); write('plans.json', plans)
    lock = {f: sha(OUT / f) for f in ('selections.json', 'plans.json')}
    write('selection-lock.json', lock); write('input-lock.json', hashes)
    ids = {r['qid'] for r in selections}
    ranks = load(SOURCE / 'rankings.json'); ranks.update(load(TRANSFER / 'rankings.json'))
    with gzip.open(ROOT / 'data/mmqa/MMQA_train.jsonl.gz', 'rt') as stream:
        labels = {q['qid']: q for line in stream if (q := json.loads(line))['qid'] in ids}
    results = []
    for r in selections:
        sources = {}
        for s in ('text', 'image'):
            gold = {e['doc_id'] for e in labels[r['qid']]['supporting_context'] if e['doc_part'] == s}
            picked = set(r['selected_doc_ids'][s]); order = ranks[r['qid']]['text' if s == 'text' else 'image_clip']
            sources[s] = dict(covered=gold <= picked, hits=len(gold & picked), total=len(gold),
                              missing_ranks=sorted(order.index(d)+1 for d in gold-picked))
        results.append(dict(**r, sources=sources, covered=all(v['covered'] for v in sources.values())))
    summary = {}
    for cohort, method in sorted({(r['cohort'], r['method']) for r in results}):
        rr = [r for r in results if (r['cohort'], r['method']) == (cohort, method)]
        base_method = 'v2' if cohort == 'initial35' else 'v3'
        baseline = {r['index']: r for r in results if r['cohort'] == cohort and r['method'] == base_method}
        summary[cohort + '/' + method] = dict(n=len(rr), covered=sum(r['covered'] for r in rr),
            paid=sum(sum(r['paid_counts'].values()) for r in rr),
            wins=[r['index'] for r in rr if r['covered'] and r['index'] in baseline and not baseline[r['index']]['covered']],
            losses=[r['index'] for r in rr if not r['covered'] and r['index'] in baseline and baseline[r['index']]['covered']],
            sources={s: dict(hits=sum(r['sources'][s]['hits'] for r in rr), total=sum(r['sources'][s]['total'] for r in rr)) for s in ('text', 'image')})
    write('results.json', results); write('summary.json', summary)
    for name, h in lock.items(): assert sha(OUT / name) == h
    for path, h in hashes.items(): assert sha(Path(path)) == h
    write('audit.json', dict(historical_checkpoint_reproduction=True, input_hashes_unchanged=True,
        selections_frozen_before_labels=True, new_llm_calls=0, fresh_dynamic_run=False, fixed_v4_parameters=True))
    print(json.dumps(summary, indent=2))
    for r in results:
        if r['cohort'] != 'initial35' or r['index'] in (14, 20, 22, 36):
            print(r['index'], r['cohort'], r['method'], r['paid_counts'], r['scan_depths'], r['covered'])


if __name__ == '__main__': main()
