"""Frozen 35-question B12 Kimi comparison, with no outcome-based selection."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, '/private/tmp/activerank-expanded-deps-20261122')
sys.path.insert(0, str(ROOT))
import mmqa_bound_transfer4 as reuse

app, e, base, parent = reuse.app, reuse.e, reuse.base, reuse.parent
load, write, sha, tree = reuse.load, reuse.write, reuse.sha, reuse.tree
POOL = ROOT / 'outputs/mmqa-expanded-pool-20261122'
OUT = ROOT / 'outputs/mmqa-expanded35-b12-20261122'


def jid(stage, index):
    return f'X{index:02d}{"N" if stage == "needs" else stage}'


def bind():
    reuse.OUT = OUT
    reuse.BUDGETS = (12,)
    reuse.jid = jid
    e.RANKS = OUT / 'rankings.json'
    e.CATALOG = POOL / 'text-catalog.json'
    e.ASSETS = POOL


def prepare():
    assert not OUT.exists()
    for name, digest in load(POOL / 'delivery-manifest.json').items():
        assert sha(POOL / name) == digest
    old = load(ROOT / 'outputs/mmqa-bound-transfer4-20261122/protocol.json')
    chosen = [q for q in load(POOL / 'questions.json') if q['split'] == 'evaluation']
    assert len(chosen) == 35
    questions = [dict(index=i, qid=q['qid'], question=q['question']) for i,q in enumerate(chosen,1)]
    write(OUT / 'sample-lock.json', {'qids': [q['qid'] for q in questions],
        'selection': 'All35 previously hash-selected evaluation groups, no label filtering.',
        'source_sample_sha256': sha(POOL / 'sample-lock.json')})
    ranks = load(POOL / 'rankings.json')
    write(e.RANKS, {q['qid']: ranks[q['qid']] for q in questions})
    tables = {t['id']: parent.table_data(t) for t in load(POOL / 'common-tables.json')}
    common = {q['qid']: tables[q['metadata']['table_id']] for q in chosen}
    write(OUT / 'common-tables.json', common)
    cfg = load(app.CONFIG); cfg['metadata_horizon'] = 12
    write(OUT / 'allocator-config.json', cfg)
    write(OUT / 'ordinary-baselines.json', {'12': load(POOL / 'ordinary-baselines.json')['12']})
    needs_prompt = old['needs_prompt'].replace('B12/B16', 'B12')
    parameter_prompt = old['parameter_prompt'].replace('BOTH budget conditions', 'this budget condition')
    for q in questions:
        data, files, _ = e.evidence(q['qid'], {'text': 2, 'image': 2})
        data.update(question=q['question'], reader_candidate_budget=8,
            common_table_is_fixed_background=True, observed_candidate_depths={'text': 2, 'image': 2},
            statistical_reference={'available': False, 'reason': 'No prior supplied to LLM.'})
        data['documents'].append(base.table_record(common[q['qid']]))
        base.check_table(data, common[q['qid']])
        reuse.packet('needs', q['index'], q['qid'], data, files, needs_prompt)
    code = list((ROOT / 'activeprobe').glob('*.py')) + list((ROOT / 'scripts').glob('*.py'))
    code += list((ROOT / 'skills/evidence-needs-planning/references').glob('*.md'))
    inputs = [POOL / name for name in ('delivery-manifest.json','sample-lock.json','rankings-lock.json',
        'questions.json','rankings.json','text-catalog.json','image-catalog.json','image-receipts.json',
        'common-tables.json','ordinary-baselines.json','baseline-fit-audit-only.json')]
    write(OUT / 'protocol.json', {'questions': questions, 'budgets': [12],
        'model': 'Local Kimi App K3.1 Pro / 进阶', 'max_tasks': 70, 'max_attempts': 70,
        'reader_calls': 0, 'dynamic_updates': False,
        'needs_prompt': needs_prompt, 'parameter_prompt': parameter_prompt,
        'scope': 'All35 evaluation groups from preselected expanded pool. Official train split, curated shared corpus, no official-test claim. B12 selected after suitability audit; exploratory validation.',
        'algorithm': 'Frozen original-query BM25/CLIP, initial2each, horizon12 title metadata, full common table outside cap. Same candidate algorithm as before pool selection.',
        'needs_stage': 'Original B8 needs schema retained exactly; its quotas discarded. Separate final allocator receives actual B12. No query rewriting.',
        'arms': ['uniform','trained_fixed','statistical_logcdf','preset_2_10','preset_4_8','preset_6_6','preset_8_4','preset_10_2','llm_state_default','llm_parameters','bound_parameters'],
        'comparison': 'Three heads share one Kimi state/parameter output; default uses LLM state. Only bound head changes endpoint generation. Ordinary models fit only on11 calibration groups.',
        'gate': 'First2 needs tasks: image access and schema only; never coverage-based.',
        'failure': 'No semantic repair/retry or question replacement. Failed needs skip dependent parameters; failed/review allocations remain in denominator35.',
        'evaluation': 'No scoring new model outputs until all tasks terminal and predictions frozen. No gold labels, answers or suitability audit in packets.',
        'cost': 'At most70 tasks; repeated2+2 previews and common table reported separately from selected raw records. App billed tokens unavailable.',
        'code': {str(p): sha(p) for p in code}, 'inputs': {str(p): sha(p) for p in inputs}})
    write(OUT / 'prepared-manifest.json', tree(OUT))
    print(json.dumps({'prepared_needs':35,'max_tasks':70,'out':str(OUT)}))


def mark_ui(job):
    assert (OUT / 'job-index' / f'{job}.json').exists()
    for name in ('result.json','visual-receipt.json'):
        assert (OUT / 'jobs' / job / name).exists()
    write(OUT / 'ui-completions' / f'{job}.json', {'job':job,
        'observed':'Kimi App task terminal, two final files visibly confirmed via CUA.',
        'model':'K3.1 Pro / 进阶'})


def evaluate():
    p = reuse.verify()
    for q in p['questions']:
        for stage in ('needs','P12'):
            if stage == 'P12' and (OUT / 'failures' / f'{jid("needs",q["index"])}.json').exists():
                continue
            key = jid(stage,q['index'])
            assert any((OUT / s / f'{key}.json').exists() for s in ('validated','failures')), key
    write(OUT / 'inference-lock.json', tree(OUT))
    qs = {q['qid']:q for q in parent.records(ROOT / 'data/mmqa/MMQA_train.jsonl.gz')}
    ranks = load(e.RANKS); baseline=load(OUT / 'ordinary-baselines.json')['12']; rows=[]
    for q in p['questions']:
        qid=q['qid']; quotas=deepcopy(baseline)
        path=OUT/'allocations/12'/f'{qid}.json'
        plans=load(path)['plans'] if path.exists() else {}
        for arm in ('llm_state_default','llm_parameters','bound_parameters'):
            plan=plans.get(arm,{}).get('plan',{})
            quotas[arm]=plan.get('quotas') if plan.get('action')!='review' else None
        for arm, quota in quotas.items():
            rows.append({'qid':qid,'budget':12,'arm':arm,'quotas':quota,
                **parent.coverage(qs[qid],ranks[qid],quota,12)})
    summary={arm:dict(parent.summarize([r for r in rows if r['arm']==arm]),
        selected_raw_records=sum(sum(r['quotas'].values()) for r in rows if r['arm']==arm and r['quotas'] is not None))
        for arm in p['arms']}
    write(OUT/'evaluation/results.json',rows); write(OUT/'evaluation/summary.json',summary)
    print(json.dumps(summary))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('command',choices=['prepare','collect','parameters','evaluate','verify','mark-ui']); parser.add_argument('--job')
    args=parser.parse_args(); bind()
    if args.command=='prepare': prepare()
    elif args.command=='mark-ui': mark_ui(args.job)
    elif args.command=='evaluate': evaluate()
    else: getattr(reuse,args.command)()
