"""Frozen exploration allocator on previously unused, two-queue search cases.

Allocation-only stress test: labels define the diagnostic stratum and score
prefix coverage, never estimator inputs. No answer-accuracy claim.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from activeprobe.exploration_budget import allocate
import activeprobe.exploration_budget as policy
from inspect_mmqa_library_structure import sha, records, DEV
from mmqa_need_guided import save, pairs
import mmqa_dynamic_quota_pilot as source
import mmqa_exploration_budget_pilot as previous
import mmqa_visual_reader_transport as transport

OUT = ROOT / 'outputs/mmqa-exploration-transfer-20261117'
WORK = Path('/private/tmp/activerank-mmqa-exploration-transfer-20261117')
BUDGET = 7
SEED = 'frozen-exploration-transfer-v1'
VIEW = 'image_linked_clip'


def load(path):
    return json.loads(Path(path).read_text())


def prompt(preview_x):
    return previous.PROMPT.replace('an 8-record budget', 'a 7-record budget').replace(
        'ranks 1 to 4', f'ranks 1 to {preview_x}')


def job_id(qid, preview_x):
    return hashlib.sha256(f'{SEED}:{preview_x}:{qid}'.encode()).hexdigest()[:20]


def excluded_questions():
    ids = set()
    sources = {}
    # Conservative: exclude all prior sample-locked questions, even if a prior
    # experiment did not finish every call. Population inventories are not samples.
    for path in sorted((ROOT / 'outputs').glob('*/sample-lock.json')):
        obj = load(path)
        ids.update(obj.get('qids', []))
        sources[str(path)] = sha(path)
    for path in sorted((ROOT / 'outputs').glob('*/protocol.json')):
        root = path.parent
        if root == OUT or not list((root / 'calls').glob('*/started.json')):
            continue
        obj = load(path)
        ids.update(q['qid'] for q in obj.get('questions', []) if isinstance(q, dict) and 'qid' in q)
        sources[str(path)] = sha(path)
        lock = root / 'input-lock.json'
        if lock.exists():
            ids.update(load(lock).get('qids', []))
            sources[str(lock)] = sha(lock)
    return ids, sources


def prepare():
    assert not OUT.exists()
    previous.verify()
    for root in (source.SOURCE, source.ASSETS):
        for name, digest in load(root / 'manifest.json').items():
            assert sha(root / name) == digest
    excluded, exclusion_sources = excluded_questions()
    rows = load(source.SOURCE / 'cases.json')
    def need(row):
        return row['views'][VIEW]['min_prefix_depths']
    selected = [r for r in rows if r['qid'] not in excluded
                and min(need(r).values()) > 1 and sum(need(r).values()) <= BUDGET]
    selected.sort(key=lambda r: hashlib.sha256((SEED + r['qid']).encode()).hexdigest())
    assert selected, 'No unused eligible cases'
    assert max(need(r)['table'] for r in selected) + max(need(r)['image'] for r in selected) > BUDGET
    questions = [{'qid': r['qid'], 'question': r['question']} for r in selected]
    rankings = load(source.SOURCE / 'rankings.json')
    tables = {d['id']: d for d in load(source.CATALOG) if d['library'] == 'table'}
    images = {d['id']: d for d in load(source.ASSETS / 'image-catalog.json')}
    receipts = load(source.ASSETS / 'image-receipts.json')['files']
    pools = {q['qid']: {'table': rankings[q['qid']]['table'][:BUDGET],
                        'image': rankings[q['qid']][VIEW][:BUDGET]} for q in questions}
    jobs = []
    png = {}
    for row in selected:
        for preview_x in (1, 2):
            if min(need(row).values()) <= preview_x:
                continue
            qid = row['qid']
            job = job_id(qid, preview_x)
            workspace = WORK / job
            workspace.mkdir(parents=True, exist_ok=False)
            payload = {'question': row['question'], 'budget_records': BUDGET,
                       'libraries': source.LIBRARIES,
                       'retrieval_description': 'Tables: original-question BM25. Images: CLIP, stably prioritizing entities linked from the top BM25 table; top table may be wrong.',
                       'documents': [], 'images': []}
            for i, did in enumerate(pools[qid]['table'][:preview_x], 1):
                r = tables[did]
                payload['documents'].append({'id': f'T{i:02d}', 'library': 'table', 'rank': i,
                                             'title': r['title'], 'content': ' '.join(r['text'].split()[:120]), 'excerpt': True})
            for i, did in enumerate(pools[qid]['image'][:preview_x], 1):
                if did not in png:
                    r = receipts[did]
                    assert sha(r['path']) == r['sha256']
                    dest = OUT / 'png-images' / (did + '.png')
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with Image.open(r['path']) as im:
                        im = ImageOps.exif_transpose(im)
                        if im.mode not in ('RGB', 'RGBA', 'L', 'LA', 'P', '1', 'I', 'I;16'):
                            im = im.convert('RGB')
                        im.save(dest, format='PNG')
                    png[did] = {'path': str(dest), 'sha256': sha(dest), 'source_sha256': r['sha256']}
                name = f'I{i:02d}.png'
                payload['images'].append({'id': f'I{i:02d}', 'library': 'image', 'rank': i,
                                          'title': images[did]['title'], 'file': name})
                shutil.copy2(png[did]['path'], workspace / name)
            save(workspace / 'input.json', payload)
            save(OUT / 'inputs' / (job + '.json'), payload)
            jobs.append({'qid': qid, 'preview_x': preview_x, 'job_id': job,
                         'workspace_files': {p.name: sha(p) for p in workspace.iterdir()}})
    # Keep the secondary preview arm separate; complete primary calls first.
    jobs.sort(key=lambda j: (j['preview_x'], hashlib.sha256((SEED + j['qid']).encode()).hexdigest()))
    save(OUT / 'selection-audit-only.json', selected)
    save(OUT / 'exclusion-audit.json', {'excluded_qids': sorted(excluded), 'sources': exclusion_sources})
    save(OUT / 'pools.json', pools)
    save(OUT / 'png-receipts.json', png)
    save(OUT / 'estimator-jobs.json', jobs)
    protocol = {'questions': questions, 'model': transport.MODEL, 'budget_records': BUDGET,
                'prompts': {str(x): prompt(x) for x in (1, 2)},
                'selection': 'All previously unused table+image cases with both official support prefix depths >1 and their sum <=7; secondary top2 preview only where both depths >2. No answer-outcome selection. Labels define this stress-test stratum but never reach the model.',
                'budget_rationale': 'At8 a fixed3+5 covers this entire stratum.7 is the smallest shared budget making every selected case support-feasible and creating an actual cross-query allocation tradeoff. Chosen using support ranks before inference; not a population budget comparison.',
                'primary': 'Top1 preview, official all-support prefix coverage. This is a proxy for evidence availability, not answer accuracy or proof of true necessity of every annotated support.',
                'secondary': 'Top2 preview on eligible subset; compare only paired subset, never its aggregate against the full top1 group.',
                'fixed_comparators': {'fixed_2_5': {'table': 2, 'image': 5}, 'fixed_3_4': {'table': 3, 'image': 4}, 'fixed_4_3': {'table': 4, 'image': 3}},
                'method': 'Previous ordinal exploration allocator unchanged byte-for-byte. Only budget and visible-preview count substituted into previous prompt. Prefix-only frozen queues; no quota-grid search, new retrieval or label promotions.',
                'envelope': 'Previous recorded amendment retained: evidence_ids may contain supplied IDs but never affect allocation; answers must stay empty.',
                'efficiency': 'Not optimized. Usage and wall time recorded descriptively. Exactly one estimator call per question/preview condition.',
                'repeats': 1, 'concurrency': 2, 'call_cap': len(jobs), 'reader_calls': 0,
                'failure': 'Stop on scope/schema/transport failure. Preserve original traces; no answer-driven reruns or prompt repair.',
                'limits': ['New to recorded prior experiments, but not an independent dataset or representative random test.',
                           'Support-label-selected stratum and budget; no population generalization claim.',
                           'No answer-model evaluation in this mechanism test.',
                           'No actual sequential feedback, learned value calibration, or token/cost optimization.'],
                'inputs': {str(p): sha(p) for p in [source.SOURCE / 'manifest.json', source.SOURCE / 'rankings.json',
                           source.ASSETS / 'manifest.json', source.CATALOG, previous.OUT / 'protocol.json',
                           previous.OUT / 'protocol-amendment-envelope.json', DEV]},
                'code': {str(p): sha(p) for p in [Path(__file__).resolve(), Path(policy.__file__),
                         Path(previous.__file__), Path(transport.__file__)]}}
    save(OUT / 'protocol.json', protocol)
    for path in protocol['code']:
        target = OUT / 'code' / Path(path).name
        target.parent.mkdir(exist_ok=True)
        shutil.copy2(path, target)
    save(OUT / 'prepared-manifest.json', {str(p.relative_to(OUT)): sha(p) for p in OUT.rglob('*') if p.is_file()})
    print(json.dumps({'prepared': True, 'questions': len(questions), 'calls': len(jobs),
                      'top2_questions': sum(j['preview_x'] == 2 for j in jobs), 'budget': BUDGET}), flush=True)


def verify():
    protocol = load(OUT / 'protocol.json')
    for name, digest in {**protocol['inputs'], **protocol['code']}.items():
        assert sha(name) == digest, name
    for name, digest in load(OUT / 'prepared-manifest.json').items():
        assert sha(OUT / name) == digest, name
    for j in load(OUT / 'estimator-jobs.json'):
        assert {p.name: sha(p) for p in (WORK / j['job_id']).iterdir()} == j['workspace_files']
    return protocol


def estimate(job):
    result = transport.call(job['job_id'], WORK / job['job_id'], prompt(job['preview_x']), reader=True)['response']
    assert result['answers'] == [] and result['insufficient_evidence'] is True
    assert isinstance(result['uncertainty'], str)
    payload = load(OUT / 'inputs' / (job['job_id'] + '.json'))
    solution = allocate(result, payload, {'table': BUDGET, 'image': BUDGET}, budget=BUDGET)
    save(OUT / 'decisions' / (job['job_id'] + '.json'), dict(job, response=result, allocation=solution))
    print(json.dumps({'decision': job['qid'], 'preview_x': job['preview_x'], 'quotas': solution['quotas']}), flush=True)


def evaluate(protocol):
    pools = load(OUT / 'pools.json')
    gold = {q['qid']: q for q in records(DEV) if q['qid'] in pools}
    def coverage(qid, quotas):
        support = {(s['doc_part'], s['doc_id']) for s in gold[qid]['supporting_context']}
        docs = {(lib, did) for lib, ids in pools[qid].items() for did in ids[:quotas[lib]]}
        return {'all_support': support <= docs, 'support_recall': len(support & docs) / len(support),
                'missing_support': [{'library': lib, 'doc_id': did} for lib, did in sorted(support - docs)]}
    rows = []
    for job in load(OUT / 'estimator-jobs.json'):
        row = load(OUT / 'decisions' / (job['job_id'] + '.json'))
        row['evaluation'] = coverage(job['qid'], row['allocation']['quotas'])
        row['fixed_comparators'] = {name: coverage(job['qid'], quotas) for name, quotas in protocol['fixed_comparators'].items()}
        rows.append(row)
    summary = {'by_preview': {}, 'paired_top1_top2': [], 'answer_calls': 0, 'limits': protocol['limits']}
    for x in (1, 2):
        group = [r for r in rows if r['preview_x'] == x]
        summary['by_preview'][str(x)] = {
            'n': len(group), 'all_support_count': sum(r['evaluation']['all_support'] for r in group),
            'fixed_all_support': {name: sum(r['fixed_comparators'][name]['all_support'] for r in group) for name in protocol['fixed_comparators']},
            'both_queues_explore': sum(sum(v > 0 for v in r['allocation']['exploration_weights'].values()) == 2 for r in group),
            'filler_slots': sum(s['kind'] == 'fixed_budget_filler' for r in group for s in r['allocation']['steps']),
            'quotas': [{'qid': r['qid'], **r['allocation']['quotas']} for r in group]}
    top1 = {r['qid']: r for r in rows if r['preview_x'] == 1}
    for r in rows:
        if r['preview_x'] == 2:
            a = top1[r['qid']]
            summary['paired_top1_top2'].append({'qid': r['qid'], 'top1_quotas': a['allocation']['quotas'],
                'top2_quotas': r['allocation']['quotas'], 'top1_all_support': a['evaluation']['all_support'], 'top2_all_support': r['evaluation']['all_support']})
    calls = [load(OUT / 'calls' / j['job_id'] / 'validated.json') for j in load(OUT / 'estimator-jobs.json')]
    assert len(calls) == protocol['call_cap'] and len({c['session_id'] for c in calls}) == len(calls)
    summary['estimator_calls'] = len(calls)
    summary['mean_estimator_seconds'] = sum(c['wall_seconds'] for c in calls) / len(calls)
    save(OUT / 'evaluation/results.json', rows)
    save(OUT / 'evaluation/summary.json', summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


def run():
    protocol = verify()
    transport.OUT = OUT
    try:
        (OUT / 'status.json').write_text(json.dumps({'phase': 'estimate', 'time': time.time()}) + '\n')
        pairs(load(OUT / 'estimator-jobs.json'), estimate)
        evaluate(protocol)
        (OUT / 'status.json').write_text(json.dumps({'phase': 'completed', 'time': time.time()}) + '\n')
        save(OUT / 'manifest.json', {str(p.relative_to(OUT)): sha(p) for p in OUT.rglob('*') if p.is_file()})
    except Exception as exc:
        (OUT / 'status.json').write_text(json.dumps({'phase': 'stopped', 'error': str(exc), 'time': time.time()}) + '\n')
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['prepare', 'run'])
    globals()[parser.parse_args().command]()
