"""Authorized 383 fixed-quota feedback calls; coverage only, no readers.

Uses the frozen reuse audit. Initial semantic states and GME scores are reused;
all final selections are sealed before loading official support annotations.
"""
import argparse
from collections import Counter
from copy import deepcopy
import fcntl
import gzip
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'scripts'), '/private/tmp/activerank-wide-eval-deps-20261124']
import mmqa_aggregate30 as base
from activeprobe.aggregate_once import pack, validate, continue_selection
from activeprobe.aggregate_comparison import prepare_selection

OUT = ROOT/'outputs/mmqa-best400-run-20261203'
AUDIT = ROOT/'outputs/mmqa-best400-reuse-audit-20261203'
REPLAY = ROOT/'outputs/mmqa-image-filters400-20261203'
FRESH = ROOT/'outputs/mmqa-fresh30-run-20261203'
load, sha, save, write = base.load, base.sha, base.save, base.write
METHODS = ['ease', 'equal_fixed_prefix', 'llm_initial_fixed_prefix', 'gme_raw_top30', 'static_jump']


def status(stage, **extra):
    d = dict(stage=stage, updated_unix=time.time(), questions=400,
        completed=len(list((OUT/'terminal').glob('*.json'))),
        valid_model_returns=len(list((OUT/'calls').glob('*/validated.json'))),
        attempts=len(base.old.attempts()),
        archived_transport_failures=len(list((OUT/'transport-failure-archive').glob('*/started.json'))),
        feedback_contract_failures=len(list((OUT/'failures').glob('*.json'))),
        max_model_calls=383, answer_generation_calls=0, **extra)
    p = OUT/'status.next.json'; p.write_text(json.dumps(d, indent=2)+'\n'); p.replace(OUT/'status.json')
    print(json.dumps(d), flush=True)


def install():
    base.OUT = OUT; base.status = status; base.install()


def prepare():
    assert not OUT.exists(); OUT.mkdir()
    lock = load(AUDIT/'audit-lock.json')
    for path, h in lock['input_hashes'].items():
        assert sha(path) == h, path
    assert sha(AUDIT/'audit400.json') == lock['audit_sha256']
    assert sha(AUDIT/'summary.json') == lock['summary_sha256']
    audit = load(AUDIT/'audit400.json'); summary = load(AUDIT/'summary.json')
    assert len(audit) == 400 and summary['new_feedback_calls'] == 383
    fresh = load(FRESH/'protocol.json')
    assert fresh['model'] == base.old.native.MODEL and fresh['effort'] == base.old.native.EFFORT
    assert fresh['aggregation_prompt'] == (ROOT/'prompts/aggregate-fixed-quota-v1.txt').read_text()
    replay = {r['qid']:r for r in load(REPLAY/'selections.json')}
    protocols = {stem:load(ROOT/f'outputs/mmqa-{stem}-run-20261130/protocol.json') for stem in ['old100-common400','validation300']}
    questions = {q['qid']:q for p in protocols.values() for q in p['questions']}
    jobs = []; pins = dict(lock['input_hashes'])
    for row in sorted(audit, key=lambda r:r['combined_index']):
        qid = row['qid']; prior = replay[qid]; q = questions[qid]
        timeline = dict(text=prior['text_timeline'], image=prior['thresholds']['exact_only']['image_timeline'])
        baseline, checkpoint = prepare_selection(timeline, row['quotas'], fresh['config'])
        if row['checkpoint'] is not None:
            assert checkpoint == row['checkpoint']
        else:
            assert all(r['action']=='read' for rs in timeline.values() for r in rs)
            baseline = row['known_selections']['ease']
        job = f"F{row['combined_index']:03}"
        if row['feedback_required']:
            packet = load(AUDIT/'feedback-inputs'/f'{qid}.json')
            pins[str(AUDIT/'feedback-inputs'/f'{qid}.json')] = sha(AUDIT/'feedback-inputs'/f'{qid}.json')
            payload = ROOT/f"outputs/mmqa-{row['cohort']}-gme-20261130/payload"
            source = load(payload/'packets'/f"P{q['index']:03}.json")
            byid = {r['id']:r for r in source['records']}
            files = {}
            for image in packet['input']['images']:
                path = payload/byid[image['id']]['image_path']
                assert sha(path) == packet['image_hashes'][image['file']]
                files[image['file']] = path
            base.old.packet(job, packet['input'], files)
        else:
            assert baseline == row['known_selections']['ease']
        plan = dict(qid=qid, index=row['combined_index'], source_index=q['index'], cohort=row['cohort'],
            question=q['question'], feedback_required=row['feedback_required'], job=job,
            initial_quotas=row['quotas'], checkpoint=row['checkpoint'], timeline=timeline,
            static_jump=baseline, controls={k:v for k,v in row['known_selections'].items() if k!='ease'},
            alias_groups=prior['alias_groups'], initial_receipts=row['initial_receipts'])
        save(OUT/'plans'/f'{qid}.json', plan)
        jobs.append(dict(qid=qid, index=row['combined_index'], job=job, feedback_required=row['feedback_required']))
    assert sum(q['feedback_required'] for q in jobs) == 383
    pins.update({str(f):sha(f) for f in [Path(__file__), Path(base.__file__), Path(base.old.__file__),
        Path(base.old.native.__file__), ROOT/'scripts/mmqa_conditional_acquisition_pilot.py',
        ROOT/'prompts/aggregate-fixed-quota-v1.txt', AUDIT/'audit400.json', AUDIT/'summary.json', FRESH/'protocol.json']})
    for folder in ['plans','inputs','input-locks']:
        pins.update({str(f):sha(f) for f in (OUT/folder).rglob('*') if f.is_file()})
    protocol = dict(questions=jobs, config=fresh['config'], model=fresh['model'], effort=fresh['effort'],
        aggregation_prompt=fresh['aggregation_prompt'], budget=30, horizon=36, methods=METHODS,
        max_model_calls=383, max_attempts=383, max_no_output_transport_retries=0,
        request_start_spacing_seconds=15, concurrency=1, input_hashes=pins,
        authorization='User accepted the audited383-call selection-only plan. Public evidence and frozen initial requirements only. No reader calls.',
        procedure='Exact fresh30 feedback prompt/schema. Reuse initial semantic states; recompute initial quotas offline with exact-only image dedup. Keep quotas fixed after feedback, permit priorities and supported stop.',
        failures='Preserve6 original initial failures and11 initial stops. Invalid feedback retains static jump selection; no repair or semantic retry. Pause after3 consecutive invalid feedbacks. Transport failure pauses without automatic retry.',
        evaluation='After400 selections sealed, score complete annotated support coverage, uniform exact-payload aliases, strictID coverage, macro recall and records. No answer accuracy or reader generation.',
        qualification='Previously inspected development400; disjoint fresh30 reported separately. Initial semantics cached,383 feedback responses newly elicited. Static jump is a free execution ablation, not an extra model call.')
    write(OUT/'protocol.json', protocol); status('prepared')


def run_one(q, protocol):
    target = OUT/'terminal'/f"{q['qid']}.json"
    if target.exists():
        return load(target)
    p = load(OUT/'plans'/f"{q['qid']}.json")
    selected = p['static_jump']; response = None; failure = None
    if q['feedback_required']:
        folder = OUT/'inputs'/q['job']; data = load(folder/'input.json')
        files = {r['file']:folder/r['file'] for r in data['images']}
        receipt = base.invoke(q['job'], data, files, protocol['aggregation_prompt'], protocol)
        try:
            r = receipt['response']
            assert set(r)=={'evidence_summary','requirements','candidate_decisions','stop','selection_reason'}
            fixed = data['fixed_additional_quotas']
            adapted = {k:v for k,v in r.items() if k!='selection_reason'}
            adapted.update(additional_quota={s:0 for s in fixed} if r['stop'] else fixed, allocation_reason=r['selection_reason'])
            response = validate(adapted, data)
            selected = pack(p['timeline'],p['checkpoint']) if response['stop'] else continue_selection(
                p['timeline'],p['checkpoint'],fixed,response['candidate_decisions'],protocol['config'])
        except Exception as exc:
            failure = dict(stage='feedback_contract', error=repr(exc), fallback='static_jump', repaired=False)
            save(OUT/'failures'/f"{q['job']}.json", failure)
    methods = dict(ease=selected, **p['controls'], static_jump=p['static_jump'])
    assert set(methods)==set(METHODS)
    for method in methods.values():
        assert sum(method['paid_counts'].values())<=30
    if response is not None and not response['stop']:
        assert selected['paid_counts']==p['initial_quotas']
    result = dict(**q, methods=methods, failure=failure, feedback_valid=response is not None,
        feedback_stop=response['stop'] if response else None, response=response,
        no_feedback_reason=None if q['feedback_required'] else ('initial_failure' if p['checkpoint'] is None else 'initial_stop'))
    save(target,result); status('question_complete',active_index=q['index']); return result


def seal(protocol):
    rows = [load(OUT/'terminal'/f"{q['qid']}.json") for q in protocol['questions']]
    assert len(rows)==400
    save(OUT/'all-selections.json',rows)
    save(OUT/'selection-lock.json',dict(selections_sha256=sha(OUT/'all-selections.json'),
        terminal_hashes={f.name:sha(f) for f in (OUT/'terminal').glob('*.json')}, protocol_sha256=sha(OUT/'protocol.json')))
    status('all_selections_sealed')


def evaluate(protocol):
    assert sha(OUT/'all-selections.json')==load(OUT/'selection-lock.json')['selections_sha256']
    rows = load(OUT/'all-selections.json'); wanted={r['qid'] for r in rows}
    # First access to official annotations occurs after all selections are sealed.
    with gzip.open(ROOT/'data/mmqa/MMQA_train.jsonl.gz','rt') as f:
        gold={q['qid']:{s:{e['doc_id'] for e in q['supporting_context'] if e['doc_part']==s} for s in ['text','image']}
            for line in f if (q:=json.loads(line))['qid'] in wanted}
    assert len(gold)==400
    results=[]
    for row in rows:
        p=load(OUT/'plans'/f"{row['qid']}.json"); g=gold[row['qid']]; metrics={}
        assert all(g[s] for s in g)
        for method,m in row['methods'].items():
            strict={s:{r['doc_id'] for r in rs if r['id'] in m['details'][s]['read_ids']} for s,rs in p['timeline'].items()}
            uniform={s:{alias for did in ids for alias in p['alias_groups'][s][did]} for s,ids in strict.items()}
            metrics[method]=dict(complete=all(g[s]<=uniform[s] for s in g),strict_complete=all(g[s]<=strict[s] for s in g),
                recall=sum(len(g[s]&uniform[s]) for s in g)/sum(map(len,g.values())),
                selected=sum(m['paid_counts'].values()), source_counts=m['paid_counts'])
        results.append(dict(qid=row['qid'],index=row['index'],cohort=p['cohort'],metrics=metrics))
    def aggregate(group):
        stats={}
        for method in METHODS:
            ms=[r['metrics'][method] for r in group]
            stats[method]=dict(complete=sum(m['complete'] for m in ms),coverage_percent=100*sum(m['complete'] for m in ms)/len(ms),
                strict_complete=sum(m['strict_complete'] for m in ms),macro_recall_percent=100*sum(m['recall'] for m in ms)/len(ms),
                mean_selected=sum(m['selected'] for m in ms)/len(ms))
        pairs={method:dict(wins=sum(r['metrics']['ease']['complete'] and not r['metrics'][method]['complete'] for r in group),
            losses=sum(r['metrics'][method]['complete'] and not r['metrics']['ease']['complete'] for r in group)) for method in METHODS if method!='ease'}
        return dict(questions=len(group),methods=stats,ease_paired=pairs)
    usage=Counter(); seconds=0.
    for f in (OUT/'calls').glob('*/validated.json'):
        d=load(f);usage.update(d['usage']);seconds+=d.get('wall_seconds') or 0
    summary=dict(all400=aggregate(results),cohorts={s:aggregate([r for r in results if r['cohort']==s]) for s in ['old100-common400','validation300']},
        new_feedback_calls=len(base.old.attempts()),valid_feedback_returns=len(list((OUT/'calls').glob('*/validated.json'))),
        archived_transport_failures=len(list((OUT/'transport-failure-archive').glob('*/started.json'))),
        failed_transport_token_usage='Unavailable when no completed usage event was returned; not assumed zero.',
        new_feedback_usage=dict(usage),model_wall_seconds=seconds,
        feedback_stops=sum(r['feedback_stop'] is True for r in rows),feedback_contract_failures=sum(r['failure'] is not None for r in rows),
        original_initial_failures=sum(r['no_feedback_reason']=='initial_failure' for r in rows),original_initial_stops=sum(r['no_feedback_reason']=='initial_stop' for r in rows),
        new_initial_calls=0,new_reader_calls=0,qualification=protocol['qualification'])
    save(OUT/'results400.json',results);save(OUT/'summary.json',summary);status('complete',summary=summary)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','run','evaluate']);parser.add_argument('--limit',type=int)
    args=parser.parse_args();install()
    if args.action=='prepare':prepare();return
    with (OUT/'runner.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            protocol=load(OUT/'protocol.json');base.verify(protocol)
            if args.action=='run':
                consecutive=0
                for q in protocol['questions']:
                    if args.limit is not None and q['index']>args.limit:break
                    r=run_one(q,protocol);consecutive=consecutive+1 if r['failure'] else 0
                    if consecutive>=3:raise RuntimeError('Three consecutive feedback contract failures; audit required')
                if len(list((OUT/'terminal').glob('*.json')))!=400:
                    status('bounded_check_complete');return
                seal(protocol)
            evaluate(protocol)
        except BaseException as exc:
            status('blocked',error=repr(exc));raise


if __name__=='__main__':main()
