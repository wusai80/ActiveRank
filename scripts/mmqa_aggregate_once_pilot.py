"""Eight fixed-hash exposed cases, one fresh GPT feedback each, no training.

Keep all earlier experiments immutable. Freeze all input packets before calls;
load annotation labels only after all three-arm terminal plans are sealed.
"""
import argparse
from collections import Counter
import fcntl
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'scripts'))
from PIL import Image, ImageOps
from activeprobe.aggregate_once import checkpoint, pack, validate, continue_selection
from activeprobe.metadata_jump_probe import select
import mmqa_gpt_native_transport as native

OUT = ROOT/'outputs/mmqa-aggregate-once8-20261126'
PRIOR = ROOT/'outputs/mmqa-confirmation37-run-20261125'
POOL = ROOT/'outputs/mmqa-confirmation37-preparation-20261125'
PROMPT = ROOT/'prompts/aggregate-once-v1.txt'
load = lambda p: json.loads(Path(p).read_text())
sha, write = native.sha, native.write


def status(stage, **extra):
    p = OUT/'status.next.json'
    p.write_text(json.dumps(dict(status=stage, updated_unix=time.time(),
        completed=len(list((OUT/'terminal').glob('*.json'))), assigned=8,
        completed_model_returns=len(list((OUT/'calls').glob('*/validated.json'))), **extra), indent=2)+'\n')
    p.replace(OUT/'status.json')


def prepare():
    assert not OUT.exists()
    proto = load(PRIOR/'protocol.json'); qs = []
    for q in proto['questions']:
        terminal = load(PRIOR/'terminal'/f"{q['qid']}.json")
        if sum(terminal['methods']['static']['paid_counts'].values()) == 30 and (PRIOR/'timelines'/f"{q['qid']}.json").exists():
            qs.append(q)
    qs.sort(key=lambda q: hashlib.sha256(('aggregate-once-v1:'+q['qid']).encode()).hexdigest())
    eligible = len(qs); qs = qs[:8]; assert len(qs) == 8
    OUT.mkdir()
    cats = {s: {r['id']: r for r in load(POOL/f'{s}-catalog.json')} for s in ('text', 'image')}
    receipts = load(POOL/'image-receipts.json')['files']
    tables = load(PRIOR/'common-tables.json'); plans = []; pins = set()
    for q in qs:
        qid = q['qid']; job = f"A{q['index']:02d}"; folder = OUT/'inputs'/job
        folder.mkdir(parents=True)
        paths = [PRIOR/sub/f'{qid}.json' for sub in ('initial', 'terminal', 'timelines')]
        pins.update(paths)
        initial, terminal, timelines = map(load, paths)
        quotas = terminal['methods']['static']['paid_counts']
        baseline = select(timelines, quotas, proto['config'])
        cp = checkpoint(timelines, quotas, proto['config'])
        base = pack(timelines, {s: baseline[s]['read_ids'] for s in cp})
        replay = continue_selection(timelines, cp, {s: quotas[s]-len(cp[s]) for s in cp}, [], proto['config'])
        assert base == replay
        documents = []; images = []
        for s, rows in timelines.items():
            for r in rows:
                if r['id'] not in cp[s]: continue
                common = dict(id=r['id'], library=s, title=r['title'], rank=r['rank'])
                if s == 'text': documents.append(dict(common, content=cats[s][r['doc_id']]['text']))
                else:
                    receipt = receipts[r['doc_id']]; source = Path(receipt['path'])
                    assert sha(source) == receipt['sha256']; pins.add(source)
                    name = r['id']+'.png'
                    with Image.open(source) as im:
                        rgba = ImageOps.exif_transpose(im).convert('RGBA')
                        Image.alpha_composite(Image.new('RGBA', rgba.size, 'white'), rgba).convert('RGB').save(folder/name)
                    images.append(dict(common, file=name))
        t = tables[qid]
        content = '\n'.join([t['title'], t['table_name'], ' | '.join(t['header'])] + [' | '.join(row) for row in t['rows']])
        documents.append(dict(id='C01', library='table', title=t['title'], content=content))
        fields = ('id', 'title', 'rank', 'scope_match', 'question_match', 'cross_source_match')
        remaining = {s: [{k: r[k] for k in fields if k in r} for r in rows
                         if r['action'] == 'read' and r['id'] not in cp[s]] for s, rows in timelines.items()}
        data = dict(question=q['question'], documents=documents, images=images,
                    initial_requirements=initial['state']['requirements'], remaining_metadata=remaining,
                    total_paid_budget=30, already_paid_counts={s: len(cp[s]) for s in cp},
                    remaining_budget=22, metadata_horizon=36, common_table_is_fixed_background=True,
                    original_total_quotas=quotas,
                    ledger='All supplied text/image candidates already charged once. Only unread titles/ranks are free metadata. No unseen bodies/pixels exposed.')
        write(folder/'input.json', data)
        write(OUT/'input-locks'/f'{job}.json', {p.name: sha(p) for p in folder.iterdir()})
        plans.append(dict(**q, job=job, checkpoint=cp, baseline=base, timelines=timelines))
    write(OUT/'prepared-plans.json', plans)
    pins.update([Path(__file__), PROMPT, Path(native.__file__),
                 ROOT/'activeprobe/aggregate_once.py', ROOT/'activeprobe/metadata_jump_probe.py',
                 ROOT/'activeprobe/need_conditioned_online.py', PRIOR/'protocol.json',
                 PRIOR/'common-tables.json', POOL/'image-receipts.json',
                 POOL/'text-catalog.json', POOL/'image-catalog.json', OUT/'prepared-plans.json'])
    pins.update((OUT/'inputs').glob('*/*')); pins.update((OUT/'input-locks').glob('*.json'))
    write(OUT/'protocol.json', dict(questions=qs, eligible_full_budget_cases=eligible,
        selection='First8 SHA256(aggregate-once-v1:qid) among newer37 valid-timeline initial plans using30 records. No outcome filtering. All exposed development questions, not held out.',
        model=native.MODEL, effort=native.EFFORT, config=proto['config'],
        total_paid_budget=30, metadata_horizon=36, checkpoint_paid=8,
        max_model_calls=8, request_start_spacing_seconds=90,
        initialization='Reuse same-model archived initial state and frozen filters only. New jump-path evidence is freshly shown in one feedback call; no old dynamic responses reused.',
        methods=['static_jump', 'candidate_only', 'joint_dynamic'],
        candidate_only='Same response candidate priorities applied with original source quotas; ignores stop. Diagnostic ablation, not independently prompted judgments.',
        joint_dynamic='Same candidate priorities plus direct additional source counts or justified stop. Exactly one LLM judgment; remaining reads simulated by selection IDs with no final answer call.',
        selection_policy='Ordinal prioritize/neutral/defer buckets; frozen cheap-cue selector breaks ties. Defer is soft, not deletion. Existing filters unchanged. No training, fitted predictor, new numeric weights or threshold sweep.',
        metric='Official complete support-ID coverage, not answer accuracy. Paid ledger counts checkpoint plus selected continuation. Model actually sees only8 checkpoint candidates; remaining reads are planned allocations.',
        limits=['Extra feedback also adds a rethink pass and larger metadata exposure than archived initialization; not pure causal proof of aggregation.',
                'Only metadata predicts unseen candidate value. Structural validation is not semantic entailment.',
                'Older static skip aggregates are not directly comparable to this full-budget hash subset.'],
        input_hashes={str(p): sha(p) for p in sorted(pins)}))
    status('prepared'); print(json.dumps({'prepared': len(plans), 'indices': [q['index'] for q in qs]}), flush=True)


def verify(proto):
    for p, digest in proto['input_hashes'].items(): assert sha(p) == digest, p


def run():
    lock = (OUT/'runner.lock').open('a'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    proto = load(OUT/'protocol.json'); verify(proto); native.OUT = OUT
    prompt = PROMPT.read_text()
    for plan in load(OUT/'prepared-plans.json'):
        job = plan['job']; target = OUT/'terminal'/f'{job}.json'
        if target.exists(): continue
        folder = OUT/'inputs'/job; data = load(folder/'input.json'); call_dir = OUT/'calls'/job
        if not (call_dir/'started.json').exists():
            starts = list((OUT/'calls').glob('*/started.json')); assert len(starts) < 8
            while True:
                wait = max((load(p)['started_unix'] for p in starts), default=0) + 90 - time.time()
                if wait <= 0: break
                status('spacing_calls', active_job=job, wait_seconds=round(wait)); time.sleep(min(wait, 20))
        status('model_running', active_job=job)
        try:
            if (call_dir/'started.json').exists() and not (call_dir/'validated.json').exists():
                receipt = native.validate_trace(call_dir/'stdout.jsonl', folder, False)
                receipt['wall_seconds'] = None; write(call_dir/'validated.json', receipt)
            else: receipt = native.call(job, folder, prompt, False)
        except Exception as exc:
            status('transport_blocked', active_job=job, error=str(exc))
            raise
        assert load(call_dir/'request.json')['core_prompt'] == prompt
        assert load(OUT/'input-locks'/f'{job}.json') == {p.name: sha(p) for p in folder.iterdir()}
        methods = {'static_jump': plan['baseline']}; failure = None
        try:
            response = validate(receipt['response'], data)
        except Exception as exc:
            failure = dict(stage='feedback_contract', error=type(exc).__name__+': '+str(exc))
            methods.update(candidate_only=plan['baseline'], joint_dynamic=plan['baseline'])
        else:
            cp = plan['checkpoint']; timeline = plan['timelines']; decisions = response['candidate_decisions']
            fixed = {s: plan['baseline']['paid_counts'][s]-len(cp[s]) for s in cp}
            methods['candidate_only'] = continue_selection(timeline, cp, fixed, decisions, proto['config'])
            methods['joint_dynamic'] = continue_selection(timeline, cp, response['additional_quota'], decisions, proto['config'])
            for result in methods.values():
                assert sum(result['paid_counts'].values()) <= 30
                assert all(set(cp[s]) <= set(result['details'][s]['read_ids']) for s in cp)
        write(target, dict(index=plan['index'], qid=plan['qid'], job=job, methods=methods, failure=failure))
        status('running', last_completed=job)
        print(json.dumps(dict(completed=job, contract_failure=failure,
                              paid_counts={m: r['paid_counts'] for m, r in methods.items()})), flush=True)
    evaluate(proto)


def evaluate(proto):
    plans = load(OUT/'prepared-plans.json'); terminals = [OUT/'terminal'/f"{p['job']}.json" for p in plans]
    assert all(p.exists() for p in terminals); verify(proto)
    seal = {str(p.relative_to(OUT)): sha(p) for p in terminals}
    if (OUT/'inference-lock.json').exists(): assert load(OUT/'inference-lock.json') == seal
    else: write(OUT/'inference-lock.json', seal)
    qids = {q['qid'] for q in plans}
    with gzip.open(ROOT/'data/mmqa/MMQA_train.jsonl.gz', 'rt') as f:
        gold = {q['qid']: q['supporting_context'] for line in f if (q := json.loads(line))['qid'] in qids}
    results = []; usage = Counter(); failures = []
    for p in terminals:
        t = load(p); supports = {s: {r['doc_id'] for r in gold[t['qid']] if r['doc_part'] == s} for s in ('text', 'image')}
        outcomes = {}
        for method, selection in t['methods'].items():
            outcomes[method] = dict(covered=all(want <= set(selection['selected_doc_ids'][s]) for s, want in supports.items()),
                                    paid_counts=selection['paid_counts'])
        results.append(dict(index=t['index'], qid=t['qid'], outcomes=outcomes))
        if t['failure']: failures.append(dict(index=t['index'], **t['failure']))
        usage.update(load(OUT/'calls'/t['job']/'validated.json')['usage'])
    summary = dict(questions=8, new_model_calls=8, methods={}, failures=failures, usage=dict(usage),
                   trained_model=False, answer_accuracy_measured=False,
                   limits='Exposed8 full-budget hash-selected cases. One actual multimodal feedback on8 paid records; continuation selected offline. Evidence coverage only; original inputs/terminal plans sealed before gold evaluation.')
    for method in proto['methods']:
        summary['methods'][method] = dict(covered=sum(r['outcomes'][method]['covered'] for r in results),
            paid=sum(sum(r['outcomes'][method]['paid_counts'].values()) for r in results),
            wins_vs_static=[r['index'] for r in results if r['outcomes'][method]['covered'] and not r['outcomes']['static_jump']['covered']],
            losses_vs_static=[r['index'] for r in results if not r['outcomes'][method]['covered'] and r['outcomes']['static_jump']['covered']])
    for name, obj in [('results.json', results), ('summary.json', summary)]:
        if (OUT/name).exists(): assert load(OUT/name) == obj
        else: write(OUT/name, obj)
    status('complete', summary=summary); print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('action', choices=['prepare', 'run'])
    args = parser.parse_args(); prepare() if args.action == 'prepare' else run()
