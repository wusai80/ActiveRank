"""Read-only cache audit and label-free preparation; never calls a model.

Reuse semantic initial states, but recompute local allocation after exact-only
image filtering, as in fresh30. Do not substitute cached joint-quota feedback
for newly elicited fixed-quota feedback. Reader counts are bounds until then.
"""
import hashlib
import json
import sys
from collections import Counter, defaultdict
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from activeprobe.aggregate_once import pack
from activeprobe.aggregate_comparison import prepare_selection
from activeprobe.need_conditioned_online import plan
from activeprobe.text_read_filter import exact_hash

OUT = ROOT/'outputs/mmqa-best400-reuse-audit-20261203'
FRESH = ROOT/'outputs/mmqa-fresh30-run-20261203'
REPLAY = ROOT/'outputs/mmqa-image-filters400-20261203'
pins = {}


@cache
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read(p):
    p = Path(p)
    pins[str(p)] = sha(p)
    return json.loads(p.read_text())


def write(p, obj):
    p.parent.mkdir(exist_ok=True, parents=True)
    with p.open('x') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write('\n')


def identity(data, images, prompt, model, effort):
    return hashlib.sha256(json.dumps([model, effort, prompt, data, images],
        sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def context(q, raw, table, ids, hashes, aliases=None):
    data = dict(question=q['question'], documents=[], images=[])
    files = {}
    for source, rows in raw.items():
        for r in rows:
            if r['id'] not in ids[source]:
                continue
            d = dict(id=r['id'], library=source, title=r['title'], rank=r['rank'])
            if source == 'text':
                data['documents'].append(dict(d, content=r['content']))
            else:
                name = r['id']+'.png'
                data['images'].append(dict(d, file=name))
                files[name] = hashes[r['doc_id']]
    content = '\n'.join([table['title'], table['table_name'], ' | '.join(table['header'])]
        + [' | '.join(row) for row in table['rows']])
    data['documents'].append(dict(id='C01', library='table', title=table['title'], content=content))
    if aliases is not None:
        data['exact_aliases'] = aliases
    return data, files


def aliases_for(raw, selected, hashes):
    aliases = []
    for source, rows in raw.items():
        groups = defaultdict(list)
        ids = set(selected['details'][source]['read_ids'])
        for r in rows:
            groups[hashes[r['doc_id']] if source == 'image' else exact_hash(r['content'])].append(r)
        for group in groups.values():
            chosen = [r for r in group if r['id'] in ids]
            if chosen:
                aliases.extend(dict(id=r['id'], source=source, title=r['title'], representative=chosen[0]['id'])
                    for r in group if r['id'] not in ids)
    return aliases


def main():
    assert not OUT.exists()
    OUT.mkdir()
    fresh = read(FRESH/'protocol.json')
    cfg = fresh['config']
    assert cfg['image_similarity'] is None
    for name in ['needs_prompt', 'parameter_prompt', 'aggregation_prompt', 'reader_prompt']:
        assert isinstance(fresh[name], str)
    replay = read(REPLAY/'selections.json')
    assert sha(REPLAY/'selections.json') == read(REPLAY/'selection-lock.json')['selections_sha256']
    byqid = {r['qid']: r for r in replay}
    counts = Counter()
    reader_cache = defaultdict(list)
    feedback_cache = defaultdict(list)
    # Only exact current prompts are candidates. Historical answers with another
    # prompt, model, evidence order, or image payload are not reusable.
    requests = sorted((ROOT/'outputs').glob('*/calls/*/request.json'))
    for path in requests:
        req = json.loads(path.read_text())
        counts['archived_requests_scanned'] += 1
        if req.get('model') != fresh['model'] or req.get('effort') != fresh['effort']:
            continue
        prompt = req.get('core_prompt')
        if prompt not in [fresh['reader_prompt'], fresh['aggregation_prompt']]:
            continue
        receipt_path = path.parent/'validated.json'
        if not receipt_path.exists():
            continue
        req = read(path)
        receipt = read(receipt_path)
        assert sha(path.parent/'stdout.jsonl') == receipt['trace_sha256']
        data = json.loads(req['input_text'])
        key = identity(data, req['image_hashes'], prompt, req['model'], req['effort'])
        target = reader_cache if prompt == fresh['reader_prompt'] else feedback_cache
        target[key].append(str(path.parent))
    rows = []
    for stem, offset in [('old100-common400', 0), ('validation300', 100)]:
        run = ROOT/f'outputs/mmqa-{stem}-run-20261130'
        pool = ROOT/f'outputs/mmqa-{stem}-pool-20261130'
        gme = ROOT/f'outputs/mmqa-{stem}-gme-20261130'
        proto = read(run/'protocol.json')
        assert all(proto[k] == fresh[k] for k in ['needs_prompt', 'parameter_prompt', 'model', 'effort'])
        assert {**proto['config'], 'image_similarity': None} == cfg
        assert read(run/'legacy-initial-config.json') == read(FRESH/'legacy-initial-config.json')
        rankings = read(pool/'rankings.json')
        assert sha(pool/'rankings.json') == read(pool/'rankings-lock.json')['rankings_sha256']
        cats = {s: {d['id']: d for d in read(pool/f'{s}-catalog.json')} for s in ['text', 'image']}
        tables = read(run/'common-tables.json')
        enc = read(gme/'remote-results/encoder-summary.json')
        assert enc['protocol_sha256'] == sha(gme/'payload/protocol.json')
        for q in proto['questions']:
            qid = q['qid']
            old = read(run/'terminal'/f'{qid}.json')
            prior = byqid[qid]
            tl = dict(text=prior['text_timeline'], image=prior['thresholds']['exact_only']['image_timeline'])
            ranks = rankings[qid]
            raw = {s: [dict(id=('T' if s == 'text' else 'I')+f'{i:02}', rank=i, doc_id=did,
                title=cats[s][did]['title'], **({'content': cats[s][did]['text']} if s == 'text' else {}), action='read')
                for i, did in enumerate(ranks['text' if s == 'text' else 'image_clip'][:36], 1)] for s in ['text', 'image']}
            assert all([r['doc_id'] for r in raw[s]] == [r['doc_id'] for r in tl[s]] for s in raw)
            gp = read(gme/'payload/packets'/f"P{q['index']:03}.json")
            assert gp['qid'] == qid and gp['question'] == q['question']
            hashes = {r['doc_id']: r['image_sha256'] for r in gp['records'] if r['library'] == 'image'}
            for r in gp['records']:
                if r['library'] == 'image':
                    assert sha(gme/'payload'/r['image_path']) == r['image_sha256']
            call_sources = []
            # Verify actual submitted initial inputs and native image hashes.
            initial_data, initial_images = context(q, raw, tables[qid], dict(text=['T01','T02'], image=['I01','I02']), hashes)
            for suffix, prompt_name in [('N','needs_prompt'), ('P','parameter_prompt')]:
                job = f"W{q['index']:02}{suffix}"
                folder = run/'calls'/job
                cached = run/'cached-calls'/f'{job}.json'
                if cached.exists():
                    reuse = read(cached)
                    folder = Path(reuse['source'])
                    assert sha(folder/'stdout.jsonl') == reuse['source_trace_sha256']
                if not (folder/'validated.json').exists():
                    assert (run/'initial-failures'/f'{qid}.json').exists()
                    continue
                req = read(folder/'request.json'); receipt = read(folder/'validated.json')
                assert req['core_prompt'] == fresh[prompt_name]
                assert req['model'] == fresh['model'] and req['effort'] == fresh['effort']
                assert sha(folder/'stdout.jsonl') == receipt['trace_sha256']
                submitted = json.loads(req['input_text'])
                assert all(submitted[k] == initial_data[k] for k in initial_data)
                assert req['image_hashes'] == initial_images
                assert hashlib.sha256(req['input_text'].encode()).hexdigest() == req['input_sha256']
                assert read(run/'inputs'/job/'input.json') == submitted
                call_sources.append(str(folder)); counts['verified_initial_receipts'] += 1
            need_feedback = False; checkpoint = None; fbidentity = None
            if (run/'initial-failures'/f'{qid}.json').exists():
                counts['preserved_initial_failures'] += 1
                quotas = dict(text=15, image=15)
                tl = raw
                baseline = pack(tl, {s:[r['id'] for r in rs[:15]] for s,rs in tl.items()})
            else:
                a = read(run/'initial'/f'{qid}.json')
                counts['reused_initial_states'] += 1
                allocation = plan(a['state'], a['parameters'], tl, cfg, a['acquisition'], a['priorities'])
                quotas = allocation['paid_counts']
                baseline, checkpoint = prepare_selection(tl, quotas, cfg)
                counts['initial_quota_changed_offline'] += quotas != old['methods']['static_jump']['paid_counts']
                counts['checkpoint_changed_offline'] += checkpoint != old['checkpoint_paid']
                need_feedback = sum(map(len, checkpoint.values())) >= 8
                if not need_feedback:
                    counts['initial_stops_without_feedback'] += 1
                else:
                    data, images = context(q, raw, tables[qid], checkpoint, hashes)
                    fields = ['id','title','rank','scope_match','question_match','cross_source_match']
                    remaining = {s:[{k:r[k] for k in fields if k in r} for r in rs if r['action']=='read' and r['id'] not in checkpoint[s]] for s,rs in tl.items()}
                    fixed = {s:quotas[s]-len(checkpoint[s]) for s in checkpoint}
                    data.update(initial_requirements=a['state']['requirements'], remaining_metadata=remaining,
                        total_paid_budget=30, already_paid_counts={s:len(checkpoint[s]) for s in checkpoint},
                        remaining_budget=sum(fixed.values()), fixed_additional_quotas=fixed,
                        original_total_quotas=quotas, metadata_horizon=36, common_table_is_fixed_background=True)
                    fbidentity = identity(data, images, fresh['aggregation_prompt'], fresh['model'], fresh['effort'])
                    write(OUT/'feedback-inputs'/f'{qid}.json', dict(input=data, image_hashes=images, identity=fbidentity))
                    counts['feedback_required'] += 1
                    counts['feedback_exact_cache_hits'] += bool(feedback_cache.get(fbidentity))
            eligible = {s:[r['id'] for r in rs if r['action']=='read'] for s,rs in tl.items()}
            controls = dict(equal_fixed_prefix=pack(tl,{s:ids[:15] for s,ids in eligible.items()}),
                llm_initial_fixed_prefix=pack(tl,{s:ids[:quotas[s]] for s,ids in eligible.items()}))
            scorepath = gme/'remote-results/terminal'/f"P{q['index']:03}.json"
            assert sha(scorepath) == enc['terminal_hashes'][scorepath.name]
            scores = read(scorepath)
            assert scores['qid'] == qid
            assert {(r['id'],r['doc_id'],r['library']) for r in scores['scores']} == {(r['id'],r['doc_id'],s) for s,rs in raw.items() for r in rs}
            chosen = sorted(scores['scores'],key=lambda r:(-r['score'],r['id']))[:30]
            controls['gme_raw_top30'] = pack(raw,{s:[r['id'] for r in chosen if r['library']==s] for s in raw})
            counts['gme_score_sets_reusable'] += 1
            if not need_feedback:
                controls['ease'] = baseline
            identities = {}; hits = {}
            for method, selected in controls.items():
                ids = {s:selected['details'][s]['read_ids'] for s in raw}
                data, images = context(q,raw,tables[qid],ids,hashes,aliases_for(raw,selected,hashes))
                key = identity(data,images,fresh['reader_prompt'],fresh['model'],fresh['effort'])
                identities[method] = key; hits[method] = reader_cache.get(key,[])
            known = set(identities.values())
            counts['known_reader_arms'] += len(identities)
            counts['known_unique_reader_contexts'] += len(known)
            counts['known_reader_context_reuses_within_batch'] += len(identities)-len(known)
            counts['known_unique_reader_cache_hits'] += sum(bool(reader_cache.get(k)) for k in known)
            rows.append(dict(qid=qid, combined_index=offset+q['index'], cohort=stem,
                initial_receipts=call_sources, quotas=quotas, checkpoint=checkpoint,
                feedback_required=need_feedback, feedback_identity=fbidentity,
                feedback_cache=feedback_cache.get(fbidentity,[]),
                known_selections=controls, reader_identities=identities, reader_cache_hits=hits))
            if len(rows)%100==0:
                print(json.dumps(dict(audited=len(rows),counts=dict(counts))),flush=True)
    assert len(rows)==400 and len({r['qid'] for r in rows})==400
    fresh_ids={q['qid'] for q in fresh['questions']}
    assert not fresh_ids & {r['qid'] for r in rows}
    needed_feedback=counts['feedback_required']-counts['feedback_exact_cache_hits']
    reader_min=counts['known_unique_reader_contexts']-counts['known_unique_reader_cache_hits']
    reader_max=reader_min+counts['feedback_required']
    summary=dict(questions=400,budget=30,horizon=36,new_llm_calls=0,counts=dict(counts),
        new_feedback_calls=needed_feedback,new_reader_calls_lower_bound=reader_min,
        new_reader_calls_upper_bound=reader_max,total_new_calls_lower_bound=needed_feedback+reader_min,
        total_new_calls_upper_bound=needed_feedback+reader_max,
        interpretation='Selection phase reuses initial semantics and computes new source quotas offline with exact-only image filtering, matching fresh30. This differs from the earlier cached ablation holding old quotas fixed. Fixed-quota feedback must be freshly elicited whenever no exact request cache matches. Reader EASE contexts remain unknown until feedback.',
        qualifications=['Development400; fresh30 remains separate. No gold/reference answers loaded.',
            'Six prior initial failures retained rather than repaired or re-queried.',
            'Known reader bounds include exact same-context sharing across methods; EASE may add at most one novel context per feedback query.',
            'Audit only. No inference dispatch, manuscript edits, or change to frozen historical results.'])
    pins[str(Path(__file__))]=sha(Path(__file__))
    for f in (ROOT/'activeprobe').glob('*.py'):pins[str(f)]=sha(f)
    write(OUT/'audit400.json', rows)
    write(OUT/'summary.json', summary)
    write(OUT/'audit-lock.json',dict(input_hashes=pins,audit_sha256=sha(OUT/'audit400.json'),summary_sha256=sha(OUT/'summary.json')))
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
