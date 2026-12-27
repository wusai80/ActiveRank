"""New-question coverage-only extension; frozen existing retrieval/allocator.

Three fresh stages per question, no answer reader, no semantic resampling.
All annotation evaluation happens after committing the inference artifacts.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, '/private/tmp/activerank-need-query-deps')
import mmqa_need_query_pipeline_b8 as pipeline
import mmqa_population_budget_offline as population
from activeprobe.conditional_evidence import validate_conditional_response
from activeprobe.need_query_retrieval import validate_queries, normalize
from activeprobe.need_coverage_fusion import fuse_need_coverage
from activeprobe.cheap_queue_metadata import make_preview, metadata_ledger
from activeprobe.mmqa_conditioned_adapter import archived_preview, fixed_parameters
from activeprobe.mmqa_parameter_contract import PARAMETER_PROMPT, parse_parameters
from activeprobe.conditioned_retrieval_plan import plan_static
from inspect_mmqa_library_structure import records, DEV, FILES

e, c, base, save = pipeline.e, pipeline.conditional, pipeline.base, pipeline.save
OUT = ROOT/'outputs/mmqa-coverage-expansion12-20261120'
WORK = Path('/private/tmp/activerank-mmqa-coverage-expansion12-20261120')
HOLD = Path('/private/tmp/activerank-coverage-expansion12-skill-hold-20261120')
ORIGINAL = ROOT/'outputs/mmqa-allocation-suitability-20261117/rankings.json'
PRIOR = ROOT/'outputs/mmqa-active-fusion-20261119/rankings.json'
CONFIG = ROOT/'configs/mmqa-conditioned-budget-prototype-v2.json'
SEED = 'coverage-new-question-12-v1-20261120'
LOCK = threading.Lock()
ATTEMPTS = 0
RETRIES = 0
STATUS = {}


def bind():
    e.OUT, e.WORK, e.save, e.transport.OUT = OUT, WORK, save, OUT
    e.RANKS = ORIGINAL


def jid(stage, qid):
    return hashlib.sha256((SEED+':'+stage+':'+qid).encode()).hexdigest()[:20]


def progress(qid=None, **values):
    with LOCK:
        if qid is None:
            STATUS.update(values)
        else:
            STATUS['questions'][qid].update(values)
        STATUS.update(updated_unix=time.time(), attempts=ATTEMPTS, empty_tls_retries=RETRIES)
        tmp = OUT/'status.tmp'
        tmp.write_text(json.dumps(STATUS)+'\n')
        tmp.replace(OUT/'status.json')


def table_data(raw):
    t = raw['table']
    return {'id':raw['id'], 'title':raw['title'], 'table_name':t['table_name'],
            'header':[r['column_name'] for r in t['header']],
            'rows':[[cell['text'] for cell in row] for row in t['table_rows']]}


def packet(stage, qid, payload, files):
    job = jid(stage, qid)
    e.packet(job, payload, files)
    save(OUT/'job-index'/f'{job}.json', {'qid':qid, 'stage':stage})
    return job


def prepare():
    bind()
    assert not OUT.exists()
    original = e.load(ORIGINAL)
    prior = set(e.load(PRIOR))
    eligible = {q for q,v in original.items() if 'text' in v and 'image_clip' in v}
    assert len(eligible) == 84 and len(prior) == 16 and prior <= eligible
    # Grouping uses cached labels ONLY as a sample-overlap control, never ranking.
    groupfile = ROOT/'outputs/mmqa-population-budget-offline-20261119/group-folds-audit.json'
    groups = {r['qid']:r['group'] for r in e.load(groupfile)}
    oldgroups = {groups[q] for q in prior}
    pool = eligible-prior
    bygroup = defaultdict(list)
    for qid in pool:
        if groups[qid] not in oldgroups:
            bygroup[groups[qid]].append(qid)
    key = lambda value: hashlib.sha256((SEED+':'+value).encode()).hexdigest()
    chosen = [min(bygroup[g], key=key) for g in sorted(bygroup, key=key)[:12]]
    assert len(chosen) == 12
    # Commit selection before loading this cohort's questions or support depths.
    save(OUT/'sample-lock.json', {'qids':chosen, 'prior16':sorted(prior),
        'population84':sorted(eligible), 'remaining68':sorted(pool),
        'eligible_group_disjoint_pool':sum(map(len,bygroup.values())),
        'selection':'Deterministic hash of groups, one hash-selected question per group; exclude original16 and their connected support/background-table groups. No filtering by coverage or difficulty.',
        'not_pristine_holdout':True, 'seed':SEED})
    qs = {q['qid']:q for q in records(DEV) if q['qid'] in chosen}
    tableids = {q['metadata']['table_id'] for q in qs.values()}
    tables = {t['id']:table_data(t) for t in records(FILES['table']) if t['id'] in tableids}
    common = {q:tables[qs[q]['metadata']['table_id']] for q in chosen}
    save(OUT/'common-tables.json', common)
    jobs = []
    for qid in chosen:
        data, files, ids = e.evidence(qid, {'text':2,'image':2})
        data.update(question=qs[qid]['question'], reader_candidate_budget=8,
                    common_table_is_fixed_background=True,
                    observed_candidate_depths={'text':2,'image':2},
                    statistical_reference={'available':False,'reason':'No calibrated prior supplied.'})
        data['documents'].append(base.table_record(common[qid]))
        base.check_table(data, common[qid])
        job = packet('needs', qid, data, files)
        jobs.append({'qid':qid, 'job_id':job, 'original_preview_ids':ids})
    save(OUT/'initial-jobs.json', jobs)
    # Freeze all local implementation dependencies without modifying old runs.
    code = [Path(__file__), CONFIG, ROOT/'configs/mmqa-active-fusion.json']
    code += list((ROOT/'activeprobe').glob('*.py')) + list((ROOT/'scripts').glob('*.py'))
    code += list((ROOT/'skills/evidence-needs-planning/references').glob('*.md'))
    inputs = [ORIGINAL, PRIOR, groupfile, DEV, FILES['table'], e.CATALOG,
              e.ASSETS/'image-catalog.json', e.ASSETS/'image-receipts.json',
              e.ASSETS/'image-embeddings.json', pipeline.retrieval.WEIGHTS]
    protocol = {
        'questions':[{'qid':q,'question':qs[q]['question']} for q in chosen],
        'model':e.transport.MODEL, 'max_tasks':36, 'max_attempts':39, 'concurrency':2,
        'needs_prompt':c.prompt()+'\nNo statistical prior is available. Do not invent tail probabilities. This stage supplies requirements/interpretations to query generation; its quota proposal is not used by the final allocator.\n',
        'query_prompt':pipeline.QUERY_PROMPT,
        'parameter_prompt':PARAMETER_PROMPT+'\nSeparate final reader contract:\n'+e.READER,
        'comparison':'Original-query4+4 retrieval reference; need-query4+4; default head versus LLM-conditioned head sharing a fresh semantic state and identical rewritten queues.',
        'algorithm':'Unchanged BM25/CLIP; need-coverage fusion top30 constant60; corrected static planner; equal-weight untrained head. Initial2+2, cap8, native C01 outside cap; no dynamic updates or exhaustive runtime quota search.',
        'cost':'No final reader. Original2+2 rewrite preview is planning overhead, separately counted from rewritten raw prefix cap8. Cheap native metadata outside raw cap; tokens separately reported.',
        'failure':'No case replacement, semantic retry, query repair, or parameter repair. Each failed stage prevents dependent stages for that question. Preserve assigned denominator. Exact empty pre-TLS retries only, max1/job and3 global.',
        'metrics':'Complete annotated-support coverage; per-source/support-record recall; B8 prefix-feasible fraction with initial2+2 floor. No QA or semantic-sufficiency claim. Labels read for cohort evaluation only after inference lock.',
        'scope':'12 additional questions for this method; dev data may have prior exposure under other methods. Selected group-disjoint from original16, not an independent test set.',
        'skill_isolation':{'installed':str(c.INSTALLED),'hold':str(HOLD),'hashes':c.tree(c.INSTALLED)},
        'inputs':{str(p):e.sha(p) for p in inputs},
        'code':{str(p):e.sha(p) for p in set(code)}}
    save(OUT/'protocol.json', protocol)
    save(OUT/'prepared-manifest.json', c.tree(OUT))
    print(json.dumps({'prepared':12,'max_calls':36,'reader_calls':0,'sample':chosen}), flush=True)


def verify():
    p = e.load(OUT/'protocol.json')
    for section in ('inputs','code'):
        for filename,digest in p[section].items():
            assert e.sha(filename) == digest, filename
    for filename,digest in e.load(OUT/'prepared-manifest.json').items():
        assert e.sha(OUT/filename) == digest, filename
    return p


def call(job, prompt):
    global ATTEMPTS, RETRIES
    def once():
        global ATTEMPTS
        with LOCK:
            assert ATTEMPTS < 39
            ATTEMPTS += 1
        e.verify_workspace(job)
        result = e.transport.call(job, WORK/job, prompt, True)
        e.verify_workspace(job)
        pipeline.audit_trace(OUT, WORK, job, prompt)
        return result['response']
    try:
        return once()
    except Exception:
        folder = OUT/'calls'/job
        with LOCK:
            target = OUT/'failed-attempts'/job
            allowed = (RETRIES < 3 and not target.exists() and (folder/'failed.json').exists()
                and (folder/'stdout.jsonl').read_bytes() == b''
                and (folder/'stderr.txt').read_text().strip() == base.TLS_ERROR)
            if allowed:
                hashes = c.tree(folder)
                target.parent.mkdir(parents=True, exist_ok=True)
                folder.rename(target)
                RETRIES += 1
                save(OUT/'retry-receipts'/f'{job}.json', {'reason':'Exact empty pre-TLS', 'hashes':hashes})
        if allowed:
            return once()
        raise


def failed(qid, stage, exc):
    save(OUT/'failures'/f'{qid}-{stage}.json', {'qid':qid,'stage':stage,
        'error_type':type(exc).__name__,'error':str(exc)})
    progress(qid, phase='failed', failed_stage=stage)
    print(json.dumps({'failed':qid,'stage':stage,'error':str(exc)}), flush=True)


def needs_queries(q, p):
    qid = q['qid']; stage = 'needs'
    try:
        progress(qid, phase=stage)
        job = jid(stage,qid); data = e.load(WORK/job/'input.json')
        response = call(job,p['needs_prompt'])
        validation = validate_conditional_response(response,data)
        save(OUT/'needs'/f'{qid}.json', {'response':response,'validation':validation})
        stage = 'queries'; progress(qid, phase=stage)
        querydata = {k:data[k] for k in ('question','documents','images')}
        querydata['frozen_requirements'] = response['requirements']
        querydata['tentative_interpretations'] = [{k:h[k] for k in ('id','interpretation','anchor_ids','conditions')}
                                                for h in response['hypotheses']]
        _, files, _ = e.evidence(qid, {'text':2,'image':2})
        job = packet(stage,qid,querydata,files)
        result = call(job,p['query_prompt'])
        validation = validate_queries(result,querydata)
        save(OUT/'queries'/f'{qid}.json', {'response':result,'validation':validation})
        progress(qid, phase='queries_complete')
        print(json.dumps({'queries_complete':qid}), flush=True)
    except Exception as exc:
        failed(qid,stage,exc)


def rank(p):
    original = e.load(ORIGINAL)
    index = pipeline.BM25([d for d in e.load(e.CATALOG) if d['library']=='text'])
    qs = {q['qid']:e.load(OUT/'queries'/f"{q['qid']}.json")['response']['queries']
          for q in p['questions'] if (OUT/'queries'/f"{q['qid']}.json").exists()}
    image_queries = {}
    for queries in qs.values():
        for row in queries['image']:
            k = normalize(row['query'])
            image_queries.setdefault(k, {'qid':jid('clip',k),'question':row['query']})
    image_orders, truncations = pipeline.retrieval.image_orders(list(image_queries.values())) if image_queries else ({},[])
    save(OUT/'clip-tokenization.json', {'queries':len(image_queries),'truncations':truncations})
    assert not truncations, 'Query exceeds frozen CLIP token limit'
    rankings, traces, affinities = {}, {}, {}
    for qid, queries in qs.items():
        requirements = e.load(OUT/'needs'/f'{qid}.json')['response']['requirements']
        rankings[qid], traces[qid], affinities[qid] = {}, {}, {}
        for source,key in [('text','text'),('image','image_clip')]:
            rows = []
            for query in queries[source]:
                if source == 'text':
                    scores = index.scores(query['query'])
                    order = sorted(index.ids,key=lambda d:(-scores.get(d,0),d))
                else:
                    order = image_orders[image_queries[normalize(query['query'])]['qid']]
                rows.append(dict(query,ranking=order))
            order, audit = fuse_need_coverage(rows,original[qid][key],[r['id'] for r in requirements])
            traces[qid][source] = rows
            audit['queries'] = [{k:v for k,v in row.items() if k!='ranking'} for row in audit['queries']]
            rankings[qid][key], affinities[qid][source] = order,audit
    save(OUT/'rankings.json',rankings)
    save(OUT/'retrieval-traces.json',traces)
    save(OUT/'affinity-traces-no-labels.json',affinities)
    save(OUT/'retrieval-lock.json',{name:e.sha(OUT/name) for name in
        ('rankings.json','retrieval-traces.json','affinity-traces-no-labels.json')})
    return rankings,affinities


def parameters(q,p,rankings,affinities):
    qid = q['qid']
    if qid not in rankings:
        return
    stage = 'parameters'
    try:
        progress(qid,phase=stage)
        needs = e.load(OUT/'needs'/f'{qid}.json')['response']['requirements']
        data,files,ids = e.evidence(qid,{'text':2,'image':2})
        table = e.load(OUT/'common-tables.json')[qid]
        data['documents'].append(base.table_record(table)); base.check_table(data,table)
        order = {'text':rankings[qid]['text'],'image':rankings[qid]['image_clip']}
        catalogs = {'text':{d['id']:d for d in e.load(e.CATALOG) if d['library']=='text'},
                    'image':{d['id']:d for d in e.load(e.ASSETS/'image-catalog.json')}}
        preview = make_preview(order,catalogs,{'text':2,'image':2},8,q['question'],table)
        queries = e.load(OUT/'queries'/f'{qid}.json')['response']['queries']
        data.update(question=q['question'],frozen_requirements=needs,
            observed_prefix_depths={'text':2,'image':2},total_candidate_budget=8,
            queue_lengths={s:len(v) for s,v in order.items()},cheap_metadata_preview=preview,
            search_queries={s:[{k:r[k] for k in ('query','need_ids')} for r in rows] for s,rows in queries.items()},
            budget_ledgers={'raw_evidence':{'limit':8,'consumed':4,'remaining':4},
                            'routing_metadata':metadata_ledger(preview)})
        job = packet(stage,qid,data,files)
        response = call(job,p['parameter_prompt'])
        features = archived_preview(data,rankings[qid],affinities[qid])
        state, params = parse_parameters(data,response,features,e.load(CONFIG))
        save(OUT/'parameters'/f'{qid}.json',{'job_id':job,'response':response,'state':state,'preview':features})
        stage = 'planning'; plans = {}
        for arm,values in [('fixed',fixed_parameters(state)),('llm_parameters',params)]:
            plan = plan_static(state,values,features,e.load(CONFIG))
            plans[arm] = {'parameters':values,'plan':plan}
            # Review is a recorded failure to allocate, never an automatic quota repair.
            if plan['action'] != 'review':
                quota = plan['quotas']
                assert sum(quota.values()) <= 8 and all(k >= 2 for k in quota.values())
                plans[arm]['selected_ids'] = order['text'][:quota['text']]+order['image'][:quota['image']]
        save(OUT/'allocations'/f'{qid}.json', {'qid':qid,'plans':plans,'refreshed_preview_ids':ids,
            'metadata_ledger':metadata_ledger(preview)})
        progress(qid,phase='allocated')
        print(json.dumps({'allocated':qid,'quotas':{a:r['plan'].get('quotas') for a,r in plans.items()}}),flush=True)
    except Exception as exc:
        failed(qid,stage,exc)


def coverage(q, ranking, quota, budget=8):
    supports = {s:{r['doc_id'] for r in q['supporting_context'] if r['doc_part']==s} for s in ('text','image')}
    assert all(supports.values())
    orders = {'text':ranking['text'],'image':ranking['image_clip']}
    depths = {}
    for s,order in orders.items():
        pos = {d:i+1 for i,d in enumerate(order)}
        depths[s] = max(pos[d] for d in supports[s]) if supports[s] <= pos.keys() else None
    present = all(d is not None for d in depths.values())
    min_budget = sum(max(2,d) for d in depths.values()) if present else None
    selected = {s:set(orders[s][:quota[s]]) for s in supports} if quota is not None else None
    source_covered = {s:supports[s] <= selected[s] for s in supports} if selected else None
    return {'support_depths':depths,'minimum_budget_with_initial2_each':min_budget,
            'annotation_feasible':present and min_budget <= budget,
            'covered':all(source_covered.values()) if source_covered else None,
            'source_covered':source_covered,
            'support_recall':sum(len(supports[s]&selected[s]) for s in supports)/sum(map(len,supports.values())) if selected else None}


def summarize(rows):
    allocated = [r for r in rows if r['covered'] is not None]
    feasible = [r for r in rows if r['annotation_feasible']]
    return {'n':len(rows),'allocated':len(allocated),'covered':sum(r['covered'] is True for r in rows),
        'coverage_all_assigned':sum(r['covered'] is True for r in rows)/len(rows) if rows else None,
        'coverage_completed':sum(r['covered'] is True for r in allocated)/len(allocated) if allocated else None,
        'feasible':len(feasible),'feasible_covered':sum(r['covered'] is True for r in feasible),
        'feasible_allocated':sum(r['covered'] is not None for r in feasible),
        'missed_feasible_completed':sum(r['covered'] is False for r in feasible),
        'mean_support_recall_completed':sum(r['support_recall'] for r in allocated)/len(allocated) if allocated else None,
        'source_covered':{s:sum(r['source_covered'][s] for r in allocated) for s in ('text','image')}}


def evaluate(p):
    save(OUT/'inference-lock.json',c.tree(OUT))
    qs = {q['qid']:q for q in records(DEV)}
    original, new = e.load(ORIGINAL), e.load(OUT/'rankings.json')
    lock = e.load(OUT/'sample-lock.json')
    broad = []
    for qid in lock['population84']:
        for b in (6,8):
            broad.append({'qid':qid,'budget':b,'in_original16':qid in lock['prior16'],
                **coverage(qs[qid],original[qid],{'text':b//2,'image':b//2},b)})
    broad_summary = {subset:{str(b):summarize([r for r in broad if r['budget']==b and
        (subset=='all84' or r['in_original16']==(subset=='prior16'))]) for b in (6,8)}
        for subset in ('all84','prior16','remaining68')}
    save(OUT/'population-original-rankings-audit-only.json',broad)
    save(OUT/'population-summary.json',broad_summary)
    rows = []
    for q in p['questions']:
        qid = q['qid']
        rows.append({'qid':qid,'arm':'original_uniform_4_4',**coverage(qs[qid],original[qid],{'text':4,'image':4})})
        if qid not in new:
            for arm in ('need_uniform_4_4','fixed','llm_parameters'):
                rows.append({'qid':qid,'arm':arm,'ranking_failed':True,'covered':None,'annotation_feasible':None,
                    'source_covered':None,'support_recall':None})
            continue
        rows.append({'qid':qid,'arm':'need_uniform_4_4',**coverage(qs[qid],new[qid],{'text':4,'image':4})})
        path = OUT/'allocations'/f'{qid}.json'
        plans = e.load(path)['plans'] if path.exists() else {}
        for arm in ('fixed','llm_parameters'):
            r = plans.get(arm,{}); plan = r.get('plan',{})
            quota = plan.get('quotas') if plan.get('action')!='review' else None
            if quota is not None:
                expected = new[qid]['text'][:quota['text']]+new[qid]['image_clip'][:quota['image']]
                assert r['selected_ids']==expected and len(expected)==sum(quota.values())
            rows.append({'qid':qid,'arm':arm,'quotas':quota,**coverage(qs[qid],new[qid],quota)})
    arms = {arm:summarize([r for r in rows if r['arm']==arm]) for arm in
            ('original_uniform_4_4','need_uniform_4_4','fixed','llm_parameters')}
    paired = []
    for q in p['questions']:
        rr = {r['arm']:r for r in rows if r['qid']==q['qid']}
        a,b = rr['fixed'],rr['llm_parameters']
        valid = a['covered'] is not None and b['covered'] is not None
        paired.append({'qid':q['qid'],'comparable':valid,
            'quota_change':a.get('quotas')!=b.get('quotas') if valid else None,
            'gain':valid and b['covered'] and not a['covered'],
            'loss':valid and a['covered'] and not b['covered']})
    usage = Counter(); sessions = set(); calls = []
    for f in sorted((OUT/'calls').glob('*/validated.json')):
        job = f.parent.name; idx = e.load(OUT/'job-index'/f'{job}.json')
        prompt = p[{'needs':'needs_prompt','queries':'query_prompt','parameters':'parameter_prompt'}[idx['stage']]]
        session = pipeline.audit_trace(OUT,WORK,job,prompt)
        assert session not in sessions; sessions.add(session)
        e.verify_workspace(job)
        receipt = e.load(f); usage.update(receipt.get('usage') or {})
        calls.append(dict(idx,job_id=job,usage=receipt.get('usage')))
    summary = {'arms':arms,'paired_comparable':sum(r['comparable'] for r in paired),
        'paired_quota_changes':sum(r['quota_change'] is True for r in paired),
        'llm_coverage_gains':sum(r['gain'] for r in paired),'llm_coverage_losses':sum(r['loss'] for r in paired),
        'validated_tasks':len(sessions),'started_attempts':ATTEMPTS,'empty_tls_retries':RETRIES,
        'usage':dict(usage),'input_plus_output':usage['inputTokens']+usage['outputTokens'],
        'reader_calls':0,'qa_evaluated':False,'dynamic_feedback_tested':False,
        'failures':[e.load(f) for f in sorted((OUT/'failures').glob('*.json'))],
        'additional_method_questions':12,'original16_not_pooled':True,'independent_holdout_claim':False}
    save(OUT/'evaluation/results.json',rows); save(OUT/'evaluation/paired.json',paired)
    save(OUT/'evaluation/summary.json',summary); save(OUT/'call-accounting.json',calls)
    print(json.dumps(summary),flush=True)


def run():
    bind(); p = verify()
    assert not (OUT/'status.json').exists(), 'No implicit resumption or repeat inference'
    expected = p['skill_isolation']['hashes']
    assert c.tree(c.INSTALLED)==expected and not HOLD.exists()
    STATUS.update(phase='needs_queries',questions={q['qid']:{'phase':'pending'} for q in p['questions']})
    progress()
    shutil.move(str(c.INSTALLED),str(HOLD))
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(lambda q:needs_queries(q,p),p['questions']))
        progress(phase='retrieval')
        rankings, affinities = rank(p)
        e.RANKS = OUT/'rankings.json'
        progress(phase='parameters')
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(lambda q:parameters(q,p,rankings,affinities),p['questions']))
        verify(); progress(phase='evaluation'); evaluate(p); progress(phase='complete')
    finally:
        assert not c.INSTALLED.exists() and c.tree(HOLD)==expected
        shutil.move(str(HOLD),str(c.INSTALLED))
        save(OUT/'skill-restored.json',{'verified':c.tree(c.INSTALLED)==expected})
        save(OUT/'delivery-manifest.json',c.tree(OUT))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command',choices=('prepare','run'))
    args = parser.parse_args()
    prepare() if args.command=='prepare' else run()
