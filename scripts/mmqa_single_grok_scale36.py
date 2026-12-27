"""Prospective metadata-selected expansion with a shared single-model initial plan.

Frozen three-arm inference; no support labels until every case is terminal.
Transport failures stop dispatch. Model contract failures use declared prefixes.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from functools import cache
import json
from pathlib import Path
import shutil
import sys
import threading
import time
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import mmqa_single_grok_dynamic35 as old
from mmqa_single_grok_rethink2 import RETHINK, reconsideration_payload
from activeprobe.budget_failure_recovery import recover_initial, recover_previous_plan, validate_final_prefix
from activeprobe.observed_budget_loop import commit_batch, validate_observation_update

POOL = ROOT/'outputs/mmqa-scale36-pool-20261122'
OUT = ROOT/'outputs/mmqa-single-grok-scale36-20261122'
WORK = Path('/private/tmp/activerank-single-grok-scale36-20261122')
load, write, sha, tree = old.load, old.write, old.sha, old.tree
app, planner, transport = old.app, old.planner, old.transport
STOP = threading.Event()
IMAGE_LOCK = threading.Lock()
ARMS = ('static', 'rethink', 'dynamic')
INITIAL = {'text': 2, 'image': 2}
REFERENCE = {'text': 6, 'image': 6}


@cache
def resources():
    return (load(OUT/'rankings.json'),
            {s:{r['id']:r for r in load(POOL/(s+'-catalog.json'))} for s in INITIAL},
            load(POOL/'image-receipts.json')['files'], load(OUT/'common-tables.json'))


@cache
def canonical_image(did, path, digest):
    assert sha(path) == digest
    target = OUT/'canonical-images'/(did+'.png')
    with IMAGE_LOCK:
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(path) as im:
                rgba = ImageOps.exif_transpose(im).convert('RGBA')
                Image.alpha_composite(Image.new('RGBA', rgba.size, 'white'), rgba).convert('RGB').save(target)
    return target


def evidence(q, depths):
    ranks, catalogs, receipts, tables = resources()
    data = {'question':q['question'], 'documents':[], 'images':[]}; files = {}; selected = {}
    for source in INITIAL:
        selected[source] = ranks[q['qid']]['image_clip' if source=='image' else source][:depths[source]]
        for rank,did in enumerate(selected[source], 1):
            key = ('T' if source=='text' else 'I') + f'{rank:02d}'
            row = {'id':key, 'library':source, 'title':catalogs[source][did]['title'], 'rank':rank}
            if source=='text':
                row['content'] = catalogs[source][did]['text']; data['documents'].append(row)
            else:
                r = receipts[did]; row['file'] = key+'.png'
                files[row['file']] = canonical_image(did, r['path'], r['sha256']); data['images'].append(row)
    data['documents'].append(old.previous.prior.base.table_record(tables[q['qid']]))
    return data, files, selected


def parameter_payload(q, needs, depths):
    ranks, catalogs, _, tables = resources(); qid = q['qid']
    data, files, selected = evidence(q, depths)
    order = {'text':ranks[qid]['text'], 'image':ranks[qid]['image_clip']}
    preview = app.make_preview(order, catalogs, depths, 12, q['question'], tables[qid], horizon=12)
    data.update(frozen_requirements=deepcopy(needs), observed_prefix_depths=dict(depths),
        total_candidate_budget=12, queue_lengths={s:len(v) for s,v in order.items()},
        cheap_metadata_preview=preview, budget_ledgers={
            'raw_evidence':{'limit':12, 'consumed':sum(depths.values()), 'remaining':12-sum(depths.values())},
            'routing_metadata':app.metadata_ledger(preview)})
    data['native_title_catalog'] = app.binding_catalog(data)
    return data, files, selected


def dynamic_payload(q, a, commit):
    data, files, selected = parameter_payload(q, a['state']['requirements'], commit['after'])
    data.update(previous_observed_state=deepcopy(a['state']), previous_proposed_quotas=deepcopy(a['plan']['quotas']),
        new_observation_ids=[('T' if r['source']=='text' else 'I')+f"{r['rank']:02d}" for r in commit['records']])
    return data, files, selected


def packet(q, key, data, files, prompt):
    index = OUT/'job-index'/(key+'.json'); folder = WORK/key
    if index.exists():
        j = load(index)
        assert load(folder/'input.json') == data and tree(folder) == j['input_hashes'] and j['prompt'] == prompt
        return j
    folder.mkdir(parents=True, exist_ok=False); write(folder/'input.json', data)
    for name,path in files.items(): shutil.copyfile(path, folder/name)
    write(OUT/'inputs'/(key+'.json'), data)
    j = {'job':key, 'qid':q['qid'], 'index':q['index'], 'workspace':str(folder),
         'prompt':prompt, 'input_hashes':tree(folder)}
    write(index,j); return j


def audit_read(j):
    total = None; lines = set()
    for line in (OUT/'calls'/j['job']/'stdout.jsonl').read_text().splitlines():
        e = json.loads(line)
        if e.get('type')!='tool_call' or e.get('subtype')!='completed': continue
        r = e['tool_call'].get('readToolCall',{})
        if r.get('args',{}).get('path','').endswith('input.json'):
            success = r['result']['success']; total = success['totalLines']; span = success['readRange']
            lines.update(range(span['startLine'],span['endLine']+1))
    assert total and set(range(1,total+1)) <= lines, 'Input not fully consumed'
    assert tree(Path(j['workspace'])) == j['input_hashes']


def invoke(q, key, data, files, prompt):
    if STOP.is_set(): return None
    j = packet(q,key,data,files,prompt)
    try:
        result = transport.call(key,Path(j['workspace']),prompt,True)
        audit_read(j)
        return result['response']
    except Exception as exc:
        STOP.set()
        write(OUT/'transport-blocks'/(key+'.json'),{'job':key,'error':str(exc),'pending_are_not_failures':True})
        print(json.dumps({'job':key,'transport_block':str(exc)}),flush=True)
        return None


def parse_allocation(data, response, cfg):
    preview = old.previous.prior.reuse.features(data,data['frozen_requirements'])
    state, parameters = app.parse_parameters_v2(data,response,preview,cfg)
    plan = planner(state,parameters,preview,cfg)
    return {'state':state,'parameters':parameters,'preview':preview,'plan':plan}


def failure(key, exc):
    path = OUT/'failures'/(key+'.json')
    if not path.exists(): write(path,{'job':key,'error_type':type(exc).__name__,'error':str(exc),'repair':False})
    print(json.dumps({'job':key,'contract_failure':str(exc)}),flush=True)


def finish(q,arm,quotas,committed,turns,reason,recovery=None):
    ranks = resources()[0][q['qid']]
    lengths = {'text':len(ranks['text']),'image':len(ranks['image_clip'])}
    quotas = validate_final_prefix(quotas,committed,12,lengths)
    target = OUT/'terminal'/arm/(q['qid']+'.json')
    result = {'qid':q['qid'],'index':q['index'],'arm':arm,'quotas':quotas,'committed_before_final_selection':committed,
        'feedback_calls':turns,'reason':reason,'fallback':recovery,'final_reader_called':False}
    if target.exists(): assert load(target)==result; return
    data,files,selected = evidence(q,quotas)
    folder = OUT/'final-contexts'/arm/q['qid']; folder.mkdir(parents=True,exist_ok=False)
    write(folder/'input.json',data)
    for name,path in files.items(): shutil.copyfile(path,folder/name)
    write(OUT/'final-context-locks'/arm/(q['qid']+'.json'),{'hashes':tree(folder),'selected_ids':selected})
    write(target,result)
    print(json.dumps({'index':q['index'],'arm':arm,'terminal':True,'feedback_calls':turns,'fallback':recovery is not None}),flush=True)


def shared_fallback(q,reason):
    ranks = resources()[0][q['qid']]
    rec = recover_initial(REFERENCE,INITIAL,12,{'text':len(ranks['text']),'image':len(ranks['image_clip'])},reason)
    for arm in ARMS: finish(q,arm,rec['quotas'],INITIAL,0,reason,rec)


def initial(q,p,cfg):
    path = OUT/'initial'/(q['qid']+'.json')
    if path.exists(): return load(path)
    nf = OUT/'needs'/(q['qid']+'.json'); key = f"S{q['index']:02d}N"
    if (OUT/'failures'/(key+'.json')).exists(): shared_fallback(q,'needs_contract_failure'); return None
    if not nf.exists():
        data,files,_ = evidence(q,INITIAL)
        data.update(reader_candidate_budget=8,common_table_is_fixed_background=True,
            observed_candidate_depths=INITIAL,statistical_reference={'available':False,'reason':'No prior supplied to LLM.'})
        response = invoke(q,key,data,files,p['needs_prompt']+old.previous.TRANSPORT)
        if response is None:return None
        try:
            validation = app.validate_conditional_response(response,data)
            write(nf,{'response':response,'validation':validation})
        except Exception as exc:
            failure(key,exc); shared_fallback(q,'needs_contract_failure'); return None
    needs = load(nf)['response']['requirements']
    data,files,_ = parameter_payload(q,needs,INITIAL)
    base = OUT/'base-inputs'/(q['qid']+'.json')
    if base.exists(): assert load(base)==data
    else: write(base,data)
    key = f"S{q['index']:02d}P"
    if (OUT/'failures'/(key+'.json')).exists(): shared_fallback(q,'initial_parameters_contract_failure'); return None
    response = invoke(q,key,data,files,p['parameter_prompt']+old.previous.TRANSPORT)
    if response is None:return None
    try:
        a = parse_allocation(data,response,cfg)
        if a['plan']['action']=='review':
            write(OUT/'reviews'/(key+'.json'),a); shared_fallback(q,'initial_review'); return None
        validate_final_prefix(a['plan']['quotas'],INITIAL,12,a['state']['queue_lengths'])
        write(path,a); return a
    except Exception as exc:
        failure(key,exc); shared_fallback(q,'initial_parameters_contract_failure'); return None


def dynamic(q,p,cfg,a):
    terminal = OUT/'terminal/dynamic'/(q['qid']+'.json')
    if terminal.exists():return load(terminal)
    for turn in range(1,5):
        commit = commit_batch(a['state'],a['plan'],2)
        if commit['action']=='stop':
            finish(q,'dynamic',commit['after'],commit['after'],turn-1,'actual_sufficiency_stop'); break
        assert commit['action']=='commit', 'Only valid continuing plans may reach execution'
        if not commit['requires_model_update']:
            finish(q,'dynamic',commit['after'],commit['after'],turn-1,'cap_final_batch_selected'); break
        assert turn<=3
        key = f"S{q['index']:02d}D{turn}"; done = OUT/'updates'/(key+'.json')
        if done.exists():
            a = load(done)['allocation']; continue
        data,files,_ = dynamic_payload(q,a,commit)
        response = invoke(q,key,data,files,p['dynamic_prompt'])
        if response is None:return None
        try:
            updated = parse_allocation(data,response,cfg)
            transition = validate_observation_update(a['state'],updated['state'],commit)
            assert set(transition['new_evidence_ids']) == set(data['new_observation_ids'])
            if updated['plan']['action']=='review':
                write(OUT/'reviews'/(key+'.json'),updated)
                rec = recover_previous_plan(a['state'],a['plan'],commit['after'],'feedback_review')
                finish(q,'dynamic',rec['quotas'],commit['after'],turn,'feedback_review',rec); break
            write(done,{'job':key,'allocation':updated,'commit':commit,'transition':transition})
            a = updated
        except Exception as exc:
            failure(key,exc)
            rec = recover_previous_plan(a['state'],a['plan'],commit['after'],'feedback_contract_failure')
            finish(q,'dynamic',rec['quotas'],commit['after'],turn,'feedback_contract_failure',rec); break
    assert terminal.exists()
    return load(terminal)


def rethink_recovery(a,reason):
    if a['plan']['action']=='stop':
        return {'action':'retain_previous_stop','quotas':validate_final_prefix(a['plan']['quotas'],INITIAL,12,a['state']['queue_lengths']),
                'committed_depths':dict(INITIAL),'fallback_reason':reason,'model_output_repaired':False,'further_feedback_calls':0}
    return recover_previous_plan(a['state'],a['plan'],INITIAL,reason)


def rethink(q,p,cfg,a,rounds):
    if (OUT/'terminal/rethink'/(q['qid']+'.json')).exists():return
    base = load(OUT/'base-inputs'/(q['qid']+'.json'))
    _,files,_ = evidence(q,INITIAL)
    for turn in range(1,rounds+1):
        key = f"S{q['index']:02d}O{turn}"; done = OUT/'updates'/(key+'.json')
        if done.exists():a=load(done)['allocation'];continue
        data = reconsideration_payload(base,a)
        response = invoke(q,key,data,files,p['rethink_prompt'])
        if response is None:return
        try:
            updated = parse_allocation(data,response,cfg)
            assert updated['state']['records']==a['state']['records']
            assert updated['state']['observed_prefix_depths']==INITIAL
            if updated['plan']['action']=='review':
                write(OUT/'reviews'/(key+'.json'),updated)
                rec = rethink_recovery(a,'feedback_review')
                finish(q,'rethink',rec['quotas'],INITIAL,turn,'feedback_review',rec);return
            write(done,{'job':key,'allocation':updated,'new_observation_ids':[]})
            a = updated
        except Exception as exc:
            failure(key,exc);rec=rethink_recovery(a,'feedback_contract_failure')
            finish(q,'rethink',rec['quotas'],INITIAL,turn,'feedback_contract_failure',rec);return
    finish(q,'rethink',a['plan']['quotas'],INITIAL,rounds,'final_scheduled_reconsideration')


def run_question(q,p):
    if STOP.is_set() or all((OUT/'terminal'/a/(q['qid']+'.json')).exists() for a in ARMS):return
    cfg = load(OUT/'allocator-config.json'); a=initial(q,p,cfg)
    if a is None:return
    finish(q,'static',a['plan']['quotas'],INITIAL,0,'frozen_initial_plan')
    result = dynamic(q,p,cfg,deepcopy(a))
    if result is not None: rethink(q,p,cfg,deepcopy(a),result['feedback_calls'])


def verify():
    p=load(OUT/'protocol.json')
    for section in ('code','inputs'):
        for name,digest in p[section].items():assert sha(name)==digest,name
    for name,digest in load(OUT/'prepared-manifest.json').items():assert sha(OUT/name)==digest,name
    return p


def prepare():
    assert not OUT.exists() and not WORK.exists()
    oldp=load(old.SOURCE/'protocol.json')
    for name,digest in load(POOL/'corpus-lock.json')['hashes'].items():assert sha(POOL/name)==digest,name
    ranklock=load(POOL/'rankings-lock.json')
    assert sha(POOL/'rankings.json')==ranklock['rankings_sha256']
    chosen=load(POOL/'questions.json')
    qs=[{k:q[k] for k in ('index','qid','question')} for q in chosen]
    for name in ('rankings.json','sample-lock.json'):write(OUT/name,load(POOL/name))
    tables={t['id']:old.previous.prior.parent.table_data(t) for t in load(POOL/'common-tables.json')}
    write(OUT/'common-tables.json',{q['qid']:tables[q['metadata']['table_id']] for q in chosen})
    write(OUT/'allocator-config.json',load(old.SOURCE/'allocator-config.json'))
    # Eager canonicalization freezes every reachable pixel before first inference.
    ranks,_,receipts,_=resources()
    for q in qs:
        for did in ranks[q['qid']]['image_clip'][:10]:
            r=receipts[did];canonical_image(did,r['path'],r['sha256'])
    code=[Path(__file__),ROOT/'scripts/prepare_mmqa_scale36_pool.py',ROOT/'scripts/rank_mmqa_scale36_pool.py',
        Path(old.__file__),Path(transport.__file__),ROOT/'scripts/mmqa_single_grok_rethink2.py',
        ROOT/'scripts/mmqa_grok_paired35_b12.py',ROOT/'scripts/mmqa_bound_transfer4.py',
        ROOT/'scripts/mmqa_expanded35_b12.py',ROOT/'scripts/mmqa_kimi_new6_v2.py',
        ROOT/'scripts/mmqa_coverage_expansion12.py',ROOT/'scripts/m3doc_grok_comparison.py']
    code+=list((ROOT/'activeprobe').glob('*.py'))
    inputs=[POOL/n for n in ('sample-lock.json','exposure-registry.json','questions.json','corpus-lock.json',
        'rankings-lock.json','rankings.json','ranking-protocol.json','text-catalog.json','image-catalog.json',
        'image-receipts.json','common-tables.json')]
    write(OUT/'protocol.json',{'questions':qs,'model':transport.MODEL,'single_model_only':True,
        'max_calls':8*len(qs),'max_calls_per_query':8,'concurrency':4,'budget':12,'initial_depths':INITIAL,
        'feedback_batch_size':2,'maximum_feedback_rounds':3,'needs_prompt':oldp['needs_prompt'],
        'parameter_prompt':oldp['parameter_prompt'],'dynamic_prompt':oldp['parameter_prompt']+old.UPDATE,
        'rethink_prompt':oldp['parameter_prompt']+RETHINK,
        'arms':list(ARMS)+['uniform_6_6','preset_4_8'],
        'rethink_rounds':'Match actual dynamic feedback calls per query, counting contract failures. Own old-evidence history only. Final scheduled round, no best-of-N. Own failure ends reconsideration; report any resulting call mismatch.',
        'scope':'All fixed-hash greedy selected36 directly resource-disjoint new queries, official train subset. Their original transitive connected group was previously seen; not pristine-test or new-connected-group generalization.',
        'algorithm':'Frozen original-query BM25/CLIP shared-corpus queues; unchanged ordinal parameter and bound-prefix planner; title horizon12; common table outside raw cap. No new ranking or weight tuning.',
        'gate':'First20 reliability only: all terminal, input/pixel access, immutable files, budget conservation and failure recovery. No labels or coverage. Continue remaining16 if invariants pass. Semantic failures are outcomes, not tuning triggers.',
        'failure':'Initial contract failure/review uses uniform6+6 identically across all LLM arms. Feedback failure/review executes last valid plan containing committed reads; old-evidence stop retained if latest valid plan. No repairs/retries/replacements. Provider, transport or file-access violation stops all new dispatch; pending is not failure.',
        'evaluation':'Only after all cases terminal and inference hashes locked: annotated-support coverage on final selected prefixes INCLUDING fallback, paired wins/losses, quotas, raw counts, protocol validity, fallback rates and call/token ledger. No answer-generation accuracy claim.',
        'primary_comparison':'Dynamic versus frozen initial static; old-evidence rethink is additional-call control. Ordinary references predeclared, no calibration on new outcomes.',
        'cost':'Raw selected/committed prefix budget12; routing metadata and repeated exposures separately recorded. Rethink matched calls only when both branches valid, not matched tokens, context or execution constraints. No token-cost benefit assumed.',
        'code':{str(f):sha(f) for f in code},'inputs':{str(f):sha(f) for f in inputs}})
    write(OUT/'prepared-manifest.json',tree(OUT))
    print(json.dumps({'prepared':len(qs),'max_calls':8*len(qs),'out':str(OUT)}),flush=True)


def gate(qs):
    for q in qs:
        for arm in ARMS:
            t=load(OUT/'terminal'/arm/(q['qid']+'.json'))
            rank=resources()[0][q['qid']]
            validate_final_prefix(t['quotas'],t['committed_before_final_selection'],12,{'text':len(rank['text']),'image':len(rank['image_clip'])})
            assert 0<=t['feedback_calls']<=3
    verify()
    for f in (OUT/'job-index').glob('*.json'):
        j=load(f)
        if j['qid'] in {q['qid'] for q in qs}:audit_read(j)
    assert not list((OUT/'transport-blocks').glob('*.json'))
    path=OUT/'first20-reliability-gate.json'
    if not path.exists():write(path,{'questions':len(qs),'passed':True,'labels_read':False,'coverage_computed':False,
        'failures_counted_not_repaired':len(list((OUT/'failures').glob('*.json'))),'time':time.time()})


def run():
    p=verify();assert not list((OUT/'transport-blocks').glob('*.json')),'Existing blocker: no silent retry'
    transport.OUT=OUT
    for qs in (p['questions'][:20],p['questions'][20:]):
        with ThreadPoolExecutor(max_workers=4) as pool:
            for future in [pool.submit(run_question,q,p) for q in qs]:future.result()
        if STOP.is_set():return
        if qs==p['questions'][:20]:gate(qs)
    write(OUT/'inference-complete.json',{'questions':len(p['questions']),'all_three_arms_terminal':True,
        'calls':len(list((OUT/'calls').glob('*/started.json'))),'labels_read':False})


def evaluate():
    p=verify(); assert load(OUT/'inference-complete.json')['all_three_arms_terminal']
    assert not list((OUT/'transport-blocks').glob('*.json'))
    write(OUT/'inference-lock.json',tree(OUT))
    sessions=set();usage={};replays=0;exposures={'text':0,'image':0}; matched=0
    for f in sorted((OUT/'job-index').glob('*.json')):
        j=load(f);audit_read(j)
        trace=OUT/'calls'/j['job']/'stdout.jsonl'; receipt=load(trace.parent/'validated.json')
        fresh=transport.validate_trace(trace,Path(j['workspace']),True)
        assert fresh['response']==receipt['response'] and fresh['trace_sha256']==receipt['trace_sha256']
        assert fresh['session_id'] not in sessions;sessions.add(fresh['session_id'])
        for k,v in (receipt.get('usage') or {}).items():usage[k]=usage.get(k,0)+v
        data=load(Path(j['workspace'])/'input.json')
        exposures['text']+=sum(d['library']=='text' for d in data['documents']);exposures['image']+=len(data['images'])
    cfg=load(OUT/'allocator-config.json')
    for f in list((OUT/'initial').glob('*.json'))+list((OUT/'updates').glob('*.json')):
        obj=load(f);a=obj.get('allocation',obj)
        assert planner(a['state'],a['parameters'],a['preview'],cfg)==a['plan'];replays+=1
    # Labels are first accessed here, after all inference and its digest lock.
    ids={q['qid'] for q in p['questions']}
    labels={q['qid']:q for q in old.previous.prior.parent.records(ROOT/'data/mmqa/MMQA_train.jsonl.gz') if q['qid'] in ids}
    ranks=resources()[0];rows=[];summaries={};pairs={}
    for q in p['questions']:
        terms={a:load(OUT/'terminal'/a/(q['qid']+'.json')) for a in ARMS}
        matched+=terms['dynamic']['feedback_calls']==terms['rethink']['feedback_calls']
        quotas={a:t['quotas'] for a,t in terms.items()}|{'uniform_6_6':REFERENCE,'preset_4_8':{'text':4,'image':8}}
        for arm,k in quotas.items():
            score=old.previous.prior.parent.coverage(labels[q['qid']],ranks[q['qid']],k,12)
            assert score['covered']==all({x['doc_id'] for x in labels[q['qid']]['supporting_context'] if x['doc_part']==s}<=set(ranks[q['qid']]['image_clip' if s=='image' else s][:k[s]]) for s in INITIAL)
            if arm in ARMS:
                lock=load(OUT/'final-context-locks'/arm/(q['qid']+'.json'))
                assert tree(OUT/'final-contexts'/arm/q['qid'])==lock['hashes']
                assert lock['selected_ids']=={s:ranks[q['qid']]['image_clip' if s=='image' else s][:k[s]] for s in INITIAL}
            rows.append({'qid':q['qid'],'index':q['index'],'arm':arm,'quotas':k,'fallback':bool(terms[arm]['fallback']) if arm in ARMS else False,**score})
    for arm in p['arms']:
        part=[r for r in rows if r['arm']==arm]
        summaries[arm]=dict(old.previous.prior.parent.summarize(part),selected_raw_records=sum(sum(r['quotas'].values()) for r in part),fallbacks=sum(r['fallback'] for r in part))
    for comparison in ('static','rethink','uniform_6_6','preset_4_8'):
        a={r['qid']:r for r in rows if r['arm']=='dynamic'};b={r['qid']:r for r in rows if r['arm']==comparison}
        pairs[comparison]={'wins':[q for q in ids if a[q]['covered'] and not b[q]['covered']],
            'losses':[q for q in ids if b[q]['covered'] and not a[q]['covered']],
            'quota_changes':sum(a[q]['quotas']!=b[q]['quotas'] for q in ids)}
        for k in ('wins','losses'):pairs[comparison][k].sort()
    write(OUT/'evaluation/results.json',rows);write(OUT/'evaluation/summary.json',summaries)
    write(OUT/'paired-comparisons.json',pairs)
    write(OUT/'execution-audit.json',{'calls':len(sessions),'plans_replayed':replays,'coverage_rows_checked':len(rows),
        'contract_failures':len(list((OUT/'failures').glob('*.json'))),'reviews':len(list((OUT/'reviews').glob('*.json'))),
        'call_matched_rethink_queries':matched,'input_and_image_access_audited':True,'record_exposures':exposures,
        'usage_fields_not_additive':usage,'new_reader_calls':0,'retries':0})
    write(OUT/'interpretation.json',{'summary':summaries,'dynamic_paired':pairs,
        'scope':'Prospective new directly resource-disjoint36; single previously seen connected group; official train, curated expanded shared corpus. Not a pristine benchmark test or independent-domain generalization.',
        'endpoint':'Annotated support coverage including declared fallback. Correctness of final answers not measured.',
        'controls':'Same Grok initial state for all three arms. Dynamic actual-evidence feedback vs old-evidence extra calls. Context/token/path confounds remain; one stochastic run.',
        'frozen_after_first20':'Reliability checks only; no outcome-based changes or replacements.'})
    write(OUT/'delivery-manifest.json',tree(OUT))
    print(json.dumps({'summary':summaries,'pairs':pairs,'calls':len(sessions)}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['prepare','verify','run','evaluate'])
    globals()[parser.parse_args().command]()
