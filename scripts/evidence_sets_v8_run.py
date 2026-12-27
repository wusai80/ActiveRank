#!/usr/bin/env python3
"""Frozen v8 set-selection pilot: prepare, gate, run, blind packet, analyze, audit."""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import shutil
import statistics
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from activeprobe.backend import APIBackend, PROMPTS, SYSTEM_PREFIX, ModelError
from activeprobe.budget import Ledger, BudgetExceeded
from activeprobe.config import load_credentials
from activeprobe.data import sha256
from activeprobe.evidence_sets_v8 import action_space, predictor_payload, prompt as pair_prompt, validate_output
from activeprobe.set_pilot_v8 import Encoder, METHODS, ordinary, INDIVIDUAL_PROMPT, individual_choice
from activeprobe.crossmodal_v7 import validate_review as validate_v7
from activeprobe.utility_measurement import write_new, check_answer, REVISION_PROMPT
from scripts.utility_p0_run_readouts import verify_lock, append, failure_requires_abort
OUT = ROOT / 'outputs/evidence-sets-pilot-v8'
MODEL_METHODS = ('utility', 'relevance', 'individual_utility')
JOB_SEED = 2026111209
PACKET_SEED = 2026111210

def read(path): return json.loads(path.read_text())
def lines(path): return [json.loads(s) for s in path.read_text().splitlines()]
def now(): return datetime.now(timezone.utc).isoformat()

def branches(state, ranks):
    pairs = action_space(state['candidates'], ranks)
    return {'CONTROL': [], **pairs, **{'single_'+i: [i] for i in sorted(c['quote_id'] for c in state['candidates'])}}

def make_jobs(states, ranks):
    jobs = [{'job_id': f"q{s['q_id']}_{a}_r{rep}", 'q_id': s['q_id'], 'action': a, 'repeat': rep, 'added_ids': ids}
            for s in states for rep in range(2) for a,ids in branches(s,ranks[str(s['q_id'])]).items()]
    random.Random(JOB_SEED).shuffle(jobs)
    return jobs

def revision_payload(state, ids):
    by_id = {c['quote_id']:c for c in state['candidates']}
    if len(ids) != len(set(ids)) or not set(ids) <= by_id.keys(): raise ValueError('invalid revision evidence')
    return {'question':state['question'], 'observations':state['observations'], 'initial_answer':state['initial_answer'],
            'additional_evidence':[{'quote_id':i,'content':by_id[i]['content']} for i in ids]}

def prompt_for(kind):
    if kind in ('utility','relevance'): return pair_prompt(kind)
    return {'initial':PROMPTS['answer'], 'individual_utility':INDIVIDUAL_PROMPT,'revision':REVISION_PROMPT}[kind]

class Backend(APIBackend):
    def __init__(self, config, keys, ledger, out):
        super().__init__(config,keys,ledger,required_roles=('planner','answer'));self.out=out
    def invoke(self,kind,payload,context):
        stage='plan' if kind in MODEL_METHODS else 'answer'
        prompt=prompt_for(kind);previous=PROMPTS[stage];before=len(self.ledger.events)
        try:
            if sum(e.get('llm_calls',0) for e in self.ledger.events)>=192: raise BudgetExceeded('call cap')
            PROMPTS[stage]=prompt
            return super().call(stage,payload)
        finally:
            PROMPTS[stage]=previous;trace=self.ledger.events[before:]
            append(self.out/'requests.jsonl',{**context,'kind':kind,'system':SYSTEM_PREFIX+prompt,'payload':payload,
                   'request_id':next((e.get('request_id') for e in trace if e.get('llm_calls')),None)})
            append(self.out/'events.jsonl',{**context,'kind':kind,'trace':trace})

def prepare():
    verify_lock(OUT,'retrieval-lock.json')
    states=read(OUT/'states-without-answers.json');ranks=read(OUT/'rankings.json')
    assert len(states)==4 and all(len(s['candidates'])==6 for s in states)
    config=read(ROOT/'configs/deepseek-flash.json');config['max_output_tokens']=2048
    write_new(OUT/'config.json',config)
    design={'schema':'evidence-sets-pilot-v8','created_utc':now(),'reference_ids':read(OUT/'reference-map.json'),
            'methods':list(METHODS),'repeats':2,'job_seed':JOB_SEED,'packet_seed':PACKET_SEED,
            'planned_calls':{'initial':4,'prediction':12,'revision':176,'total':192},'max_run_usd':.20,
            'actions':{str(s['q_id']):branches(s,ranks[str(s['q_id'])]) for s in states},
            'representation':'shared original text and verified image transcriptions, no raw-pixel inference',
            'inferential_scope':'four document-disjoint development cases; descriptive only; H1a/H1b/H2 not confirmed',
            'failure_policy':'no retries; initial/prediction failure stops revision; failed revision zero unless reference uncertain',
            'quality':'mean required-unit credits times 0.5 for independent material extra error, else 1',
            'prediction_lock':'all 4 A0 and 12 predictions and 4 ordinary baselines frozen before any revision',
            'state_embedding':'observation contents joined by space plus space plus initial_answer.answer',
            'semantic_diversity_weights':{'pair_redundancy':.25,'state_redundancy':.25}}
    write_new(OUT/'design.json',design);write_new(OUT/'jobs.json',make_jobs(states,ranks))
    files=list((ROOT/'activeprobe').glob('*.py'))+list((ROOT/'experiments/evidence-sets-v8').glob('*.json'))
    files += [ROOT/p for p in ('scripts/evidence_sets_v8_run.py','scripts/evidence_sets_v8_sample.py','scripts/evidence_sets_v8_materialize.py',
                              'scripts/utility_p0_run_readouts.py','docs/evidence-sets-v8-protocol.md','docs/evidence-sets-v8-rubric.md',
                              'tests/test_set_pilot_v8.py','tests/test_evidence_sets_v8.py','docs/evidence-sets-v8-source-clarifications.md')]
    hashes={}
    for path in sorted(files):
        rel=str(path.relative_to(ROOT));dest=OUT/'snapshot'/rel;dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(path,dest);hashes[rel]=sha256(dest)
    write_new(OUT/'code-lock.json',hashes)
    write_new(OUT/'preparation-lock.json',{p.name:sha256(p) for p in sorted(OUT.iterdir()) if p.is_file()})
    print('Frozen 4 cases, 15 pairs + 6 singletons + control, 192 calls capped $0.20.')

def check_sources():
    verify_lock(OUT,'preparation-lock.json')
    for name,h in read(OUT/'code-lock.json').items():
        if sha256(ROOT/name)!=h or sha256(OUT/'snapshot'/name)!=h: raise ValueError('frozen code changed: '+name)

def check_encoder():
    lock=read(OUT/'encoder-lock.json')
    for name,h in lock['files'].items():
        if sha256(Path(lock['path'])/name)!=h: raise ValueError('encoder changed')
    from importlib.metadata import version
    for name,v in lock['packages'].items():
        if version(name)!=v: raise ValueError('encoder package changed')

def validate_reference(result,refs):
    if result.get('completed') is not True or not result.get('reviewer_model_label'): raise ValueError('reference review pending')
    rows=result['references']
    if len(rows)!=len(refs) or {r['reference_id'] for r in rows}!={r['reference_id'] for r in refs}: raise ValueError('reference coverage')
    byid={r['reference_id']:r for r in refs}
    for row in rows:
        if row['status'] not in ('scorable','reference_uncertain') or row['units_acceptable'] is not True: raise ValueError('unresolved source/criteria gate')
        expected={s['path'] for s in byid[row['reference_id']]['sources'] if s['modality']=='image'}
        if set(row['images_inspected'])!=expected or len(row['images_inspected'])!=len(expected): raise ValueError('image coverage mismatch')
    return result['reviewer_model_label']

def step1():
    check_sources();refs=read(OUT/'references.json');labels=[]
    for tag in 'ab':
        folder=OUT/'reviews'/tag;verify_lock(folder,'reference-input-lock.json')
        labels.append(validate_reference(read(folder/'reference-check.json'),refs))
        verify_lock(folder,'source-clarification-lock.json')
        ack=read(folder/'source-clarification-check.json')
        if ack.get('completed') is not True or ack.get('accepted') is not True or not isinstance(ack.get('issues'),list) or ack.get('reviewer_model_label')!=labels[-1]: raise ValueError('source clarification unresolved')
    if labels[0].casefold()==labels[1].casefold(): raise ValueError('same reviewer')
    for tag in 'ab':
        folder=OUT/'reviews'/tag
        write_new(folder/'reference-before-answers-lock.json',{n:sha256(folder/n) for n in ('reference-check.json','source-clarification-check.json','source-clarification-lock.json','SOURCE-CLARIFICATIONS.md')})
    write_new(OUT/'step1-pass.json',{'passed':True,'checked_utc':now(),'reviewer_ui_labels':dict(zip('ab',labels)),
              'reference_review_hashes':{t:sha256(OUT/'reviews'/t/'reference-check.json') for t in 'ab'}})
    print('Source gate passed; run authorized.')

def run(key_prompt=False):
    check_sources();check_encoder();gate=read(OUT/'step1-pass.json');assert gate['passed'] is True
    for tag in 'ab': verify_lock(OUT/'reviews'/tag,'reference-before-answers-lock.json')
    run_dir=OUT/'run'
    if run_dir.exists(): raise FileExistsError('refuse overwrite/retry')
    config=read(OUT/'config.json');design=read(OUT/'design.json');keys=load_credentials(config,prompt=key_prompt,roles=('planner','answer'))
    encoder=Encoder();run_dir.mkdir();ledger=Ledger(design['max_run_usd']);backend=Backend(config,keys,ledger,run_dir)
    states=read(OUT/'states-without-answers.json');ranks=read(OUT/'rankings.json');emb=read(OUT/'embeddings.json')
    write_new(run_dir/'manifest.json',{'started_utc':now(),'preparation_lock_sha256':sha256(OUT/'preparation-lock.json'),'step1_sha256':sha256(OUT/'step1-pass.json')})
    predictions=[];ordinary_results={};state_vectors={};failure=None;valid_revisions=0;attempted_revisions=0
    try:
        for s in states:
            check_sources();a=backend.invoke('initial',{'question':s['question'],'observations':s['observations']},{'q_id':s['q_id']})
            check_answer(a,[o['quote_id'] for o in s['observations']]);s['initial_answer']=a
            append(run_dir/'initial-answers.jsonl',{'q_id':s['q_id'],'answer':a})
            print(f"A0 q{s['q_id']} valid",flush=True)
        write_new(run_dir/'states.json',states)
        for s in states:
            q=str(s['q_id']);prior=' '.join(o['content'] for o in s['observations'])+' '+s['initial_answer']['answer']
            state_vectors[q]=encoder.encode(prior)
            ordinary_results[q]=ordinary(s,ranks[q],{k:v['vector'] for k,v in emb[q].items()},state_vectors[q]['vector'])
            p=predictor_payload(s,ranks[q])
            for method in MODEL_METHODS:
                check_sources();output=backend.invoke(method,p,{'q_id':s['q_id']})
                values=individual_choice(output,s['candidates'],p['actions']) if method=='individual_utility' else {'scores':output['scores'],'choice':validate_output(output,p['actions'],method)}
                item={'q_id':s['q_id'],'method':method,**values};append(run_dir/'predictions.jsonl',item);predictions.append(item)
                print(f"prediction q{q} {method} valid",flush=True)
        write_new(run_dir/'ordinary-choices.json',ordinary_results);write_new(run_dir/'state-embeddings.json',state_vectors)
        write_new(run_dir/'prediction-lock.json',{name:sha256(run_dir/name) for name in ('states.json','initial-answers.jsonl','predictions.jsonl','ordinary-choices.json','state-embeddings.json','requests.jsonl','events.jsonl')})
        print('All 12 predictions frozen before revisions.',flush=True)
        by_q={s['q_id']:s for s in states}
        for number,job in enumerate(read(OUT/'jobs.json'),1):
            check_sources();s=by_q[job['q_id']];before=len(ledger.events);result={**job,'status':'ok','answer':None}
            try:
                answer=backend.invoke('revision',revision_payload(s,job['added_ids']),job)
                check_answer(answer,[o['quote_id'] for o in s['observations']]+job['added_ids']);result['answer']=answer;valid_revisions+=1
            except (ModelError,BudgetExceeded,OSError,ValueError) as exc:
                result.update(status='failed',error_type=type(exc).__name__)
                if failure_requires_abort(ledger.events[before:],config):failure=type(exc).__name__
            append(run_dir/'responses.jsonl',result);attempted_revisions+=1
            print(f"revision {number}/176 {result['status']}; ${ledger.spent_usd_upper:.6f}",flush=True)
            if failure:break
    except (ModelError,BudgetExceeded,OSError,ValueError) as exc: failure=type(exc).__name__
    write_new(run_dir/'summary.json',{'status':'complete' if failure is None and attempted_revisions==176 else 'incomplete','failure':failure,
              'initial_count':sum('initial_answer' in s for s in states),'prediction_count':len(predictions),'attempted_revisions':attempted_revisions,
              'valid_revisions':valid_revisions,'actual_calls':sum(e.get('llm_calls',0) for e in ledger.events),'cost_usd_upper':ledger.spent_usd_upper,
              'independent_scoring':'pending','H1_confirmed':False})
    write_new(run_dir/'run-lock.json',{p.name:sha256(p) for p in sorted(run_dir.iterdir()) if p.is_file()})

def packet():
    check_sources();verify_lock(OUT/'run','run-lock.json');run_dir=OUT/'run';states={s['q_id']:s for s in read(run_dir/'states.json')}
    design=read(OUT/'design.json');rows=[]
    for q,s in states.items():
        rows.append(({'reference_id':design['reference_ids'][str(q)],'question':s['question'],'available_observations':s['observations'],'answer':s['initial_answer']},
                     {'q_id':q,'kind':'initial','action':None,'repeat':None}))
    for r in lines(run_dir/'responses.jsonl'):
        if r['status']!='ok':continue
        s=states[r['q_id']];p=revision_payload(s,r['added_ids'])
        rows.append(({'reference_id':design['reference_ids'][str(r['q_id'])],'question':s['question'],'available_observations':p['observations']+p['additional_evidence'],'answer':r['answer']},
                     {'q_id':r['q_id'],'kind':'revision','action':r['action'],'repeat':r['repeat']}))
    random.Random(PACKET_SEED).shuffle(rows);answers=[];private=[]
    for i,(a,b) in enumerate(rows,1):
        iid=f'item_{i:03d}';answers.append({'item_id':iid,**a});private.append({'item_id':iid,**b})
    dest=OUT/'judging';dest.mkdir();write_new(dest/'answers.json',answers);write_new(dest/'private-assignments.json',private)
    write_new(dest/'packet-lock.json',{p.name:sha256(p) for p in dest.iterdir() if p.is_file()})
    refs={r['reference_id']:r for r in read(OUT/'references.json')}
    for tag in 'ab':
        folder=OUT/'reviews'/tag
        verify_lock(folder,'reference-input-lock.json');verify_lock(folder,'reference-before-answers-lock.json')
        shutil.copyfile(dest/'answers.json',folder/'answers.json')
        write_new(folder/'answer-release-lock.json',{n:sha256(folder/n) for n in ('answers.json','references.json','RUBRIC.md','SOURCE-CLARIFICATIONS.md','source-clarification-check.json','reference-check.json','reference-before-answers-lock.json')})
        template={'schema':'evidence-sets-v8-quality','reviewer_identity':{'kind':'model','id':f'cursor-sets-v8-{tag}','service':'Cursor desktop','model':'REPLACE_WITH_UI_MODEL_LABEL'},
                  'completed':False,'reference_first_attested':False,'source_packet_sha256':sha256(folder/'answer-release-lock.json'),
                  'items':[{'item_id':a['item_id'],'reference_status':'pending','units':[{'unit_id':u['unit_id'],'credit':None,'error_tags':[],'reason':None} for u in refs[a['reference_id']]['required_units']],
                            'extraneous_material_error':None,'reason':None} for a in answers],'rubric_issues':[]}
        write_new(folder/'grade-template.json',template)
    print('Released',len(answers),'masked answers.')

def validate_review(review,answers,refs,packet_hash,source_review):
    if review.get('schema')!='evidence-sets-v8-quality':raise ValueError('wrong schema')
    adapted=deepcopy(review);adapted['schema']='crossmodal-v7-quality'
    result=validate_v7(adapted,answers,refs,packet_hash)
    if review['reviewer_identity']['model']!=source_review['reviewer_model_label']:raise ValueError('reviewer label changed')
    uncertain={r['reference_id'] for r in source_review['references'] if r['status']=='reference_uncertain'}
    by_id={a['item_id']:a for a in answers}
    for item in review['items']:
        if by_id[item['item_id']]['reference_id'] in uncertain and item['reference_status']!='reference_uncertain':raise ValueError('uncertain reference silently resolved')
    return result

def mean_or_null(values):return None if not values or any(v is None for v in values) else statistics.mean(values)

def analyze():
    check_sources();verify_lock(OUT/'judging','packet-lock.json');verify_lock(OUT/'run','run-lock.json')
    answers=read(OUT/'judging/answers.json');assignments=read(OUT/'judging/private-assignments.json');refs=read(OUT/'references.json');design=read(OUT/'design.json')
    choices={(str(r['q_id']),r['method']):r['choice'] for r in lines(OUT/'run/predictions.jsonl')};ord_results=read(OUT/'run/ordinary-choices.json')
    reviews={};keys=[];reference_reviews={}
    for tag in 'ab':
        folder=OUT/'reviews'/tag
        for name in ('reference-input-lock.json','reference-before-answers-lock.json','answer-release-lock.json'):verify_lock(folder,name)
        if (folder/'answers.json').read_bytes()!=(OUT/'judging/answers.json').read_bytes():raise ValueError('packets differ')
        reference_reviews[tag]=read(folder/'reference-check.json')
        key,scores,bases,profiles=validate_review(read(folder/'grades.json'),answers,refs,sha256(folder/'answer-release-lock.json'),reference_reviews[tag])
        keys.append(key);reviews[tag]={'scores':scores,'bases':bases,'profiles':profiles}
    if keys[0]==keys[1]:raise ValueError('same reviewer')
    agreement=[{'item_id':a['item_id'],'Q_a':reviews['a']['scores'][a['item_id']],'Q_b':reviews['b']['scores'][a['item_id']],
                'profile_agreement':reviews['a']['profiles'][a['item_id']]==reviews['b']['profiles'][a['item_id']]} for a in answers]
    per_judge={};rankings=read(OUT/'rankings.json')
    for tag,reviewed in reviews.items():
        cases=[];uncertain={r['reference_id'] for r in reference_reviews[tag]['references'] if r['status']=='reference_uncertain'}
        for q,actions in design['actions'].items():
            branch={}
            for action in actions:
                ids=[r['item_id'] for r in assignments if str(r['q_id'])==q and r['kind']=='revision' and r['action']==action]
                values=[reviewed['scores'][i] for i in ids]
                quality=None if design['reference_ids'][q] in uncertain or any(v is None for v in values) else sum(values)/design['repeats']
                branch[action]={'Q':quality,'values':values,'successful_repeats':len(values)}
            control=branch['CONTROL']['Q'];policies={};pairs=[a for a in actions if a.startswith('set_')]
            oracle=None if any(branch[a]['Q'] is None for a in pairs) else max(branch[a]['Q'] for a in pairs)
            rank={i:{'modality':m,'rank':n} for m,seq in rankings[q].items() for n,i in enumerate(seq,1)}
            for method in METHODS:
                selected=choices[q,method] if method in MODEL_METHODS else ord_results[q][method]['choice'];quality=branch[selected]['Q'];ids=actions[selected]
                skipped={m:[i for i in seq[:max([seq.index(i)+1 for i in ids if i in seq],default=0)] if i not in ids] for m,seq in rankings[q].items()}
                policies[method]={'choice':selected,'ids':ids,'ranks':{i:rank[i] for i in ids},'skipped_higher_ranked':skipped,
                                  'composition':''.join(sorted(rank[i]['modality'][0].upper() for i in ids)), 'Q':quality,
                                  'gain_over_control':None if quality is None or control is None else quality-control,
                                  'regret_to_noisy_pair_oracle':None if quality is None or oracle is None else oracle-quality}
            complement={}
            for a in pairs:
                x,y=actions[a];qp,qx,qy=(branch[k]['Q'] for k in (a,'single_'+x,'single_'+y))
                complement[a]={'ids':actions[a],'above_best_single':None if any(v is None for v in (qp,qx,qy)) else qp-max(qx,qy),
                               'interaction':None if any(v is None for v in (qp,qx,qy,control)) else qp-qx-qy+control}
            initial=[reviewed['scores'][r['item_id']] for r in assignments if str(r['q_id'])==q and r['kind']=='initial']
            cases.append({'q_id':int(q),'initial_Q':initial[0],'control_Q':control,'pair_oracle_Q':oracle,'branches':branch,'policies':policies,'pair_complementarity':complement})
        contrasts={}
        for method in METHODS:
            if method=='utility':continue
            diffs=[None if c['policies']['utility']['Q'] is None or c['policies'][method]['Q'] is None else c['policies']['utility']['Q']-c['policies'][method]['Q'] for c in cases]
            contrasts[method]={'paired_differences':diffs,'mean_difference':mean_or_null(diffs)}
        per_judge[tag]={'cases':cases,'utility_minus_comparator':contrasts,'mean_policy_Q':{m:mean_or_null([c['policies'][m]['Q'] for c in cases]) for m in METHODS}}
    write_new(OUT/'analysis.json',{'schema':'evidence-sets-v8-descriptive-analysis','reviewer_identities':keys,'item_count':len(agreement),
              'profile_agreement_count':sum(r['profile_agreement'] for r in agreement),'agreement':agreement,'per_judge':per_judge,
              'final_labels_adjudicated':False,'H1_confirmed':False,'H2_tested':False,'raw_visual_advantage_tested':False,'document_disjoint_development_pilot_only':True})
    print('Two independent descriptive analyses saved.')

def audit():
    check_sources();check_encoder();run_dir=OUT/'run';verify_lock(run_dir,'run-lock.json');design=read(OUT/'design.json')
    requests=lines(run_dir/'requests.jsonl');events=lines(run_dir/'events.jsonl');states={s['q_id']:s for s in read(run_dir/'states.json')}
    assert [r['kind'] for r in requests[:16]]==['initial']*4+list(MODEL_METHODS)*4
    assert len(requests)==len(events)==192 and all(r['kind']=='revision' for r in requests[16:])
    for name,h in read(run_dir/'prediction-lock.json').items():
        digest=hashlib.sha256(b''.join((run_dir/name).read_bytes().splitlines(keepends=True)[:16])).hexdigest() if name in ('requests.jsonl','events.jsonl') else sha256(run_dir/name)
        assert digest==h,(name,'prediction prefix changed')
    ranks=read(OUT/'rankings.json');emb=read(OUT/'embeddings.json');state_emb=read(run_dir/'state-embeddings.json');ord_results=read(run_dir/'ordinary-choices.json')
    for q,s in states.items():
        assert ordinary(s,ranks[str(q)],{k:v['vector'] for k,v in emb[str(q)].items()},state_emb[str(q)]['vector'])==ord_results[str(q)]
    preds=iter(lines(run_dir/'predictions.jsonl'));physical=[]
    for req,event in zip(requests,events):
        assert req['kind']==event['kind'] and req['q_id']==event['q_id'];assert req['system']==SYSTEM_PREFIX+prompt_for(req['kind'])
        s=states[req['q_id']]
        if req['kind']=='initial':assert req['payload']=={'question':s['question'],'observations':s['observations']}
        elif req['kind'] in MODEL_METHODS:
            expected=predictor_payload(s,ranks[str(s['q_id'])]);assert req['payload']==expected
            trace=next(e for e in event['trace'] if e.get('llm_calls'));out=trace['output'];prediction=next(preds)
            values=individual_choice(out,s['candidates'],expected['actions']) if req['kind']=='individual_utility' else {'scores':out['scores'],'choice':validate_output(out,expected['actions'],req['kind'])}
            assert prediction=={'q_id':s['q_id'],'method':req['kind'],**values}
        else:assert req['payload']==revision_payload(s,req['added_ids'])
        physical.extend(e for e in event['trace'] if e.get('llm_calls'))
    assert make_jobs(list(states.values()),ranks)==read(OUT/'jobs.json')
    responses=lines(run_dir/'responses.jsonl')
    for job,req,response in zip(read(OUT/'jobs.json'),requests[16:],responses):
        assert all(req[k]==v and response[k]==v for k,v in job.items())
    assert len(responses)==176 and len(physical)==192 and len({e['request_id'] for e in physical})==192
    assert all(e.get('request_id') and e['images']==0 and e['model']=='deepseek-flash' for e in physical)
    summary=read(run_dir/'summary.json');cost=sum(e['cost_usd_upper'] for e in physical)
    assert abs(cost-summary['cost_usd_upper'])<1e-10 and cost<=.20
    verify_lock(OUT/'judging','packet-lock.json');answers=read(OUT/'judging/answers.json');assignments=read(OUT/'judging/private-assignments.json')
    assert len(answers)==len(assignments)==4+sum(r['status']=='ok' for r in responses)
    for answer,assignment in zip(answers,assignments):
        s=states[assignment['q_id']];assert answer['item_id']==assignment['item_id'] and answer['reference_id']==design['reference_ids'][str(s['q_id'])]
        if assignment['kind']=='initial':expected_answer=s['initial_answer'];obs=s['observations']
        else:
            response=next(r for r in responses if r['q_id']==s['q_id'] and r['action']==assignment['action'] and r['repeat']==assignment['repeat'])
            p=revision_payload(s,response['added_ids']);obs=p['observations']+p['additional_evidence'];expected_answer=response['answer']
        assert answer=={'item_id':assignment['item_id'],'reference_id':design['reference_ids'][str(s['q_id'])],'question':s['question'],'available_observations':obs,'answer':expected_answer}
    refs=read(OUT/'references.json')
    for tag in 'ab':
        folder=OUT/'reviews'/tag
        for name in ('reference-input-lock.json','reference-before-answers-lock.json','answer-release-lock.json'):verify_lock(folder,name)
        validate_reference(read(folder/'reference-check.json'),refs)
        validate_review(read(folder/'grades.json'),answers,refs,sha256(folder/'answer-release-lock.json'),read(folder/'reference-check.json'))
    write_new(OUT/'audit.json',{'passed':True,'audited_utc':now(),'physical_calls':len(physical),'calls_before_revisions':16,'masked_answers':len(answers),
              'cost_usd_upper':cost,'input_and_code_locks_valid':True,'prediction_prefix_valid':True,'all_requests_reconstructed':True,'ordinary_choices_recomputed':True,
              'masked_packet_reconstructed':True,'independent_review_inputs_valid':True,'raw_pixels_sent_to_answerer':False,'H1_confirmed':False})
    print('Audit passed:',len(physical),'calls,',len(answers),'answers, cost ceiling',cost)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('prepare','step1','run','packet','analyze','audit'));p.add_argument('--key-prompt',action='store_true');a=p.parse_args()
    run(a.key_prompt) if a.action=='run' else globals()[a.action]()
