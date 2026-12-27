"""Fresh same-model initialization/feedback, frozen H800 selection, no readers."""
import argparse,fcntl,hashlib,json,sys,time,shutil
from pathlib import Path
from functools import lru_cache
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import numpy as np
import mmqa_fresh30_run as fresh
from ease_h800_adapter import first200,continue_h800
from activeprobe.aggregate_comparison import prepare_selection
OUT=ROOT/'outputs/ease-independent100-run-20261205'
POOL=ROOT/'outputs/ease-independent100-pool-20261205'
FREEZE=ROOT/'outputs/ease-independent100-freeze-20261205'
load=fresh.load;sha=fresh.sha;write=fresh.write;save=fresh.save

def status(stage,**extra):
    OUT.mkdir(exist_ok=True)
    d=dict(stage=stage,questions=100,updated_unix=time.time(),
           h36_completed=len(list((OUT/'terminal').glob('*.json'))),
           h800_completed=len(list((OUT/'h800').glob('*.json'))),
           valid_calls=len(list((OUT/'calls').glob('*/validated.json'))),max_calls=300,reader_calls=0,**extra)
    tmp=OUT/'status.next.json';tmp.write_text(json.dumps(d,indent=2)+'\n');tmp.replace(OUT/'status.json');print(json.dumps(d),flush=True)

def install():
    fresh.OUT=OUT;fresh.POOL=POOL;fresh.status=status;fresh.install()

def prepare():
    assert not (OUT/'protocol.json').exists();OUT.mkdir(exist_ok=True)
    parity=load(ROOT/'outputs/ease-independent100-parity-20261205/summary.json')
    assert parity['passed'] and parity['questions']==400 and parity['adapter_sha256']==sha(ROOT/'scripts/ease_h800_adapter.py')
    sample=load(POOL/'questions.json');assert len(sample)==100
    assert sha(POOL/'rankings.json')==load(POOL/'rankings-lock.json')['rankings_sha256']
    tables={t['id']:dict(title=t['title'],table_name=t['table']['table_name'],header=[c['column_name'] for c in t['table']['header']],rows=[[c['text'] for c in row] for row in t['table']['table_rows']]) for t in load(POOL/'common-tables.json')}
    write(OUT/'common-tables.json',{q['qid']:tables[q['metadata']['table_id']] for q in sample})
    prior=ROOT/'outputs/mmqa-validation300-run-20261130';shutil.copyfile(prior/'legacy-initial-config.json',OUT/'legacy-initial-config.json')
    p=load(prior/'protocol.json');frozen=load(FREEZE/'implementation-freeze.json')
    proto=dict(questions=load(POOL/'inference-questions.json'),config=frozen['config'],model=frozen['model'],effort=frozen['effort'],
        needs_prompt=p['needs_prompt'],parameter_prompt=p['parameter_prompt'],aggregation_prompt=(ROOT/'prompts/aggregate-fixed-quota-v1.txt').read_text(),
        max_model_calls=300,max_attempts=300,max_no_output_transport_retries=0,request_start_spacing_seconds=15,concurrency=1,
        budget=30,horizon=800,llm_metadata_horizon=36,checkpoint=8,initial_depths=dict(text=2,image=2),
        authorization='User instructed start after the frozen100 plan, 20261205. At most300 controller calls; public evidence only. No answers/support labels supplied; no final reader calls.',
        procedure='Original two-call initial planning and H36 checkpoint feedback; verified frozen H800 causal continuation. Initial numerical quotas fixed. Same initial head and paid checkpoint retained.',
        failure='Same original initial 15/15 fallback; invalid/stop feedback preserves H36 result. No semantic retries. Transport errors and three consecutive initial failures pause.',
        baselines={'raw_gme':'Original question; global raw top30 over union of top800/source',
          'adaptive_k':'Original Adaptive-k over raw GME score ordering, cap30',
          'matched_gme_query_template':'Original question + newline Evidence requirements: + one line per non-computation requirement in original order: question_span + space + relation. No answers, feedback, source weights or sampled variants.',
          'matched_gme_ledger':'Same initial needs and four observed records; retain/pay T01,T02,I01,I02, fill remaining26 with eligible global GME order. This is an adaptation, not original GME.'},
        evaluation='Seal every method before loading supports. This is new-question within-corpus confirmation; not official test or cross-benchmark generalization.')
    assert proto['model']==fresh.base.old.native.MODEL and proto['effort']==fresh.base.old.native.EFFORT
    pins=[Path(__file__),ROOT/'scripts/ease_h800_adapter.py',FREEZE/'sample-lock.json',FREEZE/'implementation-freeze.json',OUT/'common-tables.json',OUT/'legacy-initial-config.json']
    pins+=[ROOT/'scripts'/n for n in ['mmqa_fresh30_run.py','mmqa_aggregate30.py','mmqa_wide64_dynamic.py','mmqa_gpt_native_transport.py','mmqa_conditional_acquisition_pilot.py']]
    pins+=list((ROOT/'activeprobe').glob('*.py'))
    pins+=[POOL/n for n in ['questions.json','rankings.json','rankings-lock.json','image-embeddings.json','image-receipts.json','asset-quality.json','text-catalog.json','image-catalog.json']]
    proto['input_hashes']={str(f):sha(f) for f in pins};write(OUT/'protocol.json',proto);status('prepared')

class Matcher:
    def __init__(self):self.model=None;self.folder=OUT/'local-embedding-cache';self.folder.mkdir(exist_ok=True)
    @lru_cache(maxsize=2048)
    def encode(self,text):
        name=hashlib.sha256(text.encode()).hexdigest()+'.npy'
        for folder in [ROOT/'outputs/mmqa-common400-deeper-initial-20261202/local-embedding-cache',ROOT/'outputs/mmqa-streaming-scan-limits400-20261204/local-embedding-cache',self.folder]:
            if (folder/name).exists():return np.load(folder/name,allow_pickle=False)
        if self.model is None:self.model=fresh.base.old.matcher()
        value=self.model.encode(text);np.save(self.folder/name,value,allow_pickle=False);return value
    def score(self,text,notes):
        d=self.encode(text);return max(float((d@self.encode(n['text']).T).max()) for n in notes)

def extend(q,t,p,matcher):
    dest=OUT/'h800'/f"{q['qid']}.json"
    if dest.exists():return load(dest)
    ranks,cats,_,tables,_=fresh.base.old.resources();rank=ranks[q['qid']];order=dict(text=rank['text'],image=rank['image_clip'])
    def wrap(m):
        ids={s:m['details'][s]['read_ids'] for s in ['text','image']}
        return dict(selected=ids,docs={s:[order[s][int(e[1:])-1] for e in es] for s,es in ids.items()},preserved_h36=True)
    if t['no_feedback_reason']=='shared_initial_failure':
        methods={name:wrap(t['methods']['ease']) for name in ['A_equal_prefix','B_initial_prefix','C_equal_jump','D_initial_jump','E_ease']}
    else:
        a=load(OUT/'initial'/f"{q['qid']}.json");profile=load(OUT/'profiles'/f"{q['qid']}.json");quotas=load(OUT/'initial-plans'/f"{q['qid']}.json")['paid_counts']
        scores={r['id']:max(r['per_need'].values()) for r in profile['scores']};notes=profile['notes']
        prefix,scores=first200(q['question'],order,cats,tables[q['qid']],a['parameters'],scores,notes,matcher,p['config'])
        head=dict(text=['T01','T02'],image=['I01','I02']);equal=dict(text=15,image=15)
        tl=load(OUT/'timelines'/f"{q['qid']}.json");_,ecp=prepare_selection(tl,equal,p['config'])
        def choose(paid,quota,positive=(),mode='cue_defer'):
            return continue_h800(q['question'],order,cats,tables[q['qid']],a['parameters'],notes,prefix,scores,paid,quota,set(positive),lambda did:sha(fresh.base.old.canonical(did)),matcher,p['config'],mode)
        methods=dict(A_equal_prefix=choose(head,equal,mode='screen_only'),B_initial_prefix=choose(head,quotas,mode='screen_only'),
                     C_equal_jump=choose(ecp,equal),D_initial_jump=choose(t['checkpoint_paid'],quotas))
        if t['feedback_valid'] and not t['feedback_stop']:
            positive=[d['id'] for d in t['response']['candidate_decisions'] if d['decision']=='prioritize']
            methods['E_ease']=choose(t['checkpoint_paid'],quotas,positive)
        else:methods['E_ease']=wrap(t['methods']['ease'])
        # Freeze input-matched GME query before encoder scoring; only needs, never feedback.
        expansion=q['question']+'\nEvidence requirements:\n'+'\n'.join(r['question_span']+' '+r['relation'] for r in a['state']['requirements'] if r['kind']!='computation')
        save(OUT/'gme-expanded-queries'/f"{q['qid']}.json",dict(qid=q['qid'],query=expansion))
    for m in methods.values():
        assert sum(map(len,m['selected'].values()))<=30
        assert {'T01','T02'}<=set(m['selected']['text']) and {'I01','I02'}<=set(m['selected']['image'])
    result=dict(**q,methods=methods,feedback_valid=t['feedback_valid'],feedback_stop=t['feedback_stop']);write(dest,result);return result

def run(limit=None):
    p=load(OUT/'protocol.json');fresh.base.verify(p);matcher=Matcher();failures=0
    with (OUT/'runner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            for q in p['questions']:
                if limit and q['index']>limit:break
                t=fresh.run_question(q,p)
                # The frozen H36 runner keeps its validated response in the call ledger.
                if t['feedback_valid'] and 'response' not in t:
                    r=load(OUT/'calls'/f"A{q['index']:02d}F"/'validated.json')['response']
                    t=dict(t,response=r)
                extend(q,t,p,matcher)
                failures=failures+1 if t.get('failure') and t['failure']['stage']=='initial' else 0
                status('question_complete',index=q['index'])
                if failures>=3:raise RuntimeError('Three consecutive initial failures; stop for audit')
            files=sorted((OUT/'h800').glob('*.json'))
            if len(files)==100:
                save(OUT/'selection-lock.json',dict(files={f.name:sha(f) for f in files},protocol_sha256=sha(OUT/'protocol.json')))
                status('controller_selections_sealed')
            else:status('bounded_check_complete')
        except BaseException as e:status('paused_on_error',error=repr(e));raise

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['prepare','run']);ap.add_argument('--limit',type=int);args=ap.parse_args();install()
    if args.action=='prepare':prepare()
    else:run(args.limit)
