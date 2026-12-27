"""Frozen100 batch driver for the validated FiF-B30 adapter.

Only batching, cache availability, and first-time planning differ from the pilot.
No selection parameters or prompts are tuned for the remaining questions.
"""
import difflib
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import fif_b30_adapter as pilot
from mmqa_gpt_native_transport import sha,write

OUT=ROOT/'outputs/fif-b30-independent100-20261206'
PILOT=pilot.OUT
load=pilot.load


def batch_module():
    source=(ROOT/'scripts/fif_b30_adapter.py').read_text()
    edits={
        "OUT = ROOT / 'outputs/fif-b30-pilot-20261206'": "OUT = ROOT / 'outputs/fif-b30-independent100-20261206'",
        "first=load(OLD/f\"scores-{self.q['index']:03}.json\")\n        if query==first['query']:":
            "firstpath=OLD/f\"scores-{self.q['index']:03}.json\"\n        first=load(firstpath) if firstpath.exists() else None\n        if first is not None and query==first['query']:",
        "if self.seq>20:": "if self.seq>21:",
        "'pilot_call_cap_20_per_question'": "'batch_call_cap_21_including_planning'",
        "questions=load(POOL/'inference-questions.json')[:2]":
            "questions=[q for q in load(POOL/'inference-questions.json')[2:] if (q['index']-3)%int(os.environ['FIF_WORKERS'])==int(os.environ['FIF_WORKER'])]",
        "    for q in questions:\n        terminal=":
            "    for q in questions:\n        if (OUT/'pause-requested').exists(): raise RuntimeError('Batch paused after another worker error')\n        terminal=",
        "oldscores=load(OLD/f\"scores-{q['index']:03}.json\")\n        budget=Budget([r['key'] for r in oldscores['scores']])":
            "candidate=next(x for x in load(ROOT/'outputs/ease-independent100-gme-20261205/payload/questions.json') if x['qid']==q['qid'])\n        budget=Budget([s+':'+did for s,ids in candidate['candidates'].items() for did in ids])",
        "cached=load(OLD/f\"plan-{q['index']:03}.json\")":
            "cachedpath=OLD/f\"plan-{q['index']:03}.json\"\n        cached=load(cachedpath) if cachedpath.exists() else None",
        "r._subtask_updater.initial_split=initial":
            "if cached is not None:r._subtask_updater.initial_split=initial",
        "new_calls=min(llm.seq,20),initial_planner_reused=True,":
            "new_calls=min(llm.seq,21),initial_planner_reused=cached is not None,",
        "initial_planner_source=str(OLD/f\"plan-{q['index']:03}.json\"),":
            "initial_planner_source=str(cachedpath) if cached is not None else None,",
    }
    modified=source
    for before,after in edits.items():
        assert modified.count(before)==1,before
        modified=modified.replace(before,after)
    patch=''.join(difflib.unified_diff(source.splitlines(True),modified.splitlines(True),fromfile='validated-pilot.py',tofile='frozen100-batch.py'))
    path=OUT/'batch-only.patch'
    if path.exists():assert path.read_text()==patch
    else:path.write_text(patch)
    namespace={'__name__':'fif100_frozen_adapter','__file__':str(ROOT/'scripts/fif_b30_adapter.py'),'os':os}
    exec(compile(modified,str(OUT/'batch-only.patch'),'exec'),namespace)
    return namespace


def prepare():
    OUT.mkdir(exist_ok=True)
    # Verify the pilot is exactly the implementation whose results were reviewed.
    p=load(PILOT/'protocol.json')
    for name,h in p['hashes'].items():assert sha(ROOT/name)==h,name
    assert load(PILOT/'summary.json')['status']=='complete'
    qs=load(pilot.POOL/'inference-questions.json');assert len(qs)==100
    pilot.prior.bootstrap();module=batch_module();module['budgeted_author_class']()
    if not (OUT/'graph').exists():(OUT/'graph').symlink_to(PILOT/'graph',target_is_directory=True)
    reused={}
    for index in [1,2]:
        terminal=PILOT/'terminal'/f'P{index:03}.json'
        r=load(terminal);assert r['qid']==qs[index-1]['qid'] and r['status']=='complete'
        reused[r['qid']]=dict(terminal=str(terminal),sha256=sha(terminal),
            pilot_selection_lock=str(PILOT/'selection-lock.json'),pilot_lock_sha256=sha(PILOT/'selection-lock.json'))
    hashes=dict(p['hashes'])
    for path in [Path(__file__),pilot.POOL/'inference-questions.json',ROOT/'outputs/ease-independent100-gme-20261205/payload/questions.json']:
        hashes[str(path.relative_to(ROOT))]=sha(path)
    protocol=dict(p,questions=100,qids=[q['qid'] for q in qs],
        max_new_calls_per_question=21,max_new_calls=98*21,workers=2,request_start_spacing_seconds=10,
        reused_completed_questions=2,reused=reused,cached_planner_calls=2,
        max_iterations=8,initial_batch=10,total_acquisition_budget=30,
        sample='All original100, unchanged order; reuse pilot first2; newly run remaining98',
        full_retriever=True,final_answer_generation=False,
        failure_policy='No automatic retry of started calls. Stop failed worker and pause others between questions; retain all traces.',
        hashes=hashes,author_code_commit='990c068358126ed39ec9a345ac5932bc37cace5f')
    if (OUT/'protocol.json').exists():assert load(OUT/'protocol.json')==protocol
    else:write(OUT/'protocol.json',protocol)
    write(OUT/'sample.json',qs)
    print(json.dumps(dict(prepared=100,reused=2,new_questions=98,budget=30,initial=10)))


def worker(index):
    os.environ['FIF_WORKER']=str(index);os.environ['FIF_WORKERS']='2'
    os.environ['OMP_NUM_THREADS']='2'
    pilot.prior.bootstrap()
    module=batch_module()
    original=pilot.prior.NativeLLM.infer
    def throttled(self,gen_input,parameters):
        job=f"P{self.q['index']:03}-{self.stage}"
        if not (OUT/'calls'/job/'validated.json').exists():
            with (OUT/'request-spacing.lock').open('a+') as f:
                fcntl.flock(f,fcntl.LOCK_EX)
                path=OUT/'last-request-time'
                previous=float(path.read_text()) if path.exists() else 0
                time.sleep(max(0,10-(time.time()-previous)))
                path.write_text(str(time.time()))
        return original(self,gen_input,parameters)
    pilot.prior.NativeLLM.infer=throttled
    with (OUT/f'worker-{index}.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        module['run']()


def status(stage,processes=None):
    terminals=[load(p) for p in (OUT/'terminal').glob('*.json')]
    calls=list((OUT/'calls').glob('*/validated.json'))
    started=list((OUT/'calls').glob('*/started.json'))
    active=[p.parent.name for p in started if not (p.parent/'validated.json').exists() and not (p.parent/'failed.json').exists()]
    d=dict(stage=stage,total_questions=100,completed=2+sum(r['status']=='complete' for r in terminals),
        reused=2,new_completed=sum(r['status']=='complete' for r in terminals),
        terminal_failures=[dict(index=r['index'],status=r['status']) for r in terminals if r['status']!='complete'],
        new_valid_calls=len(calls),active_calls=active,updated_unix=time.time(),
        workers=[dict(pid=p.pid,exit_code=p.poll()) for p in processes or []])
    tmp=OUT/'status.next.json';tmp.write_text(json.dumps(d,indent=2)+'\n');tmp.replace(OUT/'status.json')
    return d


def supervise():
    with (OUT/'supervisor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        p=load(OUT/'protocol.json')
        for name,h in p['hashes'].items():assert sha(ROOT/name)==h,name
        processes=[];handles=[]
        for i in range(2):
            handle=(OUT/f'worker-{i}.log').open('a');handles.append(handle)
            processes.append(subprocess.Popen([sys.executable,'-u',str(Path(__file__)),'worker',str(i)],cwd=ROOT,stdout=handle,stderr=subprocess.STDOUT))
        while any(proc.poll() is None for proc in processes):
            failed=[proc for proc in processes if proc.poll() not in (None,0)]
            if failed:(OUT/'pause-requested').touch()
            status('pausing_on_worker_error' if failed else 'running',processes)
            time.sleep(5)
        success=all(proc.returncode==0 for proc in processes)
        d=status('retrieval_complete' if success else 'paused_on_error',processes)
        (OUT/'exit-status').write_text('0' if success else '1')
        if success:assert d['completed']==100
        for handle in handles:handle.close()


def launch():
    assert not (OUT/'supervisor.pid').exists(),'Already launched; inspect existing process instead of duplicating.'
    with (OUT/'supervisor.log').open('a') as log:
        process=subprocess.Popen(['/usr/bin/caffeinate','-i',sys.executable,'-u',str(Path(__file__)),'supervise'],
            cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    (OUT/'supervisor.pid').write_text(str(process.pid))
    print(json.dumps(dict(launched=True,pid=process.pid,output=str(OUT))))


if __name__=='__main__':
    action=sys.argv[1]
    if action=='prepare':prepare()
    elif action=='worker':worker(int(sys.argv[2]))
    elif action=='supervise':supervise()
    elif action=='launch':launch()
    elif action=='status':print(json.dumps(status('inspection'),indent=2))
