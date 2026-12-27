"""Explicit, bounded single-case native-image LANCER execution; no retries."""
import argparse
import fcntl
import json
from pathlib import Path
import shutil
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
from activeprobe.rag_baseline_adapters import Upstream,run_lancer
import mmqa_gpt_native_transport as native
from mmqa_conditional_acquisition_pilot import command
from prepare_rag_baseline_adapter_pilot import OUT,SOURCE

ENVELOPE='''
TRANSPORT FORMAT ONLY: Return a JSON object with exactly one key "text".
Its value must be the exact textual response requested above (the question list
or rating), without additional commentary. The shared table in input.json is
fixed task background, not a scored candidate. For image candidates inspect the
actual attached image; do not substitute its title for visible evidence.
'''


def main(case,max_calls):
    load=lambda p:json.loads(p.read_text())
    lock=load(OUT/'artifact-lock.json');proto=load(OUT/'protocol.json')
    for collection in [lock['artifacts'],lock['source_hashes'],proto['input_hashes']]:
        for p,h in collection.items():assert native.sha(p)==h,p
    packet=load(OUT/'packets'/f'P{case:02}.json');n=1+2*len(packet['records'])
    if max_calls!=n:raise ValueError(f'This complete case needs declared --max-calls {n}; no partial or excess dispatch')
    run=OUT/'lancer-runs'/f'P{case:02}';run.mkdir(parents=True,exist_ok=True)
    request_protocol=dict(case=case,packet_sha256=native.sha(OUT/'packets'/f'P{case:02}.json'),
        adapter_sha256=native.sha(ROOT/'activeprobe/rag_baseline_adapters.py'),runner_sha256=native.sha(Path(__file__)),
        model=native.MODEL,effort=native.EFFORT,max_calls=n,automatic_retries=False,aggregation='sum',
        final_context_cap=30,candidate_inspections=len(packet['records']),subquestions=2)
    if (run/'protocol.json').exists():assert load(run/'protocol.json')==request_protocol
    else:native.write(run/'protocol.json',request_protocol)
    native.OUT=run;native.command=command;upstream=Upstream(SOURCE)
    def invoke(job,prompt,payload,files):
        folder=run/'inputs'/job;folder.mkdir(parents=True,exist_ok=True)
        if (folder/'input.json').exists():assert load(folder/'input.json')==payload
        else:native.write(folder/'input.json',payload)
        for name,src in files.items():
            dest=folder/name
            if dest.exists():assert native.sha(dest)==native.sha(src)
            else:shutil.copyfile(src,dest)
        call=run/'calls'/job
        if not (call/'started.json').exists():
            starts=list((run/'calls').glob('*/started.json'))
            if len(starts)>=max_calls:raise RuntimeError('Attempt cap reached')
            last=max((load(p)['started_unix'] for p in starts),default=0)
            while time.time()<last+15:time.sleep(min(5,last+15-time.time()))
        # native.call refuses to repeat any started call lacking a validated return.
        receipt=native.call(job,folder,prompt+ENVELOPE)
        print(json.dumps(dict(case=case,job=job,tools_used=receipt['tools_used'])),flush=True)
        return receipt['response']
    with (run/'runner.lock').open('w') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (run/'selection.json').exists():print('Already complete; no calls');return
        result=run_lancer(upstream,packet['question'],packet['table'],packet['records'],invoke,
            cap=30,n_subquestions=2,max_calls=max_calls,aggregation='sum')
        native.write(run/'selection.json',result)
        print(json.dumps(dict(selected=result['actual_selected'],calls=result['selection_calls'],
            inspected=result['unique_candidate_inspections'])),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--case',type=int,required=True,choices=range(1,5))
    p.add_argument('--max-calls',type=int,required=True);a=p.parse_args();main(a.case,a.max_calls)
