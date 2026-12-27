"""Kimi App K3.1 Pro allocator-only replication, using frozen Grok-era queues.

The app is operated only through CUA. This script prepares public input packets,
validates app-written results, and evaluates locked allocations locally.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from activeprobe.mmqa_parameter_contract import parse_parameters
from activeprobe.mmqa_conditioned_adapter import archived_preview, fixed_parameters
from activeprobe.conditioned_retrieval_plan import plan_static
import mmqa_coverage_expansion12 as parent

SOURCE=parent.OUT
OUT=ROOT/'outputs/mmqa-kimi-pro-coverage12-20261120'
CONFIG=parent.CONFIG


def load(path): return json.loads(path.read_text())
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x') as f:
        json.dump(value,f,ensure_ascii=False,indent=2);f.write('\n')


def tree(path):
    return {str(p.relative_to(path)):sha(p) for p in path.rglob('*') if p.is_file()}


def prepare():
    assert not OUT.exists()
    for name,digest in load(SOURCE/'report-delivery-manifest.json').items():
        assert sha(SOURCE/name)==digest,name
    original=load(SOURCE/'protocol.json')
    jobs=[]
    for index,q in enumerate(original['questions'],1):
        qid=q['qid']; job=f'K{index:02d}'; folder=OUT/'jobs'/job
        folder.mkdir(parents=True)
        prior=load(SOURCE/'parameters'/f'{qid}.json')
        oldwork=parent.WORK/prior['job_id']
        expected=load(SOURCE/'workspace-locks'/f"{prior['job_id']}.json")
        for name,digest in expected.items():
            assert sha(oldwork/name)==digest
            shutil.copyfile(oldwork/name,folder/name)
            assert sha(folder/name)==digest
        images=sorted(name for name in expected if name.endswith('.png'))
        assert images==['I01.png','I02.png']
        instruction=original['parameter_prompt']+f'''

APP TRANSPORT EXCEPTION: Use the built-in file reader to read this entire
instruction and input.json. Visually open BOTH original PNGs listed below using
the built-in image reader. Relative filenames in input.json resolve in this
packet directory. No shell, code execution, OCR, browser, search, memories,
other tasks, delegation, or other files. No edits to any input. This is one
isolated model decision; do not run a separate model or external program.

Only permitted reads:
{folder/'instruction.txt'}
{folder/'input.json'}
{folder/'I01.png'}
{folder/'I02.png'}

The only exception to the no-writing rule is saving TWO final files using the
built-in file writer, each exactly once after checking the required fields:
1. {folder/'visual-receipt.json'}: JSON with exactly an images array of two
objects, each with image_id (I01 or I02) and visible_observation (a short,
concrete description of visible shapes, colors or objects, at most25 words).
No guessed identity, relevance score, utility score, answer or hidden content.
This receipt documents pixel access and is never an input to allocation.
2. {folder/'result.json'}: exactly the parameter-response JSON specified above,
with no added receipt fields or prose. Do not output the actual QA answer.

Do not read any other files or directories. Write outputs only in this packet
directory. Final chat message: identify the two files written, without an answer.
'''
        (folder/'instruction.txt').write_text(instruction)
        request=(f'Run isolated budget-parameter packet {job} in this fresh task using K3.1 Pro. '
                 f'Read ONLY {folder/"instruction.txt"} in full, then its allowlisted input.json '
                 'and both PNGs. Follow the instruction exactly. Use built-in file/image '
                 'readers and the two permitted final file writes only; no shell, web, code, '
                 'other files, prior tasks, memories or delegation. Do not answer the QA question. '
                 'Save the requested visual-receipt.json and result.json once each.')
        (folder/'launch.txt').write_text(request+'\n')
        jobs.append({'job':job,'qid':qid,'question':q['question'],'gate':index<=2,
                     'source_parameter_job':prior['job_id'],'folder':str(folder),
                     'frozen_inputs':tree(folder)})
    protocol={'model_ui_label':'K3.1 Pro','channel':'Local Kimi App Work, fresh task per question',
        'questions':original['questions'],'jobs':jobs,'max_tasks':12,'max_attempts':12,
        'gate':'First two in frozen parent order: verify both original images visibly read and strict parameter schema valid. Gate uses transport/schema only, never support coverage or answer accuracy. No semantic repair or output-dependent resampling.',
        'scope':'Allocator-only model substitution on the same12 already exposed questions. Needs, queries, rankings and metadata remain frozen products of prior Grok stages. Not end-to-end Kimi, not12 new unique queries, not held out.',
        'comparison':'Kimi semantic state with default parameters versus Kimi semantic state with Kimi parameters; both compared to needs-uniform4+4 on same queues. Prior Grok pair is descriptive cross-transport reference.',
        'constants':'Unchanged corrected static planner, equal-weight untrained head, cap8, initial2+2; C01 and bounded native metadata outside raw cap; no answer reader or dynamic feedback.',
        'transport_difference':'App local-file reading/writing plus visual access receipt. UI receipts cannot provide the same exhaustive tool/session/token audit as Cursor CLI; do not claim pure model-only causality or exact token cost.',
        'failure':'No regeneration or repair. Completed result schema failure remains failed. App transport/blocking failures recorded separately; unrun questions remain pending/not_run rather than fabricated failures or successes.',
        'labels':'No official answers/support labels in packets. Score only after inference/allocation files are frozen.',
        'source_manifest':str(SOURCE/'report-delivery-manifest.json'),
        'source_manifest_sha256':sha(SOURCE/'report-delivery-manifest.json'),
        'code':{str(p):sha(p) for p in [Path(__file__),CONFIG,ROOT/'activeprobe/mmqa_parameter_contract.py',
            ROOT/'activeprobe/mmqa_conditioned_adapter.py',ROOT/'activeprobe/conditioned_prefix_budget.py',
            ROOT/'activeprobe/conditioned_retrieval_plan.py',Path(parent.__file__)]}}
    write(OUT/'protocol.json',protocol)
    write(OUT/'prepared-manifest.json',tree(OUT))
    print(json.dumps({'prepared':12,'gate_jobs':['K01','K02'],'model':'K3.1 Pro','reader_calls':0}))


def verify_inputs():
    p=load(OUT/'protocol.json')
    for filename,digest in p['code'].items(): assert sha(Path(filename))==digest,filename
    assert sha(Path(p['source_manifest']))==p['source_manifest_sha256']
    for job in p['jobs']:
        folder=Path(job['folder'])
        for filename,digest in job['frozen_inputs'].items(): assert sha(folder/filename)==digest,(job['job'],filename)
    return p


def collect():
    p=verify_inputs(); ranks=load(SOURCE/'rankings.json');aff=load(SOURCE/'affinity-traces-no-labels.json')
    config=load(CONFIG);status=[]
    for job in p['jobs']:
        key,qid=job['job'],job['qid']; folder=Path(job['folder'])
        result=folder/'result.json'; receipt=folder/'visual-receipt.json'
        report=OUT/'validated'/f'{key}.json'; failure=OUT/'failures'/f'{key}.json'
        if report.exists():
            r=load(report)
            assert sha(result)==r['response_sha256'] and sha(receipt)==r['visual_receipt_sha256']
            status.append({'job':key,'status':'valid','quotas':{a:v['plan'].get('quotas') for a,v in r['plans'].items()}})
            continue
        if failure.exists(): status.append(load(failure));continue
        # The caller collects only after the UI confirms this task completed.
        completed=OUT/'ui-completions'/f'{key}.json'
        if not completed.exists():
            status.append({'job':key,'status':'awaiting_ui_completion','result_exists':result.exists(),'receipt_exists':receipt.exists()});continue
        try:
            assert result.exists() and receipt.exists(),'Completed task missing required outputs'
            raw=load(receipt)
            assert set(raw)=={'images'} and len(raw['images'])==2
            assert {r['image_id'] for r in raw['images']}=={'I01','I02'}
            for row in raw['images']:
                assert set(row)=={'image_id','visible_observation'}
                assert isinstance(row['visible_observation'],str) and row['visible_observation'].strip()
            data=load(folder/'input.json');response=load(result)
            preview=archived_preview(data,ranks[qid],aff[qid])
            state,params=parse_parameters(data,response,preview,config)
            plans={}
            for arm,values in [('fixed',fixed_parameters(state)),('kimi_parameters',params)]:
                plan=plan_static(state,values,preview,config)
                plans[arm]={'parameters':values,'plan':plan}
                if plan['action']!='review':
                    quota=plan['quotas'];assert min(quota.values())>=2 and sum(quota.values())<=8
                    plans[arm]['selected_ids']=ranks[qid]['text'][:quota['text']]+ranks[qid]['image_clip'][:quota['image']]
            write(report,{'job':key,'qid':qid,'response_sha256':sha(result),'visual_receipt_sha256':sha(receipt),
                'state':state,'preview':preview,'plans':plans,'visual_receipt':raw})
            status.append({'job':key,'status':'valid','quotas':{a:v['plan'].get('quotas') for a,v in plans.items()}})
        except Exception as exc:
            record={'job':key,'qid':qid,'status':'failed','error_type':type(exc).__name__,'error':str(exc)}
            write(failure,record);status.append(record)
    (OUT/'collection-status.json').write_text(json.dumps(status,indent=2)+'\n')
    print(json.dumps(status,ensure_ascii=False))


def evaluate():
    p=verify_inputs()
    assert (OUT/'gate.json').exists() and load(OUT/'gate.json')['passed']
    status=load(OUT/'collection-status.json')
    assert len(status)==12 and all(r['status'] in ('valid','failed') for r in status)
    write(OUT/'inference-lock.json',tree(OUT))
    qs={q['qid']:q for q in parent.records(parent.DEV)}
    ranks=load(SOURCE/'rankings.json');rows=[];paired=[]
    for job in p['jobs']:
        key,qid=job['job'],job['qid']
        file=OUT/'validated'/f'{key}.json';plans=load(file)['plans'] if file.exists() else {}
        for arm in ('need_uniform_4_4','fixed','kimi_parameters'):
            plan=plans.get(arm,{}).get('plan',{})
            quota={'text':4,'image':4} if arm=='need_uniform_4_4' else plan.get('quotas') if plan.get('action')!='review' else None
            rows.append({'job':key,'qid':qid,'arm':arm,'quotas':quota,**parent.coverage(qs[qid],ranks[qid],quota)})
        a,b=rows[-2:];valid=a['covered'] is not None and b['covered'] is not None
        paired.append({'job':key,'qid':qid,'comparable':valid,'quota_changed':a['quotas']!=b['quotas'] if valid else None,
            'gain':valid and b['covered'] and not a['covered'],'loss':valid and a['covered'] and not b['covered']})
    summary={'model':'K3.1 Pro (Kimi App UI label)','assigned':12,
        'arms':{arm:parent.summarize([r for r in rows if r['arm']==arm]) for arm in ('need_uniform_4_4','fixed','kimi_parameters')},
        'quota_differences':sum(r['quota_changed'] is True for r in paired),'parameter_coverage_gains':sum(r['gain'] for r in paired),
        'parameter_coverage_losses':sum(r['loss'] for r in paired),
        'schema_valid':sum(r['status']=='valid' for r in status),'failures':[r for r in status if r['status']=='failed'],
        'reader_calls':0,'dynamic_feedback_tested':False,'exact_model_token_usage':None,'new_unique_questions':0,
        'scope':'12 allocator replications on frozen Grok needs and rankings; app transport differs; exposed dev sample only.'}
    write(OUT/'evaluation/results.json',rows);write(OUT/'evaluation/paired.json',paired);write(OUT/'evaluation/summary.json',summary)
    write(OUT/'delivery-manifest.json',tree(OUT));print(json.dumps(summary))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=('prepare','collect','evaluate'))
    command=parser.parse_args().command
    {'prepare':prepare,'collect':collect,'evaluate':evaluate}[command]()
