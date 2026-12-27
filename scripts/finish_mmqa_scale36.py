"""Complete this one already-started experiment; no new inference or retries."""
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'outputs/mmqa-single-grok-scale36-20261122'
STATUS = OUT/'completion-status.json'
LOG = OUT.parent/(OUT.name+'-evaluation.log')


def status(obj):
    temporary = OUT/'completion-status.tmp'
    temporary.write_text(json.dumps(dict(obj,updated_unix=time.time()),ensure_ascii=False,indent=2)+'\n')
    temporary.replace(STATUS)


def main():
    deadline = time.monotonic()+5*60*60
    while not (OUT/'inference-complete.json').exists():
        blocks = sorted((OUT/'transport-blocks').glob('*.json'))
        if blocks:
            status({'status':'blocked','block_records':[str(p) for p in blocks],
                    'evaluation_started':False,'pending_are_not_model_failures':True})
            print('Inference blocked; no scoring or retry.',flush=True);return
        if time.monotonic()>deadline:
            status({'status':'completion_watcher_timed_out','evaluation_started':False,
                    'inference_not_terminated':True})
            print('Completion watcher timed out; inference left intact.',flush=True);return
        time.sleep(15)
    if not (OUT/'delivery-manifest.json').exists():
        with LOG.open('x') as log:
            result=subprocess.run([sys.executable,str(ROOT/'scripts/mmqa_single_grok_scale36.py'),'evaluate'],
                                  cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        if result.returncode:
            status({'status':'evaluation_error','exit_code':result.returncode,
                    'log':str(LOG),'inference_complete':True})
            print('Inference complete; evaluator requires inspection.',flush=True);return
    import mmqa_single_grok_scale36 as run
    manifest=run.load(OUT/'delivery-manifest.json')
    for name,digest in manifest.items():assert run.sha(OUT/name)==digest,name
    status({'status':'complete','inference_complete':True,'evaluation_complete':True,
            'report_manifest':'delivery-manifest.json','verified_files':len(manifest),
            'evaluation_log_sha256':run.sha(LOG)})
    pointer=ROOT/'configs/mmqa-current-workflow.json';value=json.loads(pointer.read_text())
    value.update(latest_single_llm_scale='outputs/mmqa-single-grok-scale36-20261122/interpretation.json',
                 latest_single_llm_scale_status='Complete36 single-Grok B12 paired static/rethink/dynamic; see frozen coverage, fallback and cost results. Direct resource disjointness only, not new connected-group generalization.',
                 latest_single_llm_scale_manifest='outputs/mmqa-single-grok-scale36-20261122/delivery-manifest.json')
    pointer.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
    print('Inference and evaluation complete; report files verified.',flush=True)


if __name__=='__main__':main()
