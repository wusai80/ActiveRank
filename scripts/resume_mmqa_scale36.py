"""Resume the original frozen experiment using an explicit trace-audit amendment."""
import argparse
import json
from pathlib import Path
import time
import mmqa_single_grok_scale36 as run
import mmqa_metadata_trace_audit as audit

OUT=run.OUT
AMENDMENT=OUT/'protocol-amendment-host-schema.json'


def status(value):
    f=OUT/'completion-status.json'
    if f.exists():
        archive=OUT/'status-history'/(str(time.time_ns())+'.json')
        archive.parent.mkdir(parents=True,exist_ok=True);f.rename(archive)
    if value is not None:run.write(f,dict(value,updated_unix=time.time()))


def verify_amendment():
    run.verify();amendment=run.load(AMENDMENT)
    for name,digest in amendment['code_and_policy'].items():assert run.sha(name)==digest,name
    assert run.sha(OUT/'protocol.json')==amendment['original_protocol_sha256']
    run.transport.validate_trace=audit.validate_trace
    run.transport.OUT=OUT
    return amendment


def prepare():
    run.verify();assert not AMENDMENT.exists()
    job='S06D1';trace=OUT/'calls'/job/'stdout.jsonl'
    events=[json.loads(line) for line in trace.read_text().splitlines() if line.strip()]
    found=[e['tool_call']['getMcpToolsToolCall'] for e in events if e.get('type')=='tool_call'
           and e.get('subtype')=='completed' and 'getMcpToolsToolCall' in e.get('tool_call',{})]
    assert len(found)==1
    descriptor=json.loads(found[0]['result']['success']['content'])
    run.write(audit.POLICY,{'server':'cursor','tool_name':'ReadLints','descriptor':descriptor,
                          'descriptor_sha256':audit.digest(descriptor),'execution_allowed':False})
    verified=0
    for f in sorted((OUT/'calls').glob('*/started.json')):
        key=f.parent.name;j=run.load(OUT/'job-index'/(key+'.json'))
        result=audit.validate_trace(f.parent/'stdout.jsonl',Path(j['workspace']),True)
        run.audit_read(j)
        if (f.parent/'validated.json').exists():
            prior=run.load(f.parent/'validated.json')
            assert result['response']==prior['response'] and result['trace_sha256']==prior['trace_sha256']
        else:assert key==job
        verified+=1
    files=[Path(__file__),Path(audit.__file__),audit.POLICY]
    block=OUT/'transport-blocks'/(job+'.json')
    run.write(AMENDMENT,{'reason':'ReadLints tool-schema discovery returned only pinned static description/inputSchema; no lint execution, file diagnostics or extra task evidence. Strict trace policy treated this metadata as an access violation.',
        'timing':'After43 attempts, before first20 gate and before any coverage scoring; no outcome-based choice.',
        'change':'Allow only paired discovery events for this exact pinned host descriptor. All actual tools, file/pixel access, response contracts and full-input checks remain strict. Every original trace retained.',
        'not_pristine_original_protocol':True,'affected_existing_jobs':[job],
        'sensitivity':'Report results excluding any question whose trace required this schema allowance, alongside the amended all36 analysis. Preserve original strict failures as protocol deviations.',
        'unchanged':['sample','model','prompts','rankings','budgets','planner','failure-recovery','call cap','no retries','no coverage before complete'],
        'code_and_policy':{str(f):run.sha(f) for f in files},
        'original_protocol_sha256':run.sha(OUT/'protocol.json'),
        'revalidate_existing_calls':{job:run.sha(trace)},'original_block_sha256':run.sha(block),
        'existing_traces_audited':verified,'new_model_calls':0,
        'cli_resolved_path':str(Path(run.transport.CLI).resolve()),
        'cli_sha256':run.sha(Path(run.transport.CLI).resolve())})
    verify_amendment()
    j=run.load(OUT/'job-index'/(job+'.json'))
    run.transport.call(job,Path(j['workspace']),j['prompt'],True) # Revalidate exact old trace, no inference.
    archive=OUT/'resolved-transport-blocks'/block.name;archive.parent.mkdir(parents=True,exist_ok=True)
    block.rename(archive)
    assert run.sha(archive)==run.load(AMENDMENT)['original_block_sha256']
    status({'status':'ready_to_resume','original_block_retained':str(archive),
            'amendment':str(AMENDMENT),'existing_traces_verified':verified,'new_model_calls':0})
    print(json.dumps({'audited':verified,'revalidated_existing_job':job,'new_calls':0}),flush=True)


def finish_reports():
    rows=run.load(OUT/'evaluation/results.json'); affected={};comparisons={}
    for f in (OUT/'calls').glob('*/validated.json'):
        receipt=run.load(f)
        if receipt.get('host_schema_audit'):
            j=run.load(OUT/'job-index'/(f.parent.name+'.json'));affected.setdefault(j['qid'],[]).append(f.parent.name)
    for arm in run.load(OUT/'protocol.json')['arms']:
        part=[r for r in rows if r['arm']==arm and r['qid'] not in affected]
        comparisons[arm]={'n':len(part),'covered':sum(r['covered'] for r in part)}
    run.write(OUT/'protocol-deviation-sensitivity.json',{'amendment':AMENDMENT.name,
        'affected_questions_and_jobs':affected,'strict_compliant_subset':comparisons,
        'interpretation':'Original strict protocol would reject metadata-discovery calls. All36 results use explicit amended trace audit; subset removes entire affected paired questions, not just a disadvantaged arm. Descriptive sensitivity, not a pristine preregistered claim.'})
    for name,digest in run.load(OUT/'delivery-manifest.json').items():assert run.sha(OUT/name)==digest,name
    run.write(OUT/'amended-delivery-manifest.json',run.tree(OUT))
    status({'status':'complete','inference_complete':True,'evaluation_complete':True,
            'amendment':AMENDMENT.name,'report_manifest':'amended-delivery-manifest.json',
            'strict_subset_sensitivity':'protocol-deviation-sensitivity.json'})


def resume():
    verify_amendment()
    assert not list((OUT/'transport-blocks').glob('*.json'))
    status({'status':'running','amendment':AMENDMENT.name,'no_inference_retries':True})
    pointer=run.ROOT/'configs/mmqa-current-workflow.json';p=run.load(pointer)
    p['latest_single_llm_scale_status']='Resumed under explicit pinned-host-schema audit amendment;43 existing traces checked; no repeated inference. All36 scoring still pending.'
    pointer.write_text(json.dumps(p,ensure_ascii=False,indent=2)+'\n')
    try:
        if not (OUT/'inference-complete.json').exists():run.run()
        if list((OUT/'transport-blocks').glob('*.json')):
            status({'status':'blocked','amendment':AMENDMENT.name,
                    'blocks':[str(f) for f in (OUT/'transport-blocks').glob('*.json')]});return
        verify_amendment()
        # Completion status is mutable bookkeeping, not part of the locked run.
        status(None)
        run.evaluate()
        finish_reports()
        p=run.load(pointer)
        p.update(latest_single_llm_scale_status='Complete36 under explicit host-schema audit amendment; paired coverage and strict-compliant-subset sensitivity available.',
                 latest_single_llm_scale='outputs/mmqa-single-grok-scale36-20261122/interpretation.json',
                 latest_single_llm_scale_manifest='outputs/mmqa-single-grok-scale36-20261122/amended-delivery-manifest.json')
        pointer.write_text(json.dumps(p,ensure_ascii=False,indent=2)+'\n')
    except BaseException as exc:
        status({'status':'execution_error','error_type':type(exc).__name__,'error':str(exc),
                'inference_complete':(OUT/'inference-complete.json').exists()})
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['prepare','resume'])
    globals()[parser.parse_args().command]()
