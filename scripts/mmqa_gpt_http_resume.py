"""Transport-only amendment; retain the one completed reconnect response."""
import argparse
import json
from pathlib import Path
import re
import shutil
import tempfile
import threading
import mmqa_single_gpt_scale36 as experiment
import mmqa_gpt_native_transport as native

OUT=experiment.OUT
AMENDMENT=OUT/'protocol-amendment-https.json'
QUAL=experiment.ROOT/'outputs/mmqa-gpt-https-qualification-20261123'
BASE_COMMAND=native.command
BASE_CALL=native.call
BASE_SUPPLEMENT=experiment.supplement
ATTEMPT_LOCK=threading.Lock()
RESERVED_ATTEMPTS=0
HTTP_FLAGS={'model_provider':'openai_https',
    'model_providers.openai_https.name':'OpenAI HTTPS',
    'model_providers.openai_https.base_url':'https://chatgpt.com/backend-api/codex',
    'model_providers.openai_https.wire_api':'responses',
    'model_providers.openai_https.supports_websockets':False,
    'model_providers.openai_https.request_max_retries':0,
    'model_providers.openai_https.stream_max_retries':0,
    'model_providers.openai_https.requires_openai_auth':True}


def command(workspace,images):
    args=BASE_COMMAND(workspace,images)
    extras=[]
    for key,value in HTTP_FLAGS.items():extras+=['-c',key+'='+json.dumps(value)]
    return args[:-1]+extras+args[-1:]


def recovered_events(events):
    """No earlier output may be discarded; only connection notices are filtered."""
    notices=[];kept=[];output_seen=False
    for e in events:
        if e.get('type')=='item.completed' and e.get('item',{}).get('type') in ('agent_message','reasoning'):
            output_seen=True
        message=e.get('message','') if e.get('type')=='error' else e.get('item',{}).get('message','')
        reconnect=e.get('type')=='error' and re.fullmatch(r'Reconnecting\.\.\. [2-5]/5 \(stream disconnected before completion: (tls handshake eof|IO error: peer closed connection without sending TLS close_notify: https://docs\.rs/rustls/latest/rustls/manual/_03_howto/index\.html#unexpected-eof)\)',message)
        fallback=e.get('type')=='item.completed' and e.get('item',{}).get('type')=='error' and message=='Falling back from WebSockets to HTTPS transport. stream disconnected before completion: IO error: Connection reset by peer (os error 54)'
        if reconnect or fallback:
            assert not output_seen,'Cannot discard a connection error after partial model output'
            notices.append(e);continue
        kept.append(e)
    assert len(notices)==5,'Unexpected reconnect record'
    assert sum(e.get('type')=='item.completed' and e.get('item',{}).get('type')=='agent_message' for e in kept)==1
    return kept


def validate_trace(path,workspace,reader):
    request=json.loads((path.parent/'request.json').read_text());raw=(workspace/'input.json').read_text();data=json.loads(raw)
    names=[r['file'] for r in data['images']]
    assert request['input_text']==raw and request['input_sha256']==native.sha(workspace/'input.json')
    assert request['attachment_order']==names and len(names)==len(set(names))
    assert request['image_hashes']=={n:native.sha(workspace/n) for n in names}
    expected=command(workspace,[workspace/n for n in names]);legacy=BASE_COMMAND(workspace,[workspace/n for n in names])
    if request['command']!=expected:
        amendment=json.loads(AMENDMENT.read_text())
        assert request['command']==legacy and native.sha(path) in amendment['legacy_traces'].values()
    if AMENDMENT.exists() and native.sha(path)==json.loads(AMENDMENT.read_text())['recovered_trace_sha256']:
        events=[json.loads(s) for s in path.read_text().splitlines() if s.strip()]
        kept=recovered_events(events)
        with tempfile.TemporaryDirectory(prefix='activerank-gpt-reconnect-audit-') as folder:
            temp=Path(folder)/'trace.jsonl';temp.write_text('\n'.join(json.dumps(e) for e in kept)+'\n')
            result=native.parse_events(temp)
        result['trace_sha256']=native.sha(path)
        result['reconnect_audit']={'client_reported_retries':5,'https_fallback':True,'one_complete_model_output':True,'application_resubmissions':0}
    else:result=native.parse_events(path)
    obj=result['response']
    if reader:
        assert isinstance(obj.get('answers'),list) and all(isinstance(s,str) for s in obj['answers'])
        assert isinstance(obj.get('insufficient_evidence'),bool) and isinstance(obj.get('evidence_ids'),list)
        assert set(obj['evidence_ids'])<={d['id'] for d in data['documents']+data['images']}
    result.update(opened_images=len(names),image_access_evidence='Frozen native attachments; not a tool-open event.')
    return result


def bind():
    experiment.bind();native.command=command;native.validate_trace=validate_trace


def capped_call(job,workspace,prompt,reader=False):
    global RESERVED_ATTEMPTS
    with ATTEMPT_LOCK:
        if not (OUT/'calls'/job/'started.json').exists():
            assert RESERVED_ATTEMPTS+5<288,'Total cap includes five prior client retries'
            RESERVED_ATTEMPTS+=1
    return BASE_CALL(job,workspace,prompt,reader)


def qualify():
    QUAL.mkdir(exist_ok=False)
    prior=json.loads((experiment.QUAL/'protocol.json').read_text())
    workspace=Path('/private/tmp/activerank-gpt-https-qualification-20261123');workspace.mkdir(exist_ok=False)
    shutil.copyfile(Path(prior['workspace'])/'I01.png',workspace/'I01.png')
    shutil.copyfile(Path(prior['workspace'])/'input.json',workspace/'input.json')
    native.OUT=QUAL
    native.write(QUAL/'protocol.json',{'model':native.MODEL,'flags':HTTP_FLAGS,'max_calls':1,
        'code_sha256':native.sha(Path(__file__)),'workspace':str(workspace),'expected':prior['expected_clockwise'],
        'docs':'https://learn.chatgpt.com/docs/config-file/config-reference'})
    receipt=native.call('vision',workspace,'This is a vision transport check. Return only JSON with clockwise_colors (four color strings) and viewed_pixels (boolean). Inspect the image directly. No tools.',False)
    assert receipt['response']=={'clockwise_colors':prior['expected_clockwise'],'viewed_pixels':True}
    native.write(QUAL/'passed.json',{'passed':True,'trace_sha256':receipt['trace_sha256'],'model':native.MODEL,'code_sha256':native.sha(Path(__file__))})
    print('HTTPS native vision check passed.',flush=True)


def prepare():
    experiment.engine.verify();assert not AMENDMENT.exists()
    qualification=json.loads((QUAL/'passed.json').read_text());assert qualification['passed']
    assert qualification['code_sha256']==native.sha(Path(__file__))
    trace=OUT/'calls/S02O1/stdout.jsonl'
    recovered_events([json.loads(s) for s in trace.read_text().splitlines() if s.strip()])
    native.write(AMENDMENT,{'code_sha256':native.sha(Path(__file__)),'flags':HTTP_FLAGS,
        'qualification_sha256':native.sha(QUAL/'passed.json'),
        'recovered_trace_sha256':native.sha(trace),
        'legacy_traces':{f.parent.name:native.sha(f) for f in (OUT/'calls').glob('*/stdout.jsonl')},
        'change':'Switch subsequent requests to HTTPS, disable provider request/stream retries. Same model, effort, native input bytes, prompts and algorithm. Retain original S02O1 single complete response after5client reconnections; no application resubmission.',
        'protocol_deviation':'Initial no-retry accounting did not disable the CLI five bounded transport retries. Record them explicitly; no accepted response was resampled. Parser amendment applies only to the pinned original S02O1 trace.',
        'timing':'Before first2 gate, no coverage scoring; prior9 outputs retained.',
        'qualification_calls_total':2,'separate_local_config_preflight_failures':1,
        'benchmark_call_cap_including_five_client_retries':288,
        'maximum_benchmark_cli_calls':283,'repeated_valid_responses':0})
    checked=0
    for f in (OUT/'calls').glob('*/stdout.jsonl'):
        j=experiment.load(OUT/'job-index'/(f.parent.name+'.json'))
        result=validate_trace(f,Path(j['workspace']),True)
        if (f.parent/'validated.json').exists():
            assert result['response']==experiment.load(f.parent/'validated.json')['response']
        else:
            assert f.parent.name=='S02O1';result['wall_seconds']=experiment.load(f.parent/'failed.json')['wall_seconds']
            native.write(f.parent/'validated.json',result)
            native.write(f.parent/'resolution.json',{'amendment':AMENDMENT.name,'new_calls':0,'original_failure_retained':True})
        checked+=1
    block=OUT/'transport-blocks/S02O1.json';archive=OUT/'resolved-transport-blocks/S02O1.json';archive.parent.mkdir(parents=True,exist_ok=True);block.rename(archive)
    experiment.status({'status':'ready_to_resume','amendment':AMENDMENT.name,'traces_checked':checked})
    print(json.dumps({'original_traces_audited':checked,'benchmark_resubmissions':0}),flush=True)


def supplement():
    native.write(OUT/'https-transport-audit.json',{'amendment':AMENDMENT.name,
        'qualification_calls':2,'benchmark_cli_calls':len(list((OUT/'calls').glob('*/started.json'))),
        'client_reported_stream_retries':5,'application_resubmissions':0,'repeated_valid_model_outputs':0,
        'correction':'This report supersedes the frozen base fields qualification_calls=1 and retries=0: there were2 separate qualification calls and5 initial CLI transport retries, but0 application resubmissions. Subsequent provider retries explicitly disabled.'})
    BASE_SUPPLEMENT()


def resume():
    global RESERVED_ATTEMPTS
    amendment=json.loads(AMENDMENT.read_text());assert native.sha(Path(__file__))==amendment['code_sha256']
    assert native.sha(QUAL/'passed.json')==amendment['qualification_sha256']
    RESERVED_ATTEMPTS=len(list((OUT/'calls').glob('*/started.json')))
    native.call=capped_call
    experiment.supplement=supplement
    experiment.run()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['qualify','prepare','resume'])
    args=parser.parse_args();bind();globals()[args.command]()
