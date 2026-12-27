"""Narrow audit amendment: pinned inert host-tool schema is not task evidence.

Never permits execution of that tool, another schema, or additional file access.
Original traces and the strict transport module are left byte-for-byte intact.
"""
import hashlib
import json
from pathlib import Path
import tempfile
import mmqa_visual_reader_transport as original

STRICT_VALIDATE = original.validate_trace
POLICY = Path(__file__).resolve().parents[1]/'outputs/mmqa-single-grok-scale36-20261122/host-schema-policy.json'


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def project(events, policy):
    kept=[]; started={}; completed=set()
    for event in events:
        if event.get('type')!='tool_call' or 'getMcpToolsToolCall' not in event.get('tool_call',{}):
            kept.append(event);continue
        call=event['tool_call']; body=call['getMcpToolsToolCall']; args=body['args']
        assert [k for k in call if k.endswith('ToolCall')]==['getMcpToolsToolCall']
        assert not call.get('hookAdditionalContexts'), 'Unexpected host context'
        assert set(args)=={'server','toolName','toolCallId'}
        assert args['server']==policy['server'] and args['toolName']==policy['tool_name'], 'Unpinned tool schema'
        key=args['toolCallId']; assert isinstance(key,str) and key
        if event['subtype']=='started':
            assert key not in started and set(body)=={'args'}
            started[key]=args
        else:
            assert event['subtype']=='completed' and started.get(key)==args and key not in completed
            assert set(body)=={'args','result'} and set(body['result'])=={'success'}
            success=body['result']['success'];assert set(success)=={'content'}
            descriptor=json.loads(success['content'])
            assert set(descriptor)=={'tool','description','inputSchema'}
            assert digest(descriptor)==policy['descriptor_sha256'], 'Changed schema or extra information'
            completed.add(key)
    assert set(started)==completed, 'Incomplete schema discovery'
    return kept, len(completed)


def validate_trace(path,workspace,reader):
    events=[json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    kept,count=project(events,json.loads(POLICY.read_text()))
    if not count:return STRICT_VALIDATE(path,workspace,reader)
    # Strictly validate every remaining event with the original validator.
    with tempfile.TemporaryDirectory(prefix='activerank-trace-audit-') as folder:
        projected=Path(folder)/'trace.jsonl'
        projected.write_text('\n'.join(json.dumps(e) for e in kept)+'\n')
        result=STRICT_VALIDATE(projected,workspace,reader)
    result['trace_sha256']=original.sha(path)
    result['host_schema_audit']={'policy_sha256':original.sha(POLICY),'metadata_events':count,
        'tool_execution_permitted':False,'extra_evidence_permitted':False}
    return result
