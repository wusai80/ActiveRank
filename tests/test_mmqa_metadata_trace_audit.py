from copy import deepcopy
import json
from pathlib import Path
import sys
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import mmqa_metadata_trace_audit as audit

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/mmqa-single-grok-scale36-20261122'


def fixture():
    events=[json.loads(line) for line in (OUT/'calls/S06D1/stdout.jsonl').read_text().splitlines() if line.strip()]
    completed=next(e for e in events if e.get('subtype')=='completed' and 'getMcpToolsToolCall' in e.get('tool_call',{}))
    descriptor=json.loads(completed['tool_call']['getMcpToolsToolCall']['result']['success']['content'])
    return events,{'server':'cursor','tool_name':'ReadLints','descriptor_sha256':audit.digest(descriptor)}


def test_exact_inert_metadata_can_be_projected_without_changing_other_events():
    events,policy=fixture();kept,count=audit.project(events,policy)
    assert count==1 and len(kept)==len(events)-2
    assert kept==[e for e in events if 'getMcpToolsToolCall' not in e.get('tool_call',{})]


@pytest.mark.parametrize('mode',['diagnostics','changed_description','other_tool','other_server','extra_context','missing_completion'])
def test_rejects_information_beyond_pinned_descriptor(mode):
    events,policy=fixture()
    pairs=[e for e in events if 'getMcpToolsToolCall' in e.get('tool_call',{})]
    done=pairs[1]['tool_call']['getMcpToolsToolCall']
    if mode in ('diagnostics','changed_description'):
        descriptor=json.loads(done['result']['success']['content'])
        if mode=='diagnostics':descriptor['diagnostics']=['outside evidence']
        else:descriptor['description']+=' outside evidence'
        done['result']['success']['content']=json.dumps(descriptor)
    elif mode in ('other_tool','other_server'):
        for e in pairs:e['tool_call']['getMcpToolsToolCall']['args']['toolName' if mode=='other_tool' else 'server']='different'
    elif mode=='extra_context':pairs[1]['tool_call']['hookAdditionalContexts']=['outside evidence']
    else:events.remove(pairs[1])
    with pytest.raises(AssertionError):audit.project(events,policy)


def validate(events,policy,tmp_path,monkeypatch):
    trace=tmp_path/'trace.jsonl';trace.write_text('\n'.join(json.dumps(e) for e in events)+'\n')
    policy_path=tmp_path/'policy.json';policy_path.write_text(json.dumps(policy))
    monkeypatch.setattr(audit,'POLICY',policy_path)
    job=json.loads((OUT/'job-index/S06D1.json').read_text())
    return audit.validate_trace(trace,Path(job['workspace']),True)


def test_original_trace_validated_without_new_inference(tmp_path,monkeypatch):
    events,policy=fixture();result=validate(events,policy,tmp_path,monkeypatch)
    assert result['opened_images']==3 and result['host_schema_audit']['metadata_events']==1
    assert result['trace_sha256']==audit.original.sha(tmp_path/'trace.jsonl')


@pytest.mark.parametrize('mode',['actual_lint_execution','outside_file_read'])
def test_real_execution_and_extra_reads_still_rejected(tmp_path,monkeypatch,mode):
    events,policy=fixture()
    if mode=='actual_lint_execution':events.insert(-1,{'type':'tool_call','subtype':'started','tool_call':{'readLintsToolCall':{'args':{}}}})
    else:
        e=next(e for e in events if 'readToolCall' in e.get('tool_call',{}))
        e['tool_call']['readToolCall']['args']['path']='/private/tmp/not-supplied.json'
    with pytest.raises(AssertionError):validate(events,policy,tmp_path,monkeypatch)
