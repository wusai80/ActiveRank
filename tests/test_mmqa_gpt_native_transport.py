from copy import deepcopy
import json
from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import mmqa_gpt_native_transport as transport

TRACE=transport.ROOT/'outputs/mmqa-gpt-native-qualification-20261123/calls/vision/stdout.jsonl'


def events():return [json.loads(line) for line in TRACE.read_text().splitlines()]
def store(tmp_path,data):
    p=tmp_path/'events.jsonl';p.write_text('\n'.join(json.dumps(e) for e in data)+'\n');return p


def test_native_pixels_qualification_and_no_model_tools():
    result=transport.parse_events(TRACE)
    assert result['response']['clockwise_colors']==['yellow','green','blue','red']
    assert result['tools_used']==0 and len(result['startup_configuration_warnings'])==2


@pytest.mark.parametrize('tool',['command_execution','mcp_tool_call','web_search','file_change'])
def test_any_model_tool_rejected(tmp_path,tool):
    data=events();data.insert(-1,{'type':'item.completed','item':{'id':'extra','type':tool}})
    with pytest.raises(AssertionError):transport.parse_events(store(tmp_path,data))


def test_warning_after_turn_start_is_not_ignored(tmp_path):
    data=events();warning=data.pop(1);data.insert(-1,warning)
    with pytest.raises(AssertionError):transport.parse_events(store(tmp_path,data))


def test_unknown_startup_error_rejected(tmp_path):
    data=events();data[1]['item']['message']='provider quota exceeded'
    with pytest.raises(AssertionError):transport.parse_events(store(tmp_path,data))


def test_duplicate_model_turn_rejected(tmp_path):
    data=events();data.append(deepcopy(data[-1]))
    with pytest.raises(AssertionError):transport.parse_events(store(tmp_path,data))


def test_images_order_pinned_and_no_session_resume():
    a=transport.command(Path('/private/tmp/isolated'),[Path('/private/tmp/I01.png'),Path('/private/tmp/I02.png')])
    assert a[a.index('--image')+1]=='/private/tmp/I01.png'
    assert a.count('--image')==2 and '--ephemeral' in a and '--ignore-user-config' in a
    assert 'resume' not in a and '--dangerously-bypass-approvals-and-sandbox' not in a
    assert 'features.multi_agent=false' in a and 'features.shell_tool=false' in a


def test_core_input_byte_changes_rejected(tmp_path):
    workspace=tmp_path/'workspace';workspace.mkdir()
    (workspace/'input.json').write_text('{"images":[],"documents":[]}')
    trace=tmp_path/'trace.jsonl';trace.write_bytes(TRACE.read_bytes())
    (tmp_path/'request.json').write_text(json.dumps({'input_sha256':'not-the-input-hash'}))
    with pytest.raises(AssertionError):transport.validate_trace(trace,workspace,False)
