import json
from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import mmqa_gpt_http_resume as transport


def fixture():
    p=transport.OUT/'calls/S02O1/stdout.jsonl'
    return [json.loads(s) for s in p.read_text().splitlines() if s.strip()]


def test_retains_single_original_response():
    data=fixture();kept=transport.recovered_events(data)
    assert len(data)-len(kept)==5
    assert [e for e in kept if e.get('item',{}).get('type')=='agent_message']==[e for e in data if e.get('item',{}).get('type')=='agent_message']


def test_does_not_discard_errors_after_partial_generation():
    data=fixture();position=next(i for i,e in enumerate(data) if e.get('type')=='error')
    data.insert(position,{'type':'item.completed','item':{'type':'agent_message','id':'partial','text':'partial answer'}})
    with pytest.raises(AssertionError):transport.recovered_events(data)


def test_unknown_error_not_filtered():
    data=fixture();position=next(i for i,e in enumerate(data) if e.get('type')=='error')
    data[position]['message']='quota exceeded'
    with pytest.raises(AssertionError):transport.recovered_events(data)


def test_only_network_configuration_changes_in_command():
    work=Path('/private/tmp/check');images=[work/'I01.png',work/'I02.png']
    old=transport.BASE_COMMAND(work,images);new=transport.command(work,images)
    assert new[:len(old)-1]==old[:-1] and new[-1]==old[-1]
    assert 'model_providers.openai_https.supports_websockets=false' in new
    assert 'model_providers.openai_https.request_max_retries=0' in new
    assert 'model_providers.openai_https.stream_max_retries=0' in new
    assert new[new.index('--model')+1]=='gpt-6-astra'
