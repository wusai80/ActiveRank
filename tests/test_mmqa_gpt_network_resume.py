import json
from pathlib import Path
import shutil
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import mmqa_gpt_network_resume as recovery


def fixture(tmp_path):
    source=recovery.OUT/'calls/S05O2'
    if not source.exists():source=recovery.OUT/'transport-attempt-archive/S05O2-connection-1'
    folder=tmp_path/'call';shutil.copytree(source,folder);return folder


def test_no_output_exact_connection_error_eligible(tmp_path):
    recovery.eligible(fixture(tmp_path))


@pytest.mark.parametrize('kind',['agent_message','reasoning','command_execution'])
def test_any_model_content_or_tool_prevents_retry(tmp_path,kind):
    folder=fixture(tmp_path);trace=folder/'stdout.jsonl'
    with trace.open('a') as f:f.write(json.dumps({'type':'item.completed','item':{'type':kind,'text':'partial'}})+'\n')
    with pytest.raises(AssertionError):recovery.eligible(folder)


def test_successful_response_never_retried(tmp_path):
    folder=fixture(tmp_path);(folder/'validated.json').write_text('{}')
    with pytest.raises(AssertionError):recovery.eligible(folder)


def test_other_failure_not_retried(tmp_path):
    folder=fixture(tmp_path);p=folder/'stdout.jsonl';p.write_text(p.read_text().replace(recovery.ERROR,'quota exceeded'))
    with pytest.raises(AssertionError):recovery.eligible(folder)


def test_known_client_retries_count_toward_total_cap(tmp_path,monkeypatch):
    monkeypatch.setattr(recovery,'OUT',tmp_path);monkeypatch.setattr(recovery,'ATTEMPTS',283)
    called=[];monkeypatch.setattr(recovery,'BASE_CALL',lambda *a:called.append(a))
    with pytest.raises(AssertionError):recovery.call('new',tmp_path,'',False)
    assert called==[]
