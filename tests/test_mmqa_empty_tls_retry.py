from pathlib import Path
import json
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import resume_mmqa_scale36_tls as retry


def fixture(tmp_path):
    folder=tmp_path/'call';folder.mkdir()
    (folder/'stdout.jsonl').write_bytes(b'')
    (folder/'stderr.txt').write_text(retry.TLS_ERROR+'\n')
    (folder/'failed.json').write_text(json.dumps({'error':'CLI exit 1','wall_seconds':3.7}))
    (folder/'started.json').write_text('{}')
    return folder


def test_exact_empty_tls_connection_eligible(tmp_path):
    retry.validate_empty_tls(fixture(tmp_path))


@pytest.mark.parametrize('change',['event','accepted','other_error'])
def test_no_retry_for_output_or_other_failure(tmp_path,change):
    folder=fixture(tmp_path)
    if change=='event':(folder/'stdout.jsonl').write_text('{"type":"system"}\n')
    elif change=='accepted':(folder/'validated.json').write_text('{}')
    else:(folder/'stderr.txt').write_text('quota exceeded')
    with pytest.raises(AssertionError):retry.validate_empty_tls(folder)


def test_archived_failures_count_toward_attempt_cap(tmp_path,monkeypatch):
    monkeypatch.setattr(retry,'OUT',tmp_path)
    (tmp_path/'protocol.json').write_text('{"max_calls":2}')
    for p in [tmp_path/'calls/old',tmp_path/'transport-attempt-archive/failed']:
        p.mkdir(parents=True);(p/'started.json').write_text('{}')
    called=[];monkeypatch.setattr(retry,'BASE_CALL',lambda *a:called.append(a))
    with pytest.raises(AssertionError):retry.capped_call('new',tmp_path,'',True)
    assert not called
    retry.capped_call('old',tmp_path,'',True)
    assert len(called)==1
