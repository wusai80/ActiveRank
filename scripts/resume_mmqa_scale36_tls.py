"""One recorded retry for a zero-event TLS failure; never resample an output."""
import argparse
import json
from pathlib import Path
import mmqa_single_grok_scale36 as run
import resume_mmqa_scale36 as previous

OUT=run.OUT
JOB='S28O1'
AMENDMENT=OUT/'protocol-amendment-empty-tls.json'
ARCHIVE=OUT/'transport-attempt-archive'/(JOB+'-empty-tls-1')
TLS_ERROR='Error: [aborted] Client network socket disconnected before secure TLS connection was established'
BASE_CALL=run.transport.call
BASE_FINISH=previous.finish_reports


def validate_empty_tls(folder):
    assert not (folder/'validated.json').exists(), 'Never retry an accepted response'
    assert (folder/'stdout.jsonl').read_bytes()==b'', 'Any event/output disqualifies this retry'
    assert (folder/'stderr.txt').read_text().strip()==TLS_ERROR, 'Not the declared TLS failure'
    failure=run.load(folder/'failed.json')
    assert failure['error']=='CLI exit 1'
    assert (folder/'started.json').exists()


def attempt_count(root):
    return len(list((root/'calls').glob('*/started.json')))+len(list((root/'transport-attempt-archive').glob('*/started.json')))


def capped_call(job,workspace,prompt,reader=False):
    if not (OUT/'calls'/job/'started.json').exists():
        assert attempt_count(OUT)<run.load(OUT/'protocol.json')['max_calls'], 'Original total attempt cap exhausted'
    return BASE_CALL(job,workspace,prompt,reader)


def prepare():
    previous.verify_amendment();assert not AMENDMENT.exists() and not ARCHIVE.exists()
    folder=OUT/'calls'/JOB;validate_empty_tls(folder)
    assert all((f.parent/'validated.json').exists() or (f.parent/'failed.json').exists()
               for f in (OUT/'calls').glob('*/started.json')), 'Wait for active calls'
    block=OUT/'transport-blocks'/(JOB+'.json')
    assert run.load(block)['error']=='CLI exit 1'
    index=run.load(OUT/'job-index'/(JOB+'.json'))
    assert run.tree(Path(index['workspace']))==index['input_hashes']
    run.write(AMENDMENT,{'job':JOB,'code_sha256':run.sha(Path(__file__)),
        'previous_amendment_sha256':run.sha(previous.AMENDMENT),
        'original_attempt_hashes':run.tree(folder),'original_block_sha256':run.sha(block),
        'original_attempt_archive':str(ARCHIVE),'attempts_before_retry':attempt_count(OUT),
        'maximum_extra_transport_attempts':1,'total_attempt_cap_including_failed_attempt':run.load(OUT/'protocol.json')['max_calls'],
        'basis':'CLI exited1 before secure TLS establishment, stdout exactly0bytes and no events/model output. Retry same frozen job once; no output selection, repair, or prompt changes. Local evidence does not independently establish provider billing.',
        'protocol_deviation':'Original no-retry rule amended explicitly before retry. Both failed connection and new attempt remain in total cost ledger. Any repeated failure stops; no second automatic retry.',
        'coverage_evaluation_started':False})
    ARCHIVE.parent.mkdir(parents=True,exist_ok=True);folder.rename(ARCHIVE)
    target=OUT/'resolved-transport-blocks'/(JOB+'-empty-tls-1.json');block.rename(target)
    assert run.tree(ARCHIVE)==run.load(AMENDMENT)['original_attempt_hashes']
    previous.status({'status':'ready_to_resume','amendments':[previous.AMENDMENT.name,AMENDMENT.name],
                     'total_attempts':attempt_count(OUT),'new_inference_calls':0})
    print(json.dumps({'retry_job':JOB,'prior_attempts':attempt_count(OUT),'archived_empty_connection':True}),flush=True)


def finish_reports():
    amendment=run.load(AMENDMENT)
    assert run.tree(ARCHIVE)==amendment['original_attempt_hashes']
    receipt=run.load(OUT/'calls'/JOB/'validated.json')
    assert attempt_count(OUT)<=amendment['total_attempt_cap_including_failed_attempt']
    run.write(OUT/'transport-retry-audit.json',{'amendment':AMENDMENT.name,
        'empty_tls_failures':1,'transport_retries':1,'repeated_valid_model_outputs':0,
        'retry_job':JOB,'retry_trace_sha256':receipt['trace_sha256'],
        'total_attempts_including_empty_connection':attempt_count(OUT),
        'model_response_receipts':len(list((OUT/'calls').glob('*/validated.json'))),
        'note':'execution-audit.json retries=0 is the frozen core runner field; this amendment audit supersedes it for transport retries. No accepted model response was resampled.'})
    BASE_FINISH()


def resume():
    previous.verify_amendment();amendment=run.load(AMENDMENT)
    assert run.sha(Path(__file__))==amendment['code_sha256']
    assert run.sha(previous.AMENDMENT)==amendment['previous_amendment_sha256']
    assert run.tree(ARCHIVE)==amendment['original_attempt_hashes']
    run.transport.call=capped_call;previous.finish_reports=finish_reports
    previous.resume()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['prepare','resume'])
    globals()[parser.parse_args().command]()
