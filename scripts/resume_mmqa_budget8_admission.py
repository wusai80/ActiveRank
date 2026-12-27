"""One explicit retry after empty model-admission failure and availability check."""
import subprocess
import mmqa_corrected_common_budget8 as a


def main():
    a.bind();e=a.e;e.verify();job='470e2eb2f4e0c35e6002';folder=a.OUT/'calls'/job
    expected=f'Cannot use this model: {e.transport.MODEL}. Available models:'
    assert (folder/'failed.json').exists() and not (folder/'validated.json').exists()
    assert (folder/'stdout.jsonl').read_bytes()==b'' and (folder/'stderr.txt').read_text().strip()==expected
    target=a.OUT/'failed-admission'/job;assert not target.exists()
    result=subprocess.run([e.transport.CLI,'--list-models'],capture_output=True,text=True,timeout=60)
    stdout=a.OUT/'model-availability.stdout.txt';stderr=a.OUT/'model-availability.stderr.txt'
    with stdout.open('x') as f:f.write(result.stdout)
    with stderr.open('x') as f:f.write(result.stderr)
    available=any(line.startswith(e.transport.MODEL+' - ') for line in result.stdout.splitlines())
    a.save(a.OUT/'model-availability.json',{'command':'cursor-agent --list-models','returncode':result.returncode,'same_model':e.transport.MODEL,
        'available':available,'stdout_sha256':e.sha(stdout),'stderr_sha256':e.sha(stderr),'model_inference_call':False})
    assert result.returncode==0 and available,'Exact original model must be listed before retry'
    hashes={p.name:e.sha(p) for p in folder.iterdir()}
    a.save(a.OUT/'protocol-amendment-model-admission.json',{'reason':'CLI rejected model selection with empty available-model list and zero event bytes. Original batch stopped and drained. Exact same model is listed by a fresh read-only availability check.',
        'job_id':job,'failed_artifact_hashes':hashes,'explicit_retry_limit':1,'same_prompt_model_input':True,
        'preserve_completed_outcomes':True,'total_attempt_cap_including_all_failure_types':80,'resume_script_sha256':e.sha(__file__)})
    target.parent.mkdir(parents=True,exist_ok=True);folder.rename(target)
    original=a.call;accounted=False
    def call(job,prompt):
        nonlocal accounted
        with a.LOCK:
            if not accounted:a.ATTEMPTS+=1;accounted=True
        return original(job,prompt)
    a.call=call
    a.run()


if __name__=='__main__':main()
