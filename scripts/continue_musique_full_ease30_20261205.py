"""Resume the already audited recovery with the verified text-runtime path repair."""
from pathlib import Path
import sys
sys.path[:0]=[str(Path(__file__).resolve().parents[1]),str(Path(__file__).resolve().parent)]
import resume_musique_full_ease30_20261205 as recovery
import musique_runtime_20261205 as runtime
run=recovery.run

if __name__=='__main__':
    runtime.repair_optional_dependency_path()
    proof=run.load(run.OUT/'runtime-repair-verification.json')
    assert run.sha(Path(runtime.__file__))==proof['helper_sha256']
    assert len(proof['test_cases'])==10 and all(r['max_abs_difference']==0 for r in proof['test_cases'])
    recovery.audit_archive();run.verify=recovery.verified_budget
    run.save(run.OUT/'runtime-continuation.json',dict(script_sha256=run.sha(Path(__file__)),
        verification_sha256=run.sha(run.OUT/'runtime-repair-verification.json'),
        transport_amendment_sha256=run.sha(run.OUT/'transport-recovery-20261205.json'),
        reason='Optional dependency path repair only; retained all completed model outputs; no repeat of M27P.'))
    try:
        run.run(workers=1)
        for job in recovery.FAILED:
            assert run.load(run.OUT/'transport-failure-archive'/job/'request.json')==run.load(run.OUT/'calls'/job/'request.json')
        recovery.verified_budget()
    except Exception as e:
        run.status('blocked',error=repr(e),recovery='verified runtime path and two manually audited transport retries only')
        raise
