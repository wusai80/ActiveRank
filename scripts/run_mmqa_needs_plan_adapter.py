"""Continue unchanged inference with source-demand schema and discovery isolation."""
import json
from pathlib import Path
import shutil
import mmqa_needs_plan_skill_b8 as a
from activeprobe.evidence_needs_plan_adapter import validate_needs_plan
from resume_mmqa_needs_plan_isolation import INSTALLED, HOLD, tree


def main():
    a.bind(); a.e.verify()
    assert INSTALLED.is_dir() and not HOLD.exists()
    hashes = tree(INSTALLED); assert hashes == tree(a.SKILL)
    path = a.OUT / 'protocol-amendment-no-source-demand.json'
    code = [Path(__file__).resolve(), a.ROOT / 'activeprobe/evidence_needs_plan_adapter.py']
    if not path.exists():
        existing = list((a.OUT / 'calls').glob('*/validated.json')); assert len(existing) == 6
        a.save(path, {'reason': 'The unchanged prompt permits question-given scope and pure comparison without retrieval. Empty sources therefore means no ranked-source demand, including unresolved computations. The original nonempty check and first narrow table-only compatibility were inconsistent with that prompt.',
            'rule': 'Accept an empty sources list without asserting table support. Preserve all other structural checks, including evidence citations for supported/conflicted status and consistency of source_need_ids. Whether an empty demand is justified is a semantic audit, not schema validation.',
            'timing': 'After6 clean selector outputs, before remaining10 and before any reader calls/scoring. No new inference for existing outputs.',
            'existing_outputs': {str(p.relative_to(a.OUT)): a.e.sha(p) for p in existing},
            'code': {str(p): a.e.sha(p) for p in code}})
    amendments = [a.e.load(p) for p in a.OUT.glob('protocol-amendment-*.json')]
    original_verify = a.e.verify
    def verify():
        protocol = original_verify()
        for amendment in amendments:
            for name, digest in amendment.get('code', {}).items():
                assert a.e.sha(name) == digest
            for name, digest in amendment.get('existing_outputs', {}).items():
                assert a.e.sha(a.OUT / name) == digest
            for record in amendment.get('failed_calls', []):
                folder = a.OUT / 'failed-input-scope' / record['job_id']
                assert {p.name: a.e.sha(p) for p in folder.iterdir()} == record['hashes']
        assert not INSTALLED.exists() and tree(HOLD) == hashes
        return protocol
    a.e.verify = verify; a.validate_needs_plan = validate_needs_plan
    # Revalidate and retain all6 existing outputs, including the original
    # structural receipts, without overwriting them or repeating inference.
    original_validate = a.validate_response
    def validate(response, payload):
        report = original_validate(response, payload)
        for d in (a.OUT / 'decisions').glob('*.json'):
            old = a.e.load(d)
            if old['response'] == response:
                return old['structural_validation']
        return report
    a.validate_response = validate
    shutil.move(str(INSTALLED), str(HOLD))
    try:
        a.run()
        summary = a.e.load(a.OUT / 'evaluation/summary.json')
        accounting = {'core_started_attempts': summary['started_attempts'], 'invalid_scope_attempts': 3,
            'total_started_attempts': summary['started_attempts'] + 3,
            'new_successful_selectors': 16, 'new_successful_readers': summary['new_readers'],
            'reused_readers': summary['reused_readers'], 'empty_pre_tls_failures': summary['empty_pre_tls_failures'],
            'note': 'The core summary excludes3 archived input-scope failures; this inclusive count includes them. No scope-failure output enters decisions or scoring.'}
        assert accounting['total_started_attempts'] <= 38
        a.save(a.OUT / 'inclusive-call-accounting.json', accounting)
        print(json.dumps(accounting), flush=True)
    finally:
        assert not INSTALLED.exists() and tree(HOLD) == hashes
        shutil.move(str(HOLD), str(INSTALLED)); assert tree(INSTALLED) == hashes
        a.save(a.OUT / 'skill-installation-restored.json', {'restored': True, 'path': str(INSTALLED), 'hashes': hashes})


if __name__ == '__main__':
    main()
