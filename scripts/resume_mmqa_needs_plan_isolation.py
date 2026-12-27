"""Isolate the newly installed skill; repeat only audited input-scope failures."""
import json
from pathlib import Path
import shutil
import mmqa_needs_plan_skill_b8 as a
from activeprobe.evidence_needs_plan_compat import validate_needs_plan

INSTALLED = Path('/Users/wusai/.codex/skills/evidence-needs-planning')
HOLD = Path('/private/tmp/activerank-needs-plan-skill-install-hold-20261118')


def tree(path):
    return {str(p.relative_to(path)): a.e.sha(p) for p in path.rglob('*') if p.is_file()}


def main():
    a.bind(); a.e.verify()
    schema = a.e.load(a.OUT / 'protocol-amendment-resolved-background-sources.json')
    for name, digest in schema['code'].items():
        assert a.e.sha(name) == digest
    assert INSTALLED.is_dir() and not HOLD.exists()
    installed_hashes = tree(INSTALLED); assert installed_hashes == tree(a.SKILL)
    path = a.OUT / 'protocol-amendment-skill-discovery-isolation.json'
    assert not path.exists(), 'Inspect prior isolation run rather than silently repeating it'
    failed = sorted((a.OUT / 'calls').glob('*/failed.json')); assert len(failed) == 3
    allowed_extra = {str(INSTALLED / x) for x in ('SKILL.md', 'references/planning-guide.md', 'references/output-contract.md')}
    records = []
    for f in failed:
        folder = f.parent; job = folder.name
        assert a.e.load(f)['error'].startswith('Unexpected read: ' + str(INSTALLED))
        events = [json.loads(line) for line in (folder / 'stdout.jsonl').read_text().splitlines() if line.strip()]
        visible = {str(p.resolve()) for p in (a.WORK / job).iterdir()}
        extra = set()
        for ev in events:
            if ev.get('type') != 'tool_call':
                continue
            tool = ev['tool_call']; keys = [k for k in tool if k.endswith('ToolCall')]
            assert keys == ['readToolCall']
            p = Path(tool['readToolCall']['args']['path'])
            p = p.resolve() if p.is_absolute() else (a.WORK / job / p).resolve()
            if str(p) not in visible:
                assert str(p) in allowed_extra
                extra.add(str(p))
        assert extra
        records.append({'job_id': job, 'extra_reads': sorted(extra), 'hashes': {p.name: a.e.sha(p) for p in folder.iterdir()}})
    a.save(path, {
        'reason': 'Installing the new discoverable skill between first and second selector batch caused all second-batch3 calls to read global skill files. Strict file-input audit rejected them. This is an environment/input-scope failure, not a bad decision or answer retry.',
        'repair': 'Temporarily move only this newly created installed skill outside discovery roots, restore its exact bytes in finally. Retain first3 clean calls. Archive and repeat only these3 input-scope failures with original prompt/model/payload/PNG bytes. Complete remaining13 selector slots and at most16 readers.',
        'timing': 'After6 selector attempts;3 clean and3 input-scope failures. No reader calls or outcome scoring in this trial yet.',
        'max_total_started_attempts_including_scope_failures': 38,
        'core_attempt_cap': 35, 'extra_scope_failure_attempts': 3,
        'failed_calls': records, 'installed_hashes': installed_hashes,
        'code': {str(Path(__file__).resolve()): a.e.sha(__file__)}})
    for record in records:
        target = a.OUT / 'failed-input-scope' / record['job_id']
        target.parent.mkdir(parents=True, exist_ok=True)
        (a.OUT / 'calls' / record['job_id']).rename(target)
    original_verify = a.e.verify
    def verify():
        protocol = original_verify()
        for amendment in (schema, a.e.load(path)):
            for name, digest in amendment['code'].items():
                assert a.e.sha(name) == digest
        for record in records:
            folder = a.OUT / 'failed-input-scope' / record['job_id']
            assert {p.name: a.e.sha(p) for p in folder.iterdir()} == record['hashes']
        assert not INSTALLED.exists() and tree(HOLD) == installed_hashes
        return protocol
    a.e.verify = verify; a.validate_needs_plan = validate_needs_plan
    shutil.move(str(INSTALLED), str(HOLD))
    try:
        a.run()
        summary = a.e.load(a.OUT / 'evaluation/summary.json')
        accounting = {'core_started_attempts': summary['started_attempts'], 'invalid_scope_attempts': 3,
            'total_started_attempts': summary['started_attempts'] + 3,
            'new_successful_selectors': 16, 'new_successful_readers': summary['new_readers'],
            'reused_readers': summary['reused_readers'], 'empty_pre_tls_failures': summary['empty_pre_tls_failures'],
            'note': 'evaluation/summary.json started_attempts is the core runner count; this file includes the3 archived input-scope failures as well. No failed-scope output is used for decisions or scoring.'}
        assert accounting['total_started_attempts'] <= 38
        a.save(a.OUT / 'inclusive-call-accounting.json', accounting)
        print(json.dumps(accounting), flush=True)
    finally:
        assert not INSTALLED.exists() and tree(HOLD) == installed_hashes
        shutil.move(str(HOLD), str(INSTALLED)); assert tree(INSTALLED) == installed_hashes
        a.save(a.OUT / 'skill-installation-restored.json', {'restored': True, 'path': str(INSTALLED), 'hashes': installed_hashes})


if __name__ == '__main__':
    main()
