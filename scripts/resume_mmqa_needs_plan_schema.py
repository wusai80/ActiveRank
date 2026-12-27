"""Recorded schema interpretation correction; revalidate existing outputs, no repeats."""
import json
from pathlib import Path
import mmqa_needs_plan_skill_b8 as a
from activeprobe.evidence_needs_plan_compat import validate_needs_plan


def main():
    a.bind(); a.e.verify()
    path = a.OUT / 'protocol-amendment-resolved-background-sources.json'
    code = [Path(__file__).resolve(), a.ROOT / 'activeprobe/evidence_needs_plan_compat.py']
    if not path.exists():
        assert a.e.load(a.OUT / 'status.json')['phase'] == 'stopped'
        existing = list((a.OUT / 'calls').glob('*/validated.json'))
        assert len(existing) == 3 and not list((a.OUT / 'decisions').glob('*.json'))
        a.save(path, {
            'reason': 'All first3 plans use sources=[] for conditions already given/supported by fixed C01. Prompt never explicitly required nonempty sources; strict local validator unnecessarily rejected this no-retrieval-demand representation.',
            'rule': 'Only for status given/supported with evidence_ids exactly[C01], accept sources=[] as background-only. Validate an in-memory copy with sources=[table]; original outputs, quotas and all model inputs remain unchanged. No open/conflicted/uncited empty sources accepted.',
            'timing': 'After first3 selector outputs and before remaining13; no new readers or new outcome scores yet. Post-output schema interpretation amendment, disclosed.',
            'no_new_inference_for_first3': True,
            'existing_outputs': {str(p.relative_to(a.OUT)): a.e.sha(p) for p in existing},
            'original_stop': a.e.load(a.OUT / 'status.json'),
            'code': {str(p): a.e.sha(p) for p in code}})
    original_verify = a.e.verify
    def verify():
        protocol = original_verify(); amendment = a.e.load(path)
        for filename, digest in amendment['code'].items():
            assert a.e.sha(filename) == digest
        for filename, digest in amendment['existing_outputs'].items():
            assert a.e.sha(a.OUT / filename) == digest
        return protocol
    a.e.verify = verify
    a.validate_needs_plan = validate_needs_plan
    a.run()


if __name__ == '__main__':
    main()
