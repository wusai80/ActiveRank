"""Four shared-feedback arms; frozen v1 selector, no learned parameters."""
from activeprobe.aggregate_once import checkpoint, continue_selection, pack
from activeprobe.metadata_jump_probe import select

METHODS = ('static_jump', 'candidate_only', 'candidate_stop', 'joint_dynamic')


def prepare_selection(timelines, quotas, config):
    selected = select(timelines, quotas, config)
    baseline = pack(timelines, {s: r['read_ids'] for s, r in selected.items()})
    count = min(8, sum(quotas.values()))
    paid = checkpoint(timelines, quotas, config, count=count)
    assert continue_selection(timelines, paid, {s: quotas[s]-len(paid[s]) for s in paid}, [], config) == baseline
    return baseline, paid


def compare(timelines, paid, baseline, response, config):
    if response is None:
        return {m: baseline for m in METHODS}
    fixed = {s: baseline['paid_counts'][s]-len(paid[s]) for s in paid}
    candidate = continue_selection(timelines, paid, fixed, response['candidate_decisions'], config)
    stop = pack(timelines, paid) if response['stop'] else candidate
    joint = continue_selection(timelines, paid, response['additional_quota'], response['candidate_decisions'], config)
    methods = dict(static_jump=baseline, candidate_only=candidate, candidate_stop=stop, joint_dynamic=joint)
    for m in methods.values():
        assert sum(m['paid_counts'].values()) <= 30
        assert all(set(paid[s]) <= set(m['details'][s]['read_ids']) for s in paid)
    assert candidate['paid_counts'] == baseline['paid_counts']
    if response['stop']: assert joint == stop
    return methods
