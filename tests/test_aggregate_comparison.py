import json
from pathlib import Path
from activeprobe.aggregate_comparison import prepare_selection, compare, METHODS

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT/'outputs/mmqa-aggregate-once8-20261126'


def test_frozen_pilot_replay_and_new_stop_arm():
    cfg = json.loads((PILOT/'protocol.json').read_text())['config']
    for p in json.loads((PILOT/'prepared-plans.json').read_text()):
        base, cp = prepare_selection(p['timelines'], p['baseline']['paid_counts'], cfg)
        assert base == p['baseline'] and cp == p['checkpoint']
        response = json.loads((PILOT/'calls'/p['job']/'validated.json').read_text())['response']
        methods = compare(p['timelines'], cp, base, response, cfg)
        terminal = json.loads((PILOT/'terminal'/f"{p['job']}.json").read_text())
        for m, outcome in terminal['methods'].items(): assert methods[m] == outcome
        expected = methods['joint_dynamic'] if response['stop'] else methods['candidate_only']
        assert methods['candidate_stop'] == expected


def test_short_initial_plan_kept_in_all_arms_without_forcing_eight_reads():
    p = json.loads((PILOT/'prepared-plans.json').read_text())[0]
    cfg = json.loads((PILOT/'protocol.json').read_text())['config']
    base, cp = prepare_selection(p['timelines'], {'text': 2, 'image': 2}, cfg)
    assert sum(map(len, cp.values())) == 4
    methods = compare(p['timelines'], cp, base, None, cfg)
    assert set(methods) == set(METHODS) and all(m == base for m in methods.values())


def test_failed_feedback_preserves_every_original_selection():
    p = json.loads((PILOT/'prepared-plans.json').read_text())[0]
    cfg = json.loads((PILOT/'protocol.json').read_text())['config']
    m = compare(p['timelines'], p['checkpoint'], p['baseline'], None, cfg)
    assert all(v == p['baseline'] for v in m.values())
