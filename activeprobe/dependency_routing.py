"""Bounded routing value of unlocking cached facts; never semantic support."""
from math import fsum
from activeprobe.conditional_acquisition import state_hash
from activeprobe.cheap_queue_metadata import title_key


def restore_priorities(state, parameters, response):
    actual = {h['id']: h['conditions'] for h in state['hypotheses']}
    incoming = {h['id']: h for h in response['hypotheses']}
    assert set(actual) == set(incoming)
    assert all(incoming[hid]['conditions'] == conditions for hid, conditions in actual.items())
    priorities = {hid: h['priority'] for hid, h in incoming.items()}
    assert set(priorities.values()) <= {'protected', 'deprioritized'}
    assert 'protected' in priorities.values()
    return dict(checkpoint_hash=state_hash(state, parameters), priorities=priorities,
                provenance='same_model_original_response_at_identical_semantic_checkpoint')


def priority_weights(state, parameters, annotation, config):
    hids = {h['id'] for h in state['hypotheses']}
    if annotation is None:
        return {hid: 1.0 for hid in hids}
    assert annotation['checkpoint_hash'] == state_hash(state, parameters), 'Priority checkpoint mismatch'
    assert set(annotation['priorities']) == hids
    values = {hid: config['hypothesis_priority_values'][level] for hid, level in annotation['priorities'].items()}
    assert all(0 < value <= 1 for value in values.values())
    return values


def joint_bonus(state, parameters, acquisition, source, block, seen_titles, config, key_function=title_key):
    """Each cached requirement earns at most one bonus per candidate action.

    AND dependencies use the weakest eligible routing cue, not a sum over
    blockers. More quotes or more duplicate rows cannot multiply the bonus.
    No completion is inferred; a later LLM observation must establish links.
    """
    bonus = {h['id']: 0.0 for h in state['hypotheses']}
    if acquisition is None:
        return bonus
    assert acquisition['checkpoint_hash'] == state_hash(state, parameters)
    for entry in acquisition['acquisition']:
        if entry['mode'] != 'conditional_cached':
            continue
        hid = entry['hypothesis_id']
        best = 0.0
        for row in block:
            if row['action'] != 'read' or seen_titles.get(key_function(row['title']), 0):
                continue
            scores = []
            for rid in entry['blocked_by']:
                p = parameters['hypotheses'][hid][rid]
                affinity = config['affinity_values'][p['source_affinity'][source]]
                channels = p['cue_channels']
                cue = (('table' in channels and row.get('scope_match', False)) or
                       ('question' in channels and row.get('question_match', False)) or
                       ('observed_entity' in channels and row.get('cross_source_match', False)))
                # Native entity bindings are hints, never established relations.
                if key_function(row['title']) in {key_function(t) for t in p['entity_titles']}:
                    cue = True
                scores.append(affinity * float(cue))
            best = max(best, min(scores, default=0.0))
        bonus[hid] += config['dependency_unlock_weight'] * best
    return bonus
