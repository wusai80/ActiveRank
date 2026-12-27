"""Allowlist adapter for archived MMQA snapshots, not a new LLM planner."""
from copy import deepcopy
from activeprobe.guarded_prefix_budget import validate_state
from activeprobe.conditional_evidence import validate_conditional_response


def archived_state(payload, response):
    validate_state(payload)
    if response['requirements'] != payload['frozen_requirements']:
        raise ValueError('Archived requirements changed')
    validate_conditional_response(dict(response, quotas=dict(payload['observed_prefix_depths'])),
                                  payload, budget=sum(payload['observed_prefix_depths'].values()))
    return {
        'observed_prefix_depths': dict(payload['observed_prefix_depths']),
        'queue_lengths': dict(payload['queue_lengths']),
        'total_candidate_budget': payload['total_candidate_budget'],
        'records': [{'id': r['id'], 'source': r['library'] if r['library'] in ('text', 'image') else None,
                     'rank': r.get('rank'), 'title': r.get('title', '')}
                    for r in payload['documents']+payload['images']],
        'requirements': deepcopy(payload['frozen_requirements']),
        'hypotheses': [{'id': h['id'], 'conditions': deepcopy(h['conditions'])}
                       for h in response['hypotheses']],
        # The old output supplies no explicit cross-interpretation agreement.
        'answer_consistent': False,
    }


def fixed_parameters(state):
    """Shared frozen needs are LLM-produced; these weights/bindings are NOT.

    Broad title cues are intentionally a fixed mechanical baseline, not a
    claim that each matching title serves every open need of that source.
    """
    return {'provenance': 'fixed_adapter_from_existing_needs_not_new_llm_parameters',
            'hypotheses': {h['id']: {r['id']: {
                'source_affinity': {m: 'direct' if m in r['sources'] else 'none'
                                    for m in state['observed_prefix_depths']},
                'cue_channels': ['table', 'question', 'observed_entity'],
                'entity_titles': []}
                for r in state['requirements']} for h in state['hypotheses']}}


def archived_preview(payload, ranking, affinity):
    result = {}
    for source, rows in payload['cheap_metadata_preview']['sources'].items():
        key = 'image_clip' if source == 'image' else source
        result[source] = []
        for row in rows:
            doc = ranking[key][row['rank']-1]
            result[source].append({
                'rank': row['rank'], 'title': row['title'],
                'table_match_count': row['table_match_count'],
                'title_mentioned_in_question': row['title_mentioned_in_question'],
                'same_title_as_observed': deepcopy(row['same_title_as_observed']),
                'need_affinities': dict(affinity[source]['affinities'].get(doc, {})),
            })
    return result
