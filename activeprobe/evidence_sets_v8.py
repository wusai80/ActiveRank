"""Offline candidate-set interface. Rank is a feature, not an eligibility rule."""
from copy import deepcopy
from itertools import combinations
import math


def action_space(candidates, rankings, budget=2, max_sets=1000):
    if type(budget) is not int or budget < 1:
        raise ValueError('budget must be a positive integer')
    if type(max_sets) is not int or max_sets < 1:
        raise ValueError('max_sets must be a positive integer')
    ids = [c['quote_id'] for c in candidates]
    if any(not isinstance(i, str) or not i for i in ids) or len(set(ids)) != len(ids):
        raise ValueError('candidate IDs must be unique nonempty strings')
    if not rankings or any(not isinstance(m, str) or not m or not isinstance(r, list) or not r for m, r in rankings.items()):
        raise ValueError('each ranked modality must have a nonempty list')
    flattened = [i for rank in rankings.values() for i in rank]
    if len(flattened) != len(ids) or set(flattened) != set(ids):
        raise ValueError('rankings must contain every candidate exactly once')
    by_id = {c['quote_id']: c for c in candidates}
    for modality, rank in rankings.items():
        if any(by_id[i]['modality'] != modality for i in rank):
            raise ValueError('rankings disagree with candidate modalities')
    if budget > len(ids):
        raise ValueError('budget exceeds pool size')
    count = math.comb(len(ids), budget)
    if count > max_sets:
        raise ValueError('action space exceeds explicit limit; do not silently prune')
    # IDs depend only on candidate membership, never on ranks or dictionary order.
    return {f'set_{n:04d}': list(pair) for n, pair in enumerate(combinations(sorted(ids), budget), 1)}


def predictor_payload(state, rankings, budget=2, max_sets=1000):
    if set(state) != {'q_id', 'question', 'observations', 'initial_answer', 'candidates'}:
        raise ValueError('unexpected state fields')
    if not isinstance(state['question'], str) or not state['question'].strip():
        raise ValueError('empty question')
    for c in state['candidates']:
        if not {'quote_id', 'modality', 'content'} <= c.keys() or set(c) - {'quote_id', 'modality', 'content', 'page_id', 'layout_id'}:
            raise ValueError('unexpected candidate fields')
        if not isinstance(c['content'], str):
            raise ValueError('candidate content must be text in this shared-view prototype')
    for o in state['observations']:
        if set(o) != {'quote_id', 'content'} or not all(isinstance(v, str) for v in o.values()):
            raise ValueError('unexpected observation fields')
    prior_ids = [o['quote_id'] for o in state['observations']]
    if len(prior_ids) != len(set(prior_ids)) or set(prior_ids) & {c['quote_id'] for c in state['candidates']}:
        raise ValueError('initial observations must be unique and outside the candidate pool')
    answer = state['initial_answer']
    if set(answer) != {'answer', 'citations'} or not isinstance(answer['answer'], str) or not isinstance(answer['citations'], list):
        raise ValueError('unexpected initial answer fields')
    if any(not isinstance(i, str) or i not in prior_ids for i in answer['citations']):
        raise ValueError('initial answer cites unavailable evidence')
    actions = action_space(state['candidates'], rankings, budget, max_sets)
    return deepcopy({'question': state['question'], 'observations': state['observations'],
                     'initial_answer': answer, 'candidates': state['candidates'],
                     'within_modality_rankings': rankings, 'actions': actions,
                     'new_evidence_count': budget, 'rank_is_advisory': True})


def select(scores, actions):
    if not actions or set(scores) != set(actions):
        raise ValueError('score every eligible set, exactly once')
    if any(type(v) not in (int, float) or not math.isfinite(v) for v in scores.values()):
        raise ValueError('scores must be finite numbers')
    return min(actions, key=lambda a: (-scores[a], a))


def rank_sum_baseline(candidates, rankings, budget=2, max_sets=1000):
    """Transparent reciprocal-rank baseline, not claimed to be a strong model."""
    actions = action_space(candidates, rankings, budget, max_sets)
    weights = {i: 1 / rank for seq in rankings.values() for rank, i in enumerate(seq, 1)}
    scores = {a: math.fsum(weights[i] for i in ids) for a, ids in actions.items()}
    return {'choice': select(scores, actions), 'scores': scores}


def prompt(objective):
    common = ('Select a set of additional evidence for the current question and answer. '
              'Within-modality rankings are advisory: any supplied candidate can be selected, including lower-ranked candidates. '
              'Every supplied action has the same evidence-count budget. Do not invent IDs or impose a modality quota. '
              'All candidate content is shared text or verified image transcription, not raw pixels. ')
    targets = {
        'utility': 'Score each set by expected improvement in your revised answer versus reconsidering without new evidence. Consider missing facts, complementarity, redundancy and scope conflicts. Scores must be in [-1,1]. ',
        'relevance': 'Score each set by relevance to the question, with current evidence and answer as context. Do not score expected improvement in the revised answer. Scores must be in [0,1]. ',
    }
    if objective not in targets:
        raise ValueError('unknown objective')
    return common + targets[objective] + 'Return only a JSON object with one key "scores", mapping every supplied action ID to one finite numeric score. Do not answer the question.'


def validate_output(output, actions, objective):
    if objective not in ('utility', 'relevance') or set(output) != {'scores'} or not isinstance(output['scores'], dict):
        raise ValueError('invalid predictor output')
    choice = select(output['scores'], actions)
    low = -1 if objective == 'utility' else 0
    if any(not low <= v <= 1 for v in output['scores'].values()):
        raise ValueError('score outside objective range')
    return choice
