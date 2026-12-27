"""Small, parameter-conditioned prefix allocator. Scores are not probabilities.

Only observed conditions can establish sufficiency. Forecasts never mutate
conditions, consume evidence, or masquerade as a counterfactual rollout.
The generic kernel supports any positive number of ranked sources.
"""
from math import fsum, isfinite
from activeprobe.cheap_queue_metadata import title_key

FEATURES = ('rank_affinity', 'scope_match', 'cross_source_match')
LEVELS = ('none', 'auxiliary', 'direct')
READY = ('supported', 'given', 'compute')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def unit(value):
    return type(value) in (int, float) and isfinite(value) and 0 <= value <= 1


def validate(state, parameters, preview, config):
    depths, lengths = state['observed_prefix_depths'], state['queue_lengths']
    sources = set(depths)
    require(bool(sources) and sources == set(lengths) == set(preview), 'Source sets differ')
    require(all(isinstance(m, str) and m for m in sources), 'Invalid source name')
    cap = state['total_candidate_budget']
    require(type(cap) is int and cap > 0, 'Invalid raw cap')
    require(all(type(depths[m]) is int and type(lengths[m]) is int
                and 0 <= depths[m] <= lengths[m] for m in sources), 'Invalid depths')
    require(sum(depths.values()) <= cap, 'Observed evidence exceeds cap')
    records = state['records']; ids = [r['id'] for r in records]
    require(len(ids) == len(set(ids)), 'Duplicate observed evidence')
    for record in records:
        require(record['source'] is None or record['source'] in sources, 'Unknown observed source')
        if record['source'] is None:
            require(record.get('rank') is None, 'Common context cannot have a source rank')
    for m in sources:
        ranks = [r.get('rank') for r in records if r['source'] == m]
        require(all(type(k) is int for k in ranks)
                and sorted(ranks) == list(range(1, depths[m]+1)), 'Observed prefix has gaps')
    needs = {r['id']: r for r in state['requirements']}
    require(bool(needs) and len(needs) == len(state['requirements']), 'Invalid needs')
    for r in needs.values():
        require(r['kind'] in ('explicit_constraint', 'given_scope', 'computation'), 'Invalid need kind')
    hypotheses = state['hypotheses']
    hids = [h['id'] for h in hypotheses]
    require(bool(hids) and len(hids) == len(set(hids)), 'Invalid hypotheses')
    require(set(parameters['hypotheses']) == set(hids), 'Parameter hypotheses differ')
    require(type(state.get('answer_consistent', False)) is bool, 'Invalid agreement flag')
    visible_titles = {title_key(r.get('title', '')) for r in records}
    visible_titles.update(title_key(r['title']) for rows in preview.values() for r in rows)
    for h in hypotheses:
        conditions = {c['requirement_id']: c for c in h['conditions']}
        require(len(conditions) == len(h['conditions']) and set(conditions) == set(needs), 'Incomplete conditions')
        params = parameters['hypotheses'][h['id']]
        require(set(params) == set(needs), 'Parameters must cover every need')
        for rid, c in conditions.items():
            require(c['status'] in (*READY, 'open', 'conflicted'), 'Invalid condition status')
            refs = c['evidence_ids']
            require(isinstance(refs, list) and len(refs) == len(set(refs)) and set(refs) <= set(ids), 'Non-observed support ID')
            if c['status'] in ('supported', 'conflicted'):
                require(bool(refs), 'Observed support/conflict requires evidence')
            if c['status'] == 'given':
                require(needs[rid]['kind'] == 'given_scope', 'Explicit need cannot be assumed given')
            if c['status'] == 'compute':
                require(needs[rid]['kind'] == 'computation', 'Non-computation need')
            p = params[rid]
            require(set(p['source_affinity']) == sources, 'Incomplete source affinities')
            for m, level in p['source_affinity'].items():
                require(level in LEVELS, 'Use ordinal source affinity, not per-image scores')
                if level != 'none':
                    require(m in needs[rid]['sources'], 'Parameter changes frozen source eligibility')
            require(set(p['cue_channels']) <= {'table', 'question', 'observed_entity'}, 'Unknown cue channel')
            require(all(isinstance(t, str) and title_key(t) and title_key(t) in visible_titles
                        for t in p['entity_titles']), 'Entity binding must occur in visible inputs')
    require(set(config['feature_weights']) == set(FEATURES)
            and all(unit(v) for v in config['feature_weights'].values())
            and abs(fsum(config['feature_weights'].values())-1) < 1e-9, 'Invalid feature weights')
    require(set(config['affinity_values']) == set(LEVELS)
            and config['affinity_values']['none'] == 0
            and 0 < config['affinity_values']['auxiliary'] < config['affinity_values']['direct'] == 1,
            'Invalid ordinal affinity mapping')
    require(unit(config['alpha']) and 0 < config['alpha'] < 1, 'Invalid bottleneck coefficient')
    require(type(config['metadata_horizon']) is int and config['metadata_horizon'] > 0, 'Invalid horizon')
    require(config['low_gain_stop'] is False, 'Low-value stopping is not calibrated')
    for m, rows in preview.items():
        ranks = [r['rank'] for r in rows]
        require(all(type(k) is int and depths[m] < k <= min(lengths[m], config['metadata_horizon']) for k in ranks)
                and ranks == sorted(set(ranks)), 'Invalid unread metadata ranks')
        for row in rows:
            require(isinstance(row['title'], str), 'Invalid native title')
            require(type(row['table_match_count']) is int and row['table_match_count'] >= 0, 'Invalid table cue')
            require(type(row['title_mentioned_in_question']) is bool, 'Invalid question cue')
            require(set(row['need_affinities']) <= set(needs)
                    and all(unit(v) for v in row['need_affinities'].values()), 'Invalid rank proxy')
            for ref in row['same_title_as_observed']:
                require(ref['source'] in sources and type(ref['rank']) is int
                        and 1 <= ref['rank'] <= depths[ref['source']], 'Invalid observed-title reference')
    return needs


def features(row, source, rid, parameter):
    """Native metadata / rank features only; no pixels, bodies or labels."""
    bound = {title_key(t) for t in parameter['entity_titles']}
    if bound and title_key(row['title']) not in bound:
        return dict.fromkeys(FEATURES, 0.0)
    channels = parameter['cue_channels']
    scope = ('table' in channels and row['table_match_count'] > 0) or (
        'question' in channels and row['title_mentioned_in_question'])
    link = 'observed_entity' in channels and any(
        r['source'] != source for r in row['same_title_as_observed'])
    return {'rank_affinity': row['need_affinities'].get(rid, 0.0),
            'scope_match': float(scope), 'cross_source_match': float(link)}


def condition_maps(state):
    return {h['id']: {c['requirement_id']: c for c in h['conditions']} for h in state['hypotheses']}


def is_open(state, parameters, source):
    return any(c['status'] in ('open', 'conflicted') and
               parameters['hypotheses'][hid][rid]['source_affinity'][source] != 'none'
               for hid, cells in condition_maps(state).items() for rid, c in cells.items())


def action_candidates(state, parameters, preview):
    """At most three endpoints per source; no joint-quota enumeration."""
    depths = state['observed_prefix_depths']
    remaining = state['total_candidate_budget']-sum(depths.values())
    cells = condition_maps(state); actions = []
    for source in sorted(depths):
        start = depths[source]; limit = min(state['queue_lengths'][source], start+remaining)
        if limit <= start or not is_open(state, parameters, source):
            continue
        endpoints = {start+1}; seen_titles = set()
        for row in preview[source]:
            if row['rank'] > limit:
                continue
            clue = any(c['status'] in ('open', 'conflicted') and
                       parameters['hypotheses'][hid][rid]['source_affinity'][source] != 'none' and
                       any(features(row, source, rid, parameters['hypotheses'][hid][rid])[f] > 0
                           for f in ('scope_match', 'cross_source_match'))
                       for hid, cond in cells.items() for rid, c in cond.items())
            key = title_key(row['title'])
            if clue and key and key not in seen_titles:
                endpoints.add(row['rank']); seen_titles.add(key)
            if len(endpoints) == 3:
                break
        for end in sorted(endpoints):
            actions.append({'source': source, 'start_rank': start+1, 'end_rank': end,
                            'raw_cost': end-start})
    return actions


def potential(values, alpha):
    return alpha*fsum(values)/len(values)+(1-alpha)*min(values) if values else 1.0


def score_action(state, parameters, preview, config, action):
    source = action['source']; forecasts = {}; deltas = []
    for hid, cells in condition_maps(state).items():
        actual, predicted = [], []; details = {}
        for rid, c in cells.items():
            if c['status'] == 'compute':
                continue
            value = float(c['status'] in ('supported', 'given'))
            p = parameters['hypotheses'][hid][rid]
            level = config['affinity_values'][p['source_affinity'][source]]
            per_record = []
            if not value and level:
                for row in preview[source]:
                    if action['start_rank'] <= row['rank'] <= action['end_rank']:
                        f = features(row, source, rid, p)
                        proxy = level*fsum(config['feature_weights'][name]*f[name] for name in FEATURES)
                        per_record.append((proxy, row['rank']))
            # Max pooling bounds duplicates: repeated weak matches do not add up
            # to factual sufficiency. The value remains a routing proxy only.
            gain, best_rank = max(per_record, default=(0.0, None), key=lambda x: x[0])
            next_value = min(1.0, value+gain)
            actual.append(value); predicted.append(next_value)
            details[rid] = {'observed': value, 'forecast': next_value,
                            'gain_proxy': gain, 'best_cue_rank': best_rank}
        delta = potential(predicted, config['alpha'])-potential(actual, config['alpha'])
        forecasts[hid] = {'requirements': details, 'utility_gain': delta}
        deltas.append(delta)
    gain = fsum(deltas)/len(deltas)
    return dict(action, utility_gain=gain, score=gain/action['raw_cost'],
                forecasts_by_hypothesis=forecasts, calibrated_probability=False)


def choose_prefix(state, parameters, preview, config):
    validate(state, parameters, preview, config)
    depths = state['observed_prefix_depths']
    all_ready = all(c['status'] in READY for h in state['hypotheses'] for c in h['conditions'])
    base = {'observed_prefix_depths': dict(depths), 'semantic_truth_verified': False,
            'calibrated_probability': False, 'parameters_provenance': parameters['provenance']}
    if all_ready and (len(state['hypotheses']) == 1 or state.get('answer_consistent', False)):
        return dict(base, action='stop', reason='observed_conditions_declared_sufficient', final_quotas=dict(depths))
    if sum(depths.values()) == state['total_candidate_budget']:
        return dict(base, action='stop', reason='budget_exhausted', final_quotas=dict(depths))
    if all(depths[m] == state['queue_lengths'][m] for m in depths):
        return dict(base, action='stop', reason='queues_exhausted', final_quotas=dict(depths))
    if all_ready:
        return dict(base, action='review', reason='unresolved_interpretation_agreement')
    candidates = action_candidates(state, parameters, preview)
    if not candidates:
        return dict(base, action='review', reason='no_eligible_source_for_open_needs')
    scored = [score_action(state, parameters, preview, config, a) for a in candidates]
    ranked = sorted(scored, key=lambda a: (-a['score'], a['raw_cost'], depths[a['source']], a['source'], a['end_rank']))
    if ranked[0]['score'] > 0:
        selected = ranked[0]; reason = 'estimated_gain_per_raw_record'
    else:
        # Missing cues mean unknown, not unrecoverable. Spend one bounded raw
        # slot, preferring the least-deep eligible source, then stable name.
        selected = min((a for a in ranked if a['raw_cost'] == 1),
                       key=lambda a: (depths[a['source']], a['source']))
        reason = 'uncalibrated_zero_proxy_explore_one'
    target = dict(depths); target[selected['source']] = selected['end_rank']
    return dict(base, action='extend', reason=reason, selected=selected, candidates=ranked,
                planned_prefix_depths=target, committed_raw_cost=selected['raw_cost'],
                requires_actual_read_and_semantic_update=True)
