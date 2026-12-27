"""Candidate-level screening with separate scan positions and paid read counts.

Classification mirrors feedback_screen; weak_defer becomes an optional skip,
not a claim of semantic irrelevance. No labels or model calls are used here.
Already model-reviewed records are always retained and charged.
"""
from activeprobe.feedback_screen import tokens, fingerprint
from activeprobe.cheap_queue_metadata import title_key
from activeprobe.conditioned_prefix_budget import condition_maps
from activeprobe.evidence_gated_budget import _protected_routes


class FrozenScreen:
    def __init__(self, allocation, reviewed, image_hashes):
        state = allocation['state']
        old = reviewed['documents'] + reviewed['images']
        assert {r['id'] for r in old} == {r['id'] for r in state['records']}
        self.hashes = image_hashes
        self.seen = {f for r in old if (f := fingerprint(r, image_hashes)) is not None}
        needs = {r['id']: r for r in state['requirements'] if r['kind'] != 'computation'}
        self.eligible = {s for r in needs.values() for s in r['sources']}
        anchors = [reviewed['question']]
        anchors += [str(r.get(k, '')) for r in needs.values() for k in ('question_span', 'relation')]
        anchors += [r.get('title', '') for r in old]
        for h in allocation['parameters']['hypotheses'].values():
            anchors += [t for p in h.values() for t in p['entity_titles']]
        self.anchors = tokens(' '.join(anchors))
        self.routes = {(r['source'], r['rank']) for r in _protected_routes(allocation, state['observed_prefix_depths'])}
        self.bindings = {}
        for source in state['observed_prefix_depths']:
            cells = [(hid, rid) for hid, conditions in condition_maps(state).items()
                     for rid, c in conditions.items() if rid in needs
                     and c['status'] in ('open', 'conflicted') and source in needs[rid]['sources']]
            groups = [allocation['parameters']['hypotheses'][h][r]['entity_titles'] for h, r in cells]
            self.bindings[source] = ({title_key(t) for group in groups for t in group}
                                     if groups and all(groups) else None)

    def classify(self, r):
        source = r['library']
        signature = fingerprint(r, self.hashes)
        if signature is not None and signature in self.seen:
            return 'safe_skip', 'same_title_and_exact_content_already_reviewed'
        if source not in self.eligible:
            return 'safe_skip', 'source_excluded_by_all_frozen_retrieval_needs'
        if (source, r['rank']) in self.routes:
            return 'call', 'previously_planned_semantic_endpoint'
        if (self.bindings[source] and title_key(r.get('title', ''))
                and title_key(r['title']) not in self.bindings[source]):
            return 'weak_defer', 'outside_all_current_bound_candidates_not_proof_of_irrelevance'
        if source == 'text' and isinstance(r.get('content'), str) and r['content'].strip() and self.anchors:
            if tokens(r.get('title', '') + ' ' + r['content']) & self.anchors:
                return 'call', 'possible_text_information'
            return 'weak_defer', 'zero_lexical_anchor_overlap_not_semantic_proof'
        return 'call', 'unknown_or_novel_evidence'

    def selected(self, record):
        """Update duplicate memory only; no semantic observation is invented."""
        signature = fingerprint(record, self.hashes)
        if signature is not None:
            self.seen.add(signature)


def skips(kind, policy):
    if policy not in ('safe_only', 'safe_and_weak'):
        raise ValueError('Unknown skip policy')
    return kind == 'safe_skip' or (kind == 'weak_defer' and policy == 'safe_and_weak')


def fill_quotas(allocation, reviewed, queues, image_hashes, quotas, policy, cap=30, horizon=36):
    """Fill paid counts from each source, keeping original order after filtering.

    No cross-source redistribution or new semantic state is inferred. When a
    queue has too few survivors within horizon, its unfilled quota stays unused.
    """
    old_depths = allocation['state']['observed_prefix_depths']
    if set(quotas) != set(old_depths) or sum(quotas.values()) > cap:
        raise ValueError('Invalid quotas')
    if any(type(quotas[s]) is not int or quotas[s] < old_depths[s] for s in quotas):
        raise ValueError('Previously reviewed records cannot be refunded')
    screen = FrozenScreen(allocation, reviewed, image_hashes)
    selected, decisions, cursors = {}, [], {}
    for source, quota in quotas.items():
        rows = queues[source]
        if [r['rank'] for r in rows] != list(range(1, len(rows) + 1)):
            raise ValueError('Original queue must be contiguous')
        chosen = [r['id'] for r in rows[:old_depths[source]]]
        cursor = old_depths[source]
        for r in rows[old_depths[source]:horizon]:
            if len(chosen) >= quota:
                break
            kind, reason = screen.classify(r)
            skip = skips(kind, policy)
            decisions.append(dict(id=r['id'], source=source, rank=r['rank'], kind=kind,
                                  reason=reason, skipped=skip, raw_budget_charge=int(not skip)))
            cursor = r['rank']
            if not skip:
                chosen.append(r['id'])
                screen.selected(r)
        selected[source], cursors[source] = chosen, cursor
    assert sum(map(len, selected.values())) <= cap
    return dict(selected_ids=selected, scanned_depths=cursors,
                paid_counts={s: len(v) for s, v in selected.items()}, decisions=decisions,
                requested_quotas=dict(quotas), frozen_llm_depths=dict(old_depths),
                new_llm_calls=0, semantic_state_updated=False)
