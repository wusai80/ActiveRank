"""Cheap scheduling of LLM feedback, not semantic sufficiency or reranking.

Exact same-title/content duplicates need no immediate feedback. Weak lexical
or binding mismatches only defer feedback, with a bounded recheck. Paid records
remain in the final context and in the next actual LLM packet. The last LLM
state is never advanced merely because this screen examined a record.
"""
import hashlib
import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from activeprobe.cheap_queue_metadata import title_key
from activeprobe.conditioned_prefix_budget import condition_maps
from activeprobe.evidence_gated_budget import _protected_routes

EXTRA_STOP = frozenset(('identify establish determine provide visible evidence question source image '
                        'text shown based need require required data record records title table entity '
                        'candidate hypothesis supplied unknown relationship condition').split())


def tokens(value):
    return {s for s in re.findall(r'[^\W_]+', value.casefold())
            if len(s) > 1 and s not in ENGLISH_STOP_WORDS and s not in EXTRA_STOP}


def fingerprint(record, image_hashes):
    title = title_key(record.get('title', ''))
    source = record.get('library')
    if not title:
        return None
    if source == 'text' and isinstance(record.get('content'), str) and record['content'].strip():
        # Preserve words, punctuation, numbers, and negations; normalize spaces only.
        content = ' '.join(record['content'].split())
        return source, title, hashlib.sha256(content.encode()).hexdigest()
    if source == 'image' and record['id'] in image_hashes:
        digest = image_hashes[record['id']]
        if not isinstance(digest, str) or not re.fullmatch('[a-f0-9]{64}', digest):
            raise ValueError('Expected a verified canonical-image SHA256')
        return source, title, digest
    return None


def screen_feedback(allocation, reviewed_packet, pending_packet,
                    reviewed_image_hashes=None, pending_image_hashes=None,
                    max_weak_pending=6):
    """Classify the entire pending prefix since the last real LLM observation.

    Pending IDs refer to paid, newly selected records, not yet model-reviewed.
    Returns call/defer; never returns stop, modifies needs, or refunds budget.
    """
    if type(max_weak_pending) is not int or max_weak_pending < 1:
        raise ValueError('Positive bounded recheck interval required')
    reviewed_image_hashes = reviewed_image_hashes or {}
    pending_image_hashes = pending_image_hashes or {}
    state = allocation['state']
    old_records = reviewed_packet['documents'] + reviewed_packet['images']
    records = pending_packet['documents'] + pending_packet['images']
    old_ids = {r['id'] for r in old_records}
    by_id = {r['id']: r for r in records}
    new_ids = pending_packet['new_observation_ids']
    if (len(by_id) != len(records) or len(set(new_ids)) != len(new_ids) or not new_ids
            or set(new_ids) != set(by_id) - old_ids
            or {r['id'] for r in state['records']} != old_ids):
        raise ValueError('Pending records must extend the last reviewed packet exactly')
    for r in old_records:
        if by_id.get(r['id']) != r:
            raise ValueError('Previously reviewed evidence changed')
    if pending_packet['question'] != reviewed_packet['question']:
        raise ValueError('Question changed')
    for source, depth in state['observed_prefix_depths'].items():
        paid = pending_packet['observed_prefix_depths'][source]
        expected = set(range(depth + 1, paid + 1))
        actual = {by_id[i]['rank'] for i in new_ids if by_id[i]['library'] == source}
        if paid < depth or expected != actual:
            raise ValueError('Pending prefix has gaps or refunds')
    if sum(pending_packet['observed_prefix_depths'].values()) > state['total_candidate_budget']:
        raise ValueError('Paid budget exceeded')

    seen = {f for r in old_records if (f := fingerprint(r, reviewed_image_hashes)) is not None}
    requirements = {r['id']: r for r in state['requirements'] if r['kind'] != 'computation'}
    eligible = {s for r in requirements.values() for s in r['sources']}
    anchor_text = [pending_packet['question']]
    anchor_text += [str(r.get(k, '')) for r in requirements.values() for k in ('question_span', 'relation')]
    anchor_text += [r.get('title', '') for r in old_records]
    for needs in allocation['parameters']['hypotheses'].values():
        anchor_text += [title for p in needs.values() for title in p['entity_titles']]
    anchors = tokens(' '.join(anchor_text))
    routes = {(r['source'], r['rank']) for r in _protected_routes(allocation, state['observed_prefix_depths'])}
    open_bindings = {}
    for source in state['observed_prefix_depths']:
        cells = [(hid, rid) for hid, conditions in condition_maps(state).items()
                 for rid, c in conditions.items() if rid in requirements
                 and c['status'] in ('open', 'conflicted') and source in requirements[rid]['sources']]
        bindings = [allocation['parameters']['hypotheses'][h][r]['entity_titles'] for h, r in cells]
        open_bindings[source] = ({title_key(t) for group in bindings for t in group}
                                 if bindings and all(bindings) else None)
    decisions = []
    for eid in new_ids:
        r = by_id[eid]; source = r['library']; signature = fingerprint(r, pending_image_hashes)
        if signature is not None and signature in seen:
            kind, reason = 'safe_skip', 'same_title_and_exact_content_already_reviewed'
        elif source not in eligible:
            kind, reason = 'safe_skip', 'source_excluded_by_all_frozen_retrieval_needs'
        elif (source, r['rank']) in routes:
            kind, reason = 'call', 'previously_planned_semantic_endpoint'
        elif (open_bindings[source] and title_key(r.get('title', ''))
              and title_key(r['title']) not in open_bindings[source]):
            kind, reason = 'weak_defer', 'outside_all_current_bound_candidates_not_proof_of_irrelevance'
        elif source == 'text' and isinstance(r.get('content'), str) and r['content'].strip() and anchors:
            overlap = tokens(r.get('title', '') + ' ' + r['content']) & anchors
            kind, reason = (('call', 'possible_text_information') if overlap
                            else ('weak_defer', 'zero_lexical_anchor_overlap_not_semantic_proof'))
        else:
            # A low image retrieval score/title mismatch without explicit
            # candidate bindings is not enough to discard novel pixels.
            kind, reason = 'call', 'unknown_or_novel_evidence'
        decisions.append(dict(id=eid, source=source, rank=r['rank'], kind=kind, reason=reason))
    weak = sum(d['kind'] == 'weak_defer' for d in decisions)
    call = any(d['kind'] == 'call' for d in decisions) or weak >= max_weak_pending
    return {'action': 'call' if call else 'defer', 'records': decisions,
            'forced_weak_recheck': weak >= max_weak_pending,
            'weak_pending': weak, 'safe_skip_pending': sum(d['kind'] == 'safe_skip' for d in decisions),
            'pending_raw_records': len(new_ids), 'semantic_truth_verified': False,
            'raw_budget_refunded': 0, 'state_modified': False,
            'deferred_records_must_remain_in_next_packet': True}
