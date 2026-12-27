"""Ordinary text screening before LLM reading; scores are uncalibrated proxies."""
import hashlib
import re


def normalized(text):
    return ' '.join(text.split())


def exact_hash(text):
    return hashlib.sha256(normalized(text).encode()).hexdigest()


def critical_tokens(text):
    numbers = re.findall(r'\d+(?:[.,:/-]\d+)*', text)
    capitals = re.findall(r'\b[A-Z][\w’\'-]*\b', text)
    negation = set(re.findall(r"\b(?:no|not|never|without|except|unless|neither|nor|cannot)\b|n't\b", text.casefold()))
    return set(numbers) | set(capitals) | negation


def shingles(text):
    words = re.findall(r'\w+', text.casefold())
    return {tuple(words[i:i+3]) for i in range(len(words)-2)}


class TextScreen:
    def __init__(self, records, paid_ids, scores, protected_ids, near=None, low=None):
        self.records = {r['id']: r for r in records}
        self.paid = list(paid_ids)
        self.scores, self.protected = scores, set(protected_ids)
        self.near, self.low = near, low
        self.hashes = {r['id']: exact_hash(r['content']) for r in records}
        self.critical = {r['id']: critical_tokens(r['content']) for r in records}
        self.ngrams = {r['id']: shingles(r['content']) for r in records}

    def decide(self, eid):
        for prev in self.paid:
            if self.hashes[eid] == self.hashes[prev]:
                return dict(action='exact_alias', representative=prev, overlap=1.0)
        if eid in self.protected:
            return dict(action='read', reason='visible_scope_or_binding_cue')
        if self.near is not None and self.ngrams[eid]:
            for prev in self.paid:
                overlap = len(self.ngrams[eid] & self.ngrams[prev]) / len(self.ngrams[eid])
                if overlap >= self.near and self.critical[eid] <= self.critical[prev]:
                    return dict(action='near_discard', representative=prev, overlap=overlap)
        score = self.scores.get(eid)
        if self.low is not None and score is not None and score < self.low:
            return dict(action='low_match_discard', max_need_similarity=score,
                        semantic_irrelevance_proven=False)
        return dict(action='read', reason='retain_unclassified_or_potentially_relevant')


def fill_text(records, old_depth, quota, scores, protected_ids, near=None, low=None, horizon=36):
    if not 0 <= old_depth <= quota <= 30:
        raise ValueError('Previously read evidence cannot be refunded')
    assert [r['rank'] for r in records] == list(range(1, len(records)+1))
    initial = [r['id'] for r in records[:old_depth]]
    screen = TextScreen(records, initial, scores, protected_ids, near, low)
    evidence = list(initial); aliases = []; decisions = []; cursor = old_depth
    for r in records[old_depth:horizon]:
        if len(screen.paid) >= quota: break
        d = dict(id=r['id'], rank=r['rank'], **screen.decide(r['id']))
        decisions.append(d); cursor = r['rank']
        if d['action'] == 'read':
            screen.paid.append(r['id']); evidence.append(r['id'])
        elif d['action'] == 'exact_alias':
            aliases.append(dict(id=r['id'], doc_id=r['doc_id'], title=r['title'], representative=d['representative']))
            evidence.append(r['id'])
    return dict(paid_ids=screen.paid, evidence_ids=evidence, aliases=aliases, decisions=decisions,
                scanned_depth=cursor, paid_count=len(screen.paid))
