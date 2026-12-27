"""Deduplicate visual payloads while retaining exact-duplicate source metadata.

Near similarity permits experimental discard only, never an evidence alias.
Earlier model reads remain charged, including duplicates already inspected.
"""
import numpy as np


class ImageRedundancy:
    def __init__(self, hashes, vectors, already_read, threshold=None):
        if threshold is not None and not 0 < threshold <= 1:
            raise ValueError('Invalid similarity threshold')
        self.hashes, self.vectors, self.threshold = hashes, vectors, threshold
        self.kept = list(already_read)
        self.by_hash = {}
        for eid in self.kept:
            self.by_hash.setdefault(hashes[eid], eid)

    def classify(self, eid):
        if self.hashes[eid] in self.by_hash:
            return dict(action='exact_alias', representative=self.by_hash[self.hashes[eid]], similarity=1.0)
        if self.threshold is not None and self.kept:
            similarities = [float(np.dot(self.vectors[eid], self.vectors[k])) for k in self.kept]
            i = int(np.argmax(similarities))
            if similarities[i] >= self.threshold:
                return dict(action='near_discard', representative=self.kept[i], similarity=similarities[i])
        return dict(action='read', representative=eid, similarity=None)

    def add(self, eid):
        assert eid not in self.kept
        self.kept.append(eid)
        self.by_hash.setdefault(self.hashes[eid], eid)


def fill_image_quota(records, hashes, vectors, old_depth, quota, threshold=None, horizon=36):
    if not 0 <= old_depth <= quota <= 30:
        raise ValueError('Cannot refund prior model reads')
    if [r['rank'] for r in records] != list(range(1, len(records) + 1)):
        raise ValueError('Expected original queue')
    paid = [r['id'] for r in records[:old_depth]]
    evidence_ids = list(paid)
    screen = ImageRedundancy(hashes, vectors, paid, threshold)
    aliases, decisions, cursor = [], [], old_depth
    for record in records[old_depth:horizon]:
        if len(paid) >= quota:
            break
        eid = record['id']
        decision = dict(id=eid, rank=record['rank'], **screen.classify(eid))
        decisions.append(decision)
        cursor = record['rank']
        if decision['action'] == 'read':
            paid.append(eid)
            evidence_ids.append(eid)
            screen.add(eid)
        elif decision['action'] == 'exact_alias':
            # The original source title/ID is retained. Pixels can be shared
            # because their canonical payload hashes are identical.
            aliases.append(dict(id=eid, title=record['title'], doc_id=record['doc_id'],
                                representative=decision['representative'],
                                kind='same_exact_visual_payload'))
            evidence_ids.append(eid)
    return dict(paid_ids=paid, evidence_ids=evidence_ids, aliases=aliases,
                decisions=decisions, scanned_depth=cursor, paid_count=len(paid),
                alias_metadata_records=len(aliases), earlier_reads_refunded=0)
