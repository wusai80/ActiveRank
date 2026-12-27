"""Persist native hard-case judgements; never synthesize scores or answers."""
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / 'outputs/hard-query-pilot-20261115'


def read(p):
    return json.loads(p.read_text())


def write(p, value):
    with p.open('x') as f:
        f.write(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def lock(p, names, name):
    write(p / name, {n: hashlib.sha256((p / n).read_bytes()).hexdigest() for n in names})


def ratings(q, coarse, fine):
    p = ROOT / q
    assert len(coarse) == len(fine) == 20
    assert all(type(s) is int and 0 <= s <= 5 for s in coarse)
    assert all(type(s) is int and 0 <= s <= 100 for s in fine)
    scores = {f'D{i:03d}': {'coarse': c, 'fine': f} for i, (c, f) in enumerate(zip(coarse, fine), 1)}
    order = {k: sorted(scores, key=lambda d: (-scores[d][k], int(d[1:]))) for k in ['coarse', 'fine']}
    write(p / 'ratings.json', scores)
    write(p / 'pointwise-orders.json', order)
    lock(p, ['ratings.json', 'pointwise-orders.json'], 'pointwise-lock.json')
    print(q, {k: ids[:4] for k, ids in order.items()})


def direct(q, ids, rationale):
    p = ROOT / q
    assert len(ids) == len(set(ids)) == 4
    assert set(ids) <= {d['id'] for d in read(p / 'inputs.json')['candidates']}
    write(p / 'direct-set.json', {'selected_ids': ids, 'rationale': rationale,
                                 'judgement': 'Native whole-set selection, no atomic objective supplied'})
    lock(p, ['direct-set.json'], 'direct-lock.json')


def answer(rid, text):
    p = ROOT / 'reader'
    request = read(p / 'requests' / (rid + '.json'))
    assert 0 < len(text.split()) <= 240
    citations = set(re.findall(r'\[(D\d{3})\]', text))
    assert citations and citations <= {d['id'] for d in request['documents']}
    write(p / 'answers' / (rid + '.json'), {'answer': text, 'request_id': rid,
          'request_sha256': hashlib.sha256((p / 'requests' / (rid + '.json')).read_bytes()).hexdigest(),
          'word_count': len(text.split()), 'execution': 'current assistant native shared context'})
    lock(p / 'answers', [rid + '.json'], rid + '-lock.json')
    print(rid, len(text.split()))
