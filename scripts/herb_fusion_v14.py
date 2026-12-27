"""Gold-separated, offline HERB metasearch development pilot. No API calls."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
ROOT = Path(__file__).resolve().parents[1]
RAW = Path('/private/tmp/activerank-herb-v14-upstream')
OUT = ROOT / 'outputs/herb-fusion-v14'
SOURCES = ('documents', 'slack', 'meetings', 'prs', 'urls')
RAW_SOURCES = ('documents', 'slack', 'meeting_transcripts', 'meeting_chats', 'prs', 'urls')
SEED = 'activerank-herb-v14-20261113'
STOP = set('a an the and or of to in on for with by is are was were be been being this that these those what which who how find employee ids authors key reviewers product document'.split())
# Template-role words are intentionally NOT stopwords: needed for ranking.
STOP -= {'employee', 'ids', 'authors', 'key', 'reviewers', 'product', 'document'}


def read(p):
    return json.loads(Path(p).read_text())


def write(p, value):
    p = Path(p)
    if p.exists():
        raise FileExistsError(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


@lru_cache(maxsize=100000)
def stem(t):
    from nltk.stem import PorterStemmer
    return PorterStemmer().stem(t)


def tokens(text):
    return [stem(t) for t in re.findall(r'[a-z0-9_]+', text.lower()) if t not in STOP]


class BM25:
    def __init__(self, rows):
        self.ids = [r['id'] for r in rows]
        self.postings = defaultdict(list)
        self.lengths = []
        for i, r in enumerate(rows):
            c = Counter(tokens(r['text']))
            self.lengths.append(sum(c.values()))
            for t, n in c.items():
                self.postings[t].append((i, n))
        self.avg = sum(self.lengths) / max(len(rows), 1)

    def scores(self, query):
        scores = defaultdict(float)
        n = len(self.ids)
        for t in sorted(set(tokens(query))):
            posting = self.postings.get(t, [])
            idf = math.log(1 + (n - len(posting) + .5) / (len(posting) + .5))
            for i, tf in posting:
                scores[i] += idf * tf * 2.2 / (tf + 1.2 * (.25 + .75 * self.lengths[i] / max(self.avg, 1)))
        return {self.ids[i]: s for i, s in scores.items()}


def artifact_text(product, source, a):
    # Only raw source payloads; never product team, customers, QA, or gold.
    header = f'Product: {product}\nSource: {source}\n'
    if source == 'slack':
        u = a['Message']['User']
        return header + f"Channel: {a['Channel']['name']}\n{u['userId']}: {u['text']}"
    if source == 'documents':
        return header + f"{a['type']}\nAuthor: {a['author']}\nDate: {a['date']}\nLink: {a['document_link']}\n{a['content']}"
    if source == 'meeting_transcripts':
        return header + f"Date: {a['date']}\nParticipants: {', '.join(a['participants'])}\n{a['transcript']}"
    if source == 'meeting_chats':
        return header + a['text']
    if source == 'urls':
        return header + f"{a['link']}\n{a['description']}"
    if source == 'prs':
        return header + json.dumps({k: v for k, v in a.items() if k != 'id'}, ensure_ascii=False)
    raise ValueError(source)


def prepare():
    assert not (OUT / 'manifest.json').exists(), 'immutable output directory'
    artifacts, chunks, questions, eligible = [], [], [], []
    counts, distributions, grouped = Counter(), Counter(), Counter()
    duplicate_ids = []
    for p in sorted((RAW / 'data/products').glob('*.json')):
        data = read(p)
        id_source = {}
        for source in RAW_SOURCES:
            counts[source] += len(data[source])
            lib = 'meetings' if source.startswith('meeting_') else source
            for occurrence, a in enumerate(data[source]):
                aid = a['Message']['User']['utterranceID'] if source == 'slack' else a['id']
                assert aid == a['id'], 'must explicitly map mismatched IDs'
                if aid in id_source:
                    assert id_source[aid] == source, 'ambiguous cross-source citation'
                    duplicate_ids.append({'product': p.stem, 'source': source, 'artifact_id': aid, 'occurrence': occurrence})
                id_source[aid] = source
                text = artifact_text(p.stem, source, a)
                artifact = {'id': f'{p.stem}|{source}|{occurrence}|{aid}', 'artifact_id': aid, 'product': p.stem,
                            'library': lib, 'source': source, 'text': text}
                artifacts.append(artifact)
                words = text.split()
                for offset in range(0, len(words), 150):
                    # Do not create an extra fully overlapped tail.
                    if offset and offset + 30 >= len(words):
                        break
                    chunks.append({**artifact, 'id': f"{artifact['id']}|w{offset}",
                                   'offset_words': offset, 'text': ' '.join(words[offset:offset+180])})
        for i, q in enumerate(data['answerable_questions']):
            qid = f'{p.stem}:{i}'
            assert all(c in id_source for c in q['citations'])
            raw_s = sorted({id_source[c] for c in q['citations']})
            lib_s = sorted({'meetings' if s.startswith('meeting_') else s for s in raw_s})
            distributions[len(raw_s)] += 1
            grouped[len(lib_s)] += 1
            # Question inventory contains no gold values or citation IDs.
            row = {'id': qid, 'product': p.stem, 'index': i, 'question': q['question'], 'type': q['type']}
            questions.append(row)
            if 'authors and key reviewers' in q['question']:
                eligible.append(row)
    assert len({r['id'] for r in chunks}) == len(chunks)
    selected = sorted(eligible, key=lambda q: hashlib.sha256(f"{SEED}|{q['id']}".encode()).hexdigest())[:2]
    write(OUT / 'sample.json', {'seed': SEED, 'eligible_count': len(eligible), 'eligible_ids': [q['id'] for q in eligible], 'questions': selected})
    erb = [json.loads(l) for l in Path('/private/tmp/activerank-erb-questions.jsonl').read_text().splitlines()]
    audit = {'herb': {'artifacts_by_raw_source': counts, 'artifact_count': len(artifacts), 'chunks': len(chunks),
                      'answerable_count': len(questions), 'citation_source_count_distribution': distributions,
                      'citation_library_count_distribution': grouped, 'missing_citation_ids': 0, 'duplicate_raw_ids': duplicate_ids},
             'enterprise_rag': {'questions': len(erb), 'source_count_distribution': Counter(len(set(q['source_types'])) for q in erb),
                                'three_plus_by_type': Counter(q['question_type'] for q in erb if len(set(q['source_types'])) >= 3)}}
    write(OUT / 'structure-audit.json', audit)
    write(OUT / 'corpus.json', chunks)
    write(OUT / 'question-inventory.json', questions)
    all_index = BM25(chunks)
    local = {s: BM25([r for r in chunks if r['library'] == s]) for s in SOURCES}
    byid = {r['id']: r for r in chunks}
    employees = read(RAW / 'data/metadata/employee.json')
    for q in selected:
        candidates = []
        global_scores = all_index.scores(q['question'])
        for s in SOURCES:
            sc = local[s].scores(q['question'])
            ranking = sorted(local[s].ids, key=lambda cid: (-sc.get(cid, 0), cid))[:10]
            for rank, cid in enumerate(ranking, 1):
                candidates.append({**byid[cid], 'candidate_id': f'C{len(candidates)+1:02d}',
                                   'local_rank': rank, 'local_score': sc.get(cid, 0), 'global_score': global_scores.get(cid, 0)})
        content = '\n'.join(c['text'] for c in candidates)
        directory = {eid: {'name': e['name']} for eid, e in employees.items() if eid in content or e['name'] in content}
        write(OUT / 'requests' / f"{q['id']}.json", {'question': q, 'budget_chunks': 10, 'budget_words': 1800,
                                                    'employee_name_lookup': directory, 'candidates': candidates})
    write(OUT / 'manifest.json', {'benchmark_commit': 'db3bf9b3f911745726c579c9dbf9f7f6b2c05b36',
                                'enterprise_commit': 'd36685e273713975ee20299bbf1ab64165575b3c',
                                'source_files': {str(p.relative_to(RAW)): digest(p) for p in sorted(RAW.rglob('*')) if p.is_file()},
                                'protocol_sha256': digest(ROOT/'docs/herb-fusion-v14-protocol.md'),
                                'prepare_script_sha256': digest(__file__), 'external_api_calls': 0})
    print(json.dumps({'sample': selected, 'audit': audit}, ensure_ascii=False, indent=2))


def baselines():
    from activeprobe.set_pilot_v8 import Encoder, MODEL_PATH
    import numpy as np
    encoder = Encoder()
    for p in sorted((OUT/'requests').glob('*.json')):
        req = read(p); candidates = req['candidates']
        vector_rows = [encoder.encode(req['question']['question'])] + [encoder.encode(c['text']) for c in candidates]
        vectors = np.array([v['vector'] for v in vector_rows])
        sim = vectors[1:] @ vectors[0]
        pairwise = vectors[1:] @ vectors[1:].T
        measures = {}
        for s in SOURCES:
            subset = [c for c in candidates if c['library'] == s]
            scores = [c['local_score'] for c in subset]
            mean = sum(scores)/len(scores); sd = math.sqrt(sum((v-mean)**2 for v in scores)/len(scores))
            for c in subset:
                measures[c['candidate_id']] = {'minmax': (c['local_score']-min(scores))/(max(scores)-min(scores)) if max(scores)>min(scores) else 0,
                                              'zscore': (c['local_score']-mean)/sd if sd else 0}
        methods = {}
        for name in ('round_robin', 'minmax', 'zscore', 'global_bm25', 'minilm'):
            def key(i):
                c = candidates[i]
                if name == 'round_robin': return (c['local_rank'], SOURCES.index(c['library']))
                score = float(sim[i]) if name == 'minilm' else c['global_score'] if name == 'global_bm25' else measures[c['candidate_id']][name]
                return (-score, c['id'])
            methods[name] = [candidates[i]['candidate_id'] for i in sorted(range(len(candidates)), key=key)[:10]]
        chosen = []
        for _ in range(10):
            def mmr(i):
                redundancy = max(float(pairwise[i,j]) for j in chosen) if chosen else 0
                return (- (.7*float(sim[i])-.3*redundancy), candidates[i]['id'])
            chosen.append(min((i for i in range(len(candidates)) if i not in chosen), key=mmr))
        methods['minilm_mmr'] = [candidates[i]['candidate_id'] for i in chosen]
        write(OUT/'baselines'/p.name, {'question_id': req['question']['id'], 'model_path': str(MODEL_PATH), 'methods': methods,
                                     'semantic_scores': dict(zip([c['candidate_id'] for c in candidates], map(float, sim))),
                                     'vectors_and_chunk_audit': vector_rows})
        print(req['question']['id'], 'six baselines completed', flush=True)


def evaluate():
    # Gold access only after ALL eight answers have been saved.
    self_answers = read(OUT/'assistant-decisions.json')
    ordinary_answers = read(OUT/'ordinary-answers.json')
    expected_q = {q['id'] for q in read(OUT/'sample.json')['questions']}
    assert {a['question_id'] for a in self_answers} == expected_q
    assert {(a['question_id'], a['method']) for a in ordinary_answers} == {(q, m) for q in expected_q for m in ['global_bm25','minilm','minilm_mmr']}
    result = []
    for qid in sorted(expected_q):
        req = read(OUT/'requests'/f'{qid}.json'); q = req['question']; candidates = req['candidates']
        byid = {c['candidate_id']: c for c in candidates}
        gold = read(RAW/'data/products'/f"{q['product']}.json")['answerable_questions'][q['index']]
        relevant = set(gold['citations']); target = set(gold['ground_truth'])
        methods = read(OUT/'baselines'/f'{qid}.json')['methods']
        answer = next(a for a in self_answers if a['question_id']==qid)
        methods['assistant'] = answer['selected']
        answers = {'assistant': answer, **{a['method']:a for a in ordinary_answers if a['question_id']==qid}}
        for m, ids in methods.items():
            assert len(ids) == len(set(ids)) <= 10 and set(ids) <= set(byid)
            selected = [byid[c] for c in ids]
            assert sum(len(c['text'].split()) for c in selected)<=1800
            hit = {c['artifact_id'] for c in selected if c['product']==q['product']} & relevant
            row = {'question_id': qid, 'method': m, 'selected': ids, 'words': sum(len(c['text'].split()) for c in selected),
                   'source_libraries': sorted({c['library'] for c in selected}), 'gold_artifacts': len(relevant),
                   'candidate_citation_recall': len({c['artifact_id'] for c in candidates if c['product']==q['product']}&relevant)/len(relevant),
                   'citation_recall': len(hit)/len(relevant), 'citation_hits': sorted(hit)}
            if m in answers:
                a = answers[m]; prediction = set(a['employee_ids'])
                assert len(prediction) == len(a['employee_ids'])
                assert set(a['support']) == prediction
                assert all(v and set(v)<=set(ids) for v in a['support'].values())
                tp = len(prediction & target)
                row.update({'prediction': sorted(prediction), 'gold': sorted(target),
                            'precision': tp/len(prediction) if prediction else 0, 'recall': tp/len(target) if target else 0,
                            'f1': 2*tp/(len(prediction)+len(target)) if prediction or target else 1,
                            'missing': sorted(target-prediction), 'extra': sorted(prediction-target)})
            result.append(row)
    write(OUT/'evaluation.json', result)
    print(json.dumps([{k:v for k,v in r.items() if k not in ['gold','prediction','citation_hits','selected']} for r in result], indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('stage', choices=['prepare','baselines','evaluate'])
    args = parser.parse_args(); globals()[args.stage]()
