#!/usr/bin/env python3
"""Read-only verification of frozen v13 inputs, local results, and pending jobs."""
import ast
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.federated_fusion_v13_prepare import OUT, RAW, SEED, sha
from scripts.federated_fusion_v13_labels import recover
from activeprobe.federated_fusion_v13 import merge, metrics
from activeprobe.set_pilot_v8 import bm25, similarity


def read(path):
    return json.loads(path.read_text())


def main():
    checks = {}
    for lock in ['sample-lock.json', 'implementation-lock.json',
                 'source-aware/rule-lock.json', 'public-six/rule-lock.json']:
        entries = read(OUT / lock)
        for name, expected in entries.items():
            assert sha(ROOT / name) == expected, name
        checks[lock] = len(entries)

    sample = read(OUT / 'sample.json')
    groups = defaultdict(list)
    for line in (OUT / 'metadata/rid_mapping.tsv').read_text().splitlines():
        qid, source, _ = line.split('\t')
        groups[source].append(qid)
    for source, ids in groups.items():
        expected = sorted(ids, key=lambda q: hashlib.sha256((SEED + ':' + q).encode()).hexdigest())[:5]
        assert sample['strata'][source] == expected
    assert len(groups) == 16 and len(set(sample['query_ids'])) == 80
    checks['stratified_sample_recomputed_without_labels'] = True

    manifest = read(OUT / 'upstream-manifest.json')
    for entry in manifest:
        data = (RAW / entry['path']).read_bytes()
        assert len(data) == entry['bytes']
        assert hashlib.sha256(data).hexdigest() == entry['sha256']
        assert hashlib.sha1(('blob ' + str(len(data)) + '\0').encode() + data).hexdigest() == entry['git_blob_sha1']
    checks['verified_release_files'] = len(manifest)
    corpus_manifest = read(OUT / 'public-text-recovery/fetch-manifest.json')
    for source, entry in corpus_manifest.items():
        data = (RAW / (source + '.zip')).read_bytes()
        assert hashlib.md5(data).hexdigest() == entry['md5']
        assert hashlib.sha256(data).hexdigest() == entry['sha256']
        assert entry['found'] == entry['wanted']
    checks['verified_public_corpora'] = len(corpus_manifest)

    generator = RAW / 'dataset_creation/3_relevance_labeling/LABEL2RM.py'
    tree_entry = next(e for e in read(OUT / 'upstream-tree.json')['tree']
                      if e['path'] == 'dataset_creation/3_relevance_labeling/LABEL2RM.py')
    data = generator.read_bytes()
    assert hashlib.sha1(('blob ' + str(len(data)) + '\0').encode() + data).hexdigest() == tree_entry['sha']
    node = next(n for n in ast.walk(ast.parse(generator.read_text())) if isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == 'sub_collections' for t in n.targets))
    source_order = ast.literal_eval(node.value)
    expected = {}
    for source in source_order:
        expected[source] = []
        with next((RAW / 'dataset/search_results' / source).glob('*.txt')).open() as handle:
            for line in handle:
                qid, _, docid, rank, _, _ = line.split()
                if int(rank) < 10:
                    expected[source].append((qid, docid))
    qrels = [line.split() for line in (RAW / 'dataset/qrels/BEIR-QRELS-RM.txt').read_text().splitlines()]
    recovered, _ = recover([qrels[i:i+7900] for i in range(0, len(qrels), 7900)], source_order, expected)
    labels = read(OUT / 'source-aware/labels.json')
    for qid, rows in labels.items():
        for cid, grade in rows.items():
            assert recovered[qid, cid] == grade
    checks['source_aware_labels_recovered_again'] = len(recovered)

    full = {p['query_id']: p for p in read(OUT / 'packets.json')}
    recovered_text = {p['query_id']: p for p in read(OUT / 'public-text-recovery/packets.json')}
    public = {p['query_id']: p for p in read(OUT / 'public-six/packets.json')}
    queries = {str(p['_id']): p['text'] for p in map(json.loads, (OUT / 'metadata/requests.jsonl').read_text().splitlines())}
    assert set(full) == set(public) == set(labels) == set(sample['query_ids'])
    source_lines = {}
    for r in read(OUT / 'selected-run-lines.json'):
        qid, _, docid, rank, score, _ = r['raw_line'].split()
        source_lines[qid, r['source'] + '::' + docid] = (int(rank) + 1, float(score))
    assert len(source_lines) == 12800
    for qid, packet in full.items():
        for c in packet['candidates']:
            assert source_lines[qid, c['id']] == (c['rank'], c['score'])
    corpus_texts = {}
    wanted = {c['id'] for p in public.values() for c in p['candidates']}
    for source in corpus_manifest:
        with zipfile.ZipFile(RAW / (source + '.zip')) as archive:
            with archive.open(source + '/corpus.jsonl') as handle:
                for line in handle:
                    row = json.loads(line)
                    cid = source + '::' + str(row['_id'])
                    if cid in wanted:
                        corpus_texts[cid] = (f"Title: {row['title']}\nText:{row['text']}\n"
                                             if 'title' in row else row['text'])
    assert set(corpus_texts) == wanted
    for qid, packet in public.items():
        assert set(packet) == {'query_id', 'question', 'query_sha256', 'candidates'}
        assert packet['question'] == full[qid]['question'] == queries[qid]
        assert packet['query_sha256'] == hashlib.sha256(packet['question'].encode()).hexdigest()
        assert len(full[qid]['candidates']) == len(labels[qid]) == 160
        assert {c['id'] for c in full[qid]['candidates']} == set(labels[qid])
        originals = {c['id']: c for c in recovered_text[qid]['candidates'] if c['source'] in corpus_manifest}
        assert len(originals) == len(packet['candidates']) == 60
        assert {c['id'] for c in packet['candidates']} == set(originals)
        assert Counter(c['source'] for c in packet['candidates']) == Counter({s: 10 for s in corpus_manifest})
        for c in packet['candidates']:
            assert set(c) == {'id', 'source', 'docid', 'rank', 'score', 'text', 'view_sha256', 'truncated', 'original_text_sha256'}
            original = originals[c['id']]
            assert original['text'] == corpus_texts[c['id']]
            assert c['id'] == c['source'] + '::' + c['docid']
            assert all(c[k] == original[k] for k in ['source', 'docid', 'rank', 'score'])
            assert c['text'] == ' '.join(original['text'].split()[:256])
            assert c['truncated'] == (len(original['text'].split()) > 256)
            assert c['view_sha256'] == hashlib.sha256(c['text'].encode()).hexdigest()
            assert c['original_text_sha256'] == hashlib.sha256(original['text'].encode()).hexdigest()
        expected_order = sorted(originals, key=lambda cid: hashlib.sha256((SEED + ':view:' + qid + ':' + cid).encode()).hexdigest())
        assert [c['id'] for c in packet['candidates']] == expected_order
    checks['complete_blind_public_packets'] = len(public)

    vectors = read(OUT / 'public-six/embeddings.json')
    for vector in vectors.values():
        assert len(vector) == 384 and all(math.isfinite(v) for v in vector)
        assert abs(math.fsum(v*v for v in vector) - 1) < 1e-6
    model = read(OUT / 'public-six/embedding-model.json')
    for name, expected_hash in model['files_sha256'].items():
        assert sha(Path(model['path']) / name) == expected_hash
    originals = {(r['query_id'], r['method']): r['ranking'] for r in read(OUT / 'baseline-results.json')}
    for scope, packets, count in [('source-aware', full, 4), ('public-six', public, 6)]:
        results = read(OUT / scope / 'baseline-results.json')
        assert len(results) == 80 * count
        assert len({(r['query_id'], r['method']) for r in results}) == len(results)
        summary = read(OUT / scope / 'summary.json')
        scores = defaultdict(list)
        for result in results:
            qid, method = result['query_id'], result['method']
            packet = packets[qid]
            rows = packet['candidates']
            lab = {c['id']: labels[qid][c['id']] for c in rows}
            if method in ['round_robin', 'rank_reciprocal', 'score_minmax', 'score_zscore']:
                order = merge(qid, rows, method)
            else:
                score = (bm25(packet['question'], [{'quote_id': c['id'], 'content': c['text']} for c in rows])
                         if method == 'global_bm25' else
                         {c['id']: similarity(vectors[packet['query_sha256']], vectors[c['view_sha256']]) for c in rows})
                order = sorted(lab, key=lambda cid: (-score[cid], hashlib.sha256((SEED + ':' + qid + ':' + cid).encode()).hexdigest()))
            assert order == result['ranking']
            if scope == 'source-aware':
                assert order == originals[qid, method]
            for k in [5, 10]:
                actual = metrics(order, lab, k)
                assert actual == result['metrics'][str(k)]
                scores[method, k].append(actual['ndcg'])
        for (method, k), values in scores.items():
            assert len(values) == 80
            assert math.fsum(values)/80 == summary['ndcg'][method][str(k)]['known_mean']
        checks[scope + '_rankings_and_metrics_recomputed'] = len(results)
    checks['six_source_no_positive_queries_retained'] = sum(all(labels[qid][c['id']] == 0 for c in p['candidates']) for qid, p in public.items())
    assert checks['six_source_no_positive_queries_retained'] == 11

    jobs = read(OUT / 'public-six/pending-selector-jobs.json')
    assert len(jobs) == len({j['name'] for j in jobs}) == 80
    for job in jobs:
        p = public[job['name'].removeprefix('select-v13-')]
        assert job['status'] == 'not_submitted' and job['model'] is None
        assert job['selected_count'] == 5
        assert job['allowed_ids'] == [c['id'] for c in p['candidates']]
        payload = json.loads(job['prompt'].split('\nINPUT:\n', 1)[1])
        assert payload == {'question': p['question'], 'selection_budget': 5,
                           'candidates': [{k: c[k] for k in ['id', 'source', 'rank', 'text']} for c in p['candidates']]}
    checks['pending_jobs_without_labels_or_generated_answers'] = len(jobs)
    checks['v13_llm_calls'] = 0
    for name in ['outputs/native-context-v12-run/seal.json', 'outputs/native-context-v12-stage2/delivery-seal.json']:
        seal = read(ROOT / name)
        for file, expected_hash in seal['artifact_files'].items():
            assert sha(ROOT / file) == expected_hash, file
        checks[name] = len(seal['artifact_files'])
    print(json.dumps({'passed': True, 'checks': checks}, indent=2))


if __name__ == '__main__':
    main()
