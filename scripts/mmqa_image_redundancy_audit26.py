"""Image-only deduplication ablation; fixed thresholds, no new model calls."""
from functools import cache
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from activeprobe.image_redundancy import ImageRedundancy, fill_image_quota
import mmqa_single_grok_scale36 as engine

SOURCE = ROOT / 'outputs/mmqa-gpt-b30-h36-screened26-20261123'
OUT = ROOT / 'outputs/mmqa-image-redundancy-audit26-20261124'
load, write, sha, tree = engine.load, engine.write, engine.sha, engine.tree
POLICIES = {'exact_pixels': None, 'cosine_0.995': .995, 'cosine_0.90': .90}


def main():
    OUT.mkdir(exist_ok=False)
    source_protocol = load(SOURCE / 'protocol.json')
    ranks = load(SOURCE / 'rankings.json')
    catalog = {r['id']: r for r in load(engine.POOL / 'image-catalog.json')}
    receipts = load(engine.POOL / 'image-receipts.json')['files']
    embeddings = load(engine.POOL / 'image-embeddings.json')
    matrix = np.asarray(embeddings['image_embeddings'], dtype=np.float64)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    assert np.all(norms > 0)
    matrix /= norms
    vectors = {did: matrix[i] for i, did in enumerate(embeddings['image_ids'])}
    files = [Path(__file__), ROOT / 'activeprobe/image_redundancy.py', SOURCE / 'protocol.json',
             SOURCE / 'rankings.json', engine.POOL / 'image-catalog.json', engine.POOL / 'image-receipts.json',
             engine.POOL / 'image-embeddings.json']
    files += list((SOURCE / 'initial').glob('*.json')) + list((SOURCE / 'updates').glob('*.json'))
    hashes = {str(f): sha(f) for f in files}
    write(OUT / 'protocol.json', dict(budget=30, horizon=36, policies=POLICIES, new_llm_calls=0,
        input_hashes=hashes, scope='Same26 exposed questions. Image-only ablation; original text queue and quotas. No weak-match filtering. Thresholds frozen before this evaluation, not optimized on labels.',
        exact='Same canonical visual payload can share one image; retain original title/doc_id as a separate source alias. Metadata cost recorded separately. Initial2+2 reads are never refunded.',
        near='Cosine similarity alone never makes an evidence alias. A discarded non-identical image is not credited as retrieved support, even if the representative looks similar.',
        dynamic='Reuse old responses only until first changed image input. Then finish last valid quotas with frozen semantics. This is an offline diagnostic, not a fresh dynamic run.',
        limitation='Coverage does not measure final model answer invariance. No unread candidate beyond rank36 is scanned; unfilled source slots remain unused.'))

    @cache
    def canonical_hash(did):
        receipt = receipts[did]
        assert sha(Path(receipt['path'])) == receipt['sha256']
        with Image.open(receipt['path']) as image:
            rgba = ImageOps.exif_transpose(image).convert('RGBA')
            rgb = Image.alpha_composite(Image.new('RGBA', rgba.size, 'white'), rgba).convert('RGB')
            output = io.BytesIO()
            rgb.save(output, format='PNG')
            return hashlib.sha256(output.getvalue()).hexdigest()

    selections = []
    for q in source_protocol['questions']:
        order = ranks[q['qid']]
        records = [dict(id=f'I{k:02d}', rank=k, doc_id=did, title=catalog[did]['title'])
                   for k, did in enumerate(order['image_clip'][:36], 1)]
        image_hashes = {r['id']: canonical_hash(r['doc_id']) for r in records}
        image_vectors = {r['id']: vectors[r['doc_id']] for r in records}
        initial = load(SOURCE / 'initial' / (q['qid'] + '.json'))

        def select(arm, policy, a, quotas, **extra):
            assert sum(quotas.values()) <= 30
            result = fill_image_quota(records, image_hashes, image_vectors,
                                      a['state']['observed_prefix_depths']['image'], quotas['image'],
                                      POLICIES[policy])
            selected = dict(text=order['text'][:quotas['text']],
                            image=[order['image_clip'][int(eid[1:]) - 1] for eid in result['evidence_ids']])
            selections.append(dict(**q, arm=arm, policy=policy, requested_quotas=quotas,
                paid_counts=dict(text=quotas['text'], image=result['paid_count']),
                selected_doc_ids=selected, image_selection=result, **extra))

        for policy, threshold in POLICIES.items():
            select('frozen_initial', policy, initial, initial['plan']['quotas'])
            select('uniform_15_15', policy, initial, dict(text=15, image=15))
            a, reused, divergence = initial, [], None
            for n in range(1, 6):
                job = f"B30H36S{q['index']:02d}D{n}"
                path = SOURCE / 'updates' / (job + '.json')
                if not path.exists(): break
                update = load(path)
                assert update['commit']['before'] == a['state']['observed_prefix_depths']
                old = [r['id'] for r in records[:a['state']['observed_prefix_depths']['image']]]
                screen = ImageRedundancy(image_hashes, image_vectors, old, threshold)
                changed = []
                for r in update['commit']['records']:
                    if r['source'] != 'image': continue
                    eid = f"I{r['rank']:02d}"
                    d = screen.classify(eid)
                    if d['action'] != 'read': changed.append(dict(id=eid, **d))
                    else: screen.add(eid)
                if changed:
                    divergence = dict(job=job, changed_inputs=changed)
                    break
                request = load(SOURCE / 'calls' / job / 'request.json')
                assert request['image_hashes'] == {r['id'] + '.png': image_hashes[r['id']]
                    for r in records[:update['commit']['after']['image']]}
                a = update['gate']['allocation']
                reused.append(job)
                if update['gate']['finish_without_more_feedback']: break
            select('prefix_valid_replay_then_fill', policy, a, a['plan']['quotas'],
                   reused_feedback=reused, first_divergence=divergence, fresh_dynamic_run=False)
    write(OUT / 'selections.json', selections)
    assert all(sha(Path(f)) == digest for f, digest in hashes.items())
    write(OUT / 'selection-lock.json', tree(OUT))

    qids = {q['qid'] for q in source_protocol['questions']}
    with gzip.open(ROOT / 'data/mmqa/MMQA_train.jsonl.gz', 'rt') as f:
        labels = {q['qid']: q for line in f if (q := json.loads(line))['qid'] in qids}
    baseline = {r['qid']: r for r in load(SOURCE / 'evaluation/results.json') if r['arm'] == 'frozen_initial'}
    results = []
    for r in selections:
        supports = {s: {e['doc_id'] for e in labels[r['qid']]['supporting_context'] if e['doc_part'] == s}
                    for s in ('text', 'image')}
        missing = {s: sorted(supports[s] - set(r['selected_doc_ids'][s])) for s in supports}
        image = r['image_selection']
        approximate_drops = [d for d in image['decisions'] if d['action'] == 'near_discard']
        dropped_support = [d['rank'] for d in approximate_drops
                           if ranks[r['qid']]['image_clip'][d['rank'] - 1] in supports['image']]
        results.append(dict(index=r['index'], qid=r['qid'], arm=r['arm'], policy=r['policy'],
            covered=not any(missing.values()), missing=missing, paid_counts=r['paid_counts'],
            image_scan_depth=image['scanned_depth'], exact_aliases=len(image['aliases']),
            approximate_discards=len(approximate_drops), discarded_support_image_ranks=dropped_support,
            first_divergence=r.get('first_divergence')))
    summary = {}
    for arm, policy in sorted({(r['arm'], r['policy']) for r in results}):
        part = [r for r in results if r['arm'] == arm and r['policy'] == policy]
        summary[arm + '/' + policy] = dict(n=len(part), covered=sum(r['covered'] for r in part),
            paid_records=sum(sum(r['paid_counts'].values()) for r in part),
            exact_aliases=sum(r['exact_aliases'] for r in part),
            approximate_discards=sum(r['approximate_discards'] for r in part),
            wins=[r['index'] for r in part if r['covered'] and not baseline[r['qid']]['covered']],
            losses=[r['index'] for r in part if not r['covered'] and baseline[r['qid']]['covered']],
            support_discard_questions=[r['index'] for r in part if r['discarded_support_image_ranks']],
            divergence_questions=[r['index'] for r in part if r['first_divergence']])
    write(OUT / 'results.json', results)
    write(OUT / 'summary.json', summary)
    write(OUT / 'audit.json', dict(new_llm_calls=0, selections=len(selections),
          selection_frozen_before_labels=True, source_hashes_unchanged=True,
          fresh_dynamic_run=False, final_answer_invariance_tested=False))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__': main()
