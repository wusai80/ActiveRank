import importlib.util
import hashlib
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import herb_fusion_v15 as m


class ContextRecoveryTests(unittest.TestCase):
    def test_overlap_is_not_double_counted(self):
        self.assertEqual(m.covered_length([(0,180),(150,300),(0,180)]),300)
        self.assertEqual(m.covered_length([(0,20),(30,40)]),30)
        self.assertEqual(m.covered_length([]),0)

    def test_chunk_reconstruction_loses_no_tail(self):
        for length in [1,30,150,180,181,300,330,331,1000]:
            p={'id':'p','product':'P','library':'meetings','source':'meeting_transcripts',
               'text':' '.join(str(i) for i in range(length)),
               'spans':[{'artifact_id':'a','start':0,'end':length}]}
            chunks=m.chunks_for(p)
            self.assertEqual(m.covered_length([(c['offset'],c['end']) for c in chunks]),length)
            self.assertTrue(all(len(c['text'].split())<=180 for c in chunks))
            self.assertEqual(m.coverage(chunks,[p],'P',['a'])['full_citation_recall'],1)

    def test_partial_hit_is_not_full_document(self):
        p={'id':'p','product':'P','spans':[{'artifact_id':'a','start':0,'end':300}]}
        c={'parent_id':'p','product':'P','spans':[{'artifact_id':'a','start':0,'end':180}]}
        result=m.coverage([c],[p],'P',['a'])
        self.assertEqual(result['partial_citation_recall'],1)
        self.assertEqual(result['full_citation_recall'],0)

    def test_product_collision_does_not_count(self):
        p={'id':'p','product':'P','spans':[{'artifact_id':'a','start':0,'end':20}]}
        c={'parent_id':'other','product':'Q','spans':[{'artifact_id':'a','start':0,'end':20}]}
        self.assertEqual(m.coverage([c],[p],'P',['a'])['partial_citation_recall'],0)

    def test_source_boundaries_and_complete_slack_conservation(self):
        parents=m.read(m.OUT/'parents.json');byproduct={}
        for p in parents:
            if p['source']!='slack':continue
            if p['product'] not in byproduct:
                byproduct[p['product']]=m.read(m.RAW/'data/products'/f"{p['product']}.json")
            raw=byproduct[p['product']]
            indexed={a['id']:a for a in raw['slack']}
            keys={(indexed[s['artifact_id']]['Channel']['channelID'],
                   indexed[s['artifact_id']]['Message']['User']['timestamp'][:10]) for s in p['spans']}
            self.assertEqual(len(keys),1)
        self.assertEqual(sum(len(p['spans']) for p in parents if p['source']=='slack'),33632)

    def test_new_sample_is_fixed_and_excludes_old_answers(self):
        sample=m.read(m.OUT/'sample.json');old=m.read(m.OLD/'sample.json')
        exclude={q['id'] for q in old['questions']}
        eligible=[q for q in old['eligible_ids'] if q not in exclude]
        expected=sorted(eligible,key=lambda q:hashlib.sha256(f'{m.SEED}|{q}'.encode()).hexdigest())[:2]
        self.assertEqual([q['id'] for q in sample['questions']],expected)

    def test_frozen_gold_hidden_artifacts_unchanged(self):
        for name,sha in m.read(m.OUT/'pre-gold-seal.json')['artifact_files'].items():
            self.assertEqual(m.digest(m.OUT/name),sha,name)
        self.assertEqual(m.digest(m.OUT/'assistant-decisions.json'),m.read(m.OUT/'decision-lock.json')['sha256'])

    def test_all_candidate_views_reconstruct_from_parent(self):
        parents={p['id']:p for p in m.read(m.OUT/'parents.json')}
        pools=m.read(m.OUT/'retrieval-pools.json')
        self.assertEqual(len(pools),50)
        for pool in pools:
            self.assertEqual(len(pool['candidates']),50)
            for c in pool['candidates']:
                p=parents[c['parent_id']]
                self.assertEqual(c['text'],' '.join(p['text'].split()[c['offset']:c['end']]))
                self.assertEqual(c['product'],pool['question']['product'])
                self.assertNotIn('ground_truth',c)
                self.assertNotIn('citations',c)


if __name__=='__main__':unittest.main()
