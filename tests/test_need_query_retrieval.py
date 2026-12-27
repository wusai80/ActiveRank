import unittest
from activeprobe.need_query_retrieval import validate_queries, fuse_rankings


class NeedQueryTest(unittest.TestCase):
    def fixture(self):
        p = {'question': 'What color hair does the actor have?',
             'documents': [{'id': 'T01', 'title': 'Cast', 'content': 'The character is voiced by Alex Example.'}],
             'images': [], 'frozen_requirements': [{'id': 'N1', 'sources': ['image'], 'relation': 'Hair color of the actor'}]}
        r = {'answers': [], 'evidence_ids': [], 'insufficient_evidence': True,
             'queries': {'text': [], 'image': [{'need_ids': ['N1'], 'query': 'Alex Example portrait hair', 'entities': [{'value': 'Alex Example', 'evidence_id': 'T01'}]}]},
             'fallback_reasons': {'text': 'No text need', 'image': ''}}
        return p, r

    def test_grounded_bridge_can_drive_image_query(self):
        p, r = self.fixture()
        self.assertEqual(validate_queries(r, p)['image_queries'], 1)

    def test_invented_bridge_rejected(self):
        p, r = self.fixture(); r['queries']['image'][0]['entities'][0]['value'] = 'Invented Person'
        with self.assertRaises(ValueError): validate_queries(r, p)

    def test_unseen_evidence_rejected(self):
        p, r = self.fixture(); r['queries']['image'][0]['entities'][0]['evidence_id'] = 'T03'
        with self.assertRaises(ValueError): validate_queries(r, p)

    def test_unknown_need_rejected(self):
        p, r = self.fixture(); r['queries']['image'][0]['need_ids'] = ['N2']
        with self.assertRaises(ValueError): validate_queries(r, p)

    def test_need_ranking_can_retrieve_outside_old_head(self):
        original = ['a', 'b', 'c', 'target']
        result, _ = fuse_rankings([['target', 'c', 'a', 'b']], original, depth=2)
        self.assertEqual(result, ['target', 'c', 'a', 'b'])

    def test_empty_queries_preserve_original_exactly(self):
        original = ['b', 'a', 'c']; result, _ = fuse_rankings([], original)
        self.assertEqual(result, original)

    def test_corpus_change_rejected(self):
        with self.assertRaises(ValueError): fuse_rankings([['a', 'foreign']], ['a', 'b'])


if __name__ == '__main__': unittest.main()
