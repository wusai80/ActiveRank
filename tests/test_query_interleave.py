import unittest

from activeprobe.query_interleave import interleave_queries
from activeprobe.need_query_retrieval import fuse_rankings


class QueryInterleaveTest(unittest.TestCase):
    def test_unique_need_top_hit_survives_consensus(self):
        corpus = ['shared', 'other', 'unique', 'tail']
        queries = [['unique', 'shared', 'other', 'tail'],
                   ['shared', 'other', 'tail', 'unique'],
                   ['shared', 'other', 'tail', 'unique']]
        result, _ = interleave_queries(queries, corpus, depth=2)
        self.assertIn('unique', result[:3])
        self.assertIn('shared', result[:3])
        self.assertEqual(len(result), len(set(result)))

    def test_duplicate_heads_do_not_consume_extra_slots(self):
        result, trace = interleave_queries([['a', 'b', 'c'], ['a', 'c', 'b']],
                                          ['a', 'b', 'c'])
        self.assertEqual(result, ['a', 'c', 'b'])
        self.assertEqual(trace[1]['query_rank'], 2)

    def test_same_candidate_pool_as_rrf(self):
        corpus = list('abcdef')
        queries = [list('cabdef'), list('dbcaef')]
        result, trace = interleave_queries(queries, corpus, depth=2)
        _, votes = fuse_rankings(queries, corpus, depth=2)
        self.assertEqual(set(result[:len(trace)]), set(votes))
        self.assertEqual(result[len(trace):], [d for d in corpus if d not in votes])

    def test_empty_queries_keep_fallback(self):
        self.assertEqual(interleave_queries([], ['c', 'a', 'b']), (['c', 'a', 'b'], []))

    def test_rejects_corrupt_rankings(self):
        for ranking in [['a', 'a'], ['a', 'foreign'], ['a']]:
            with self.assertRaises(ValueError):
                interleave_queries([ranking], ['a', 'b'])

    def test_query_top_hits_appear_in_first_query_count_slots(self):
        import itertools
        corpus = list('abcd')
        permutations = list(itertools.permutations(corpus))
        for first in permutations:
            for second in permutations:
                result, _ = interleave_queries([first, second], corpus)
                self.assertLess(result.index(first[0]), 2)
                self.assertLess(result.index(second[0]), 2)


if __name__ == '__main__':
    unittest.main()
