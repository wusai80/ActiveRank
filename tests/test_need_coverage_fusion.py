import unittest

from activeprobe.need_coverage_fusion import fuse_need_coverage
from activeprobe.need_query_retrieval import fuse_rankings


def q(text, needs, ranking):
    return {'query': text, 'need_ids': needs, 'ranking': list(ranking)}


class NeedCoverageFusionTest(unittest.TestCase):
    def test_specialist_survives_repeated_other_need(self):
        corpus = list('abcdef')
        queries = [q('specialist', ['A'], 'fabcde'), q('b1', ['B'], 'abcdef'),
                   q('b2', ['B'], 'bacdef')]
        order, audit = fuse_need_coverage(queries, corpus, ['A', 'B'], depth=2)
        self.assertEqual(set(order[:2]), {'a', 'f'})
        self.assertEqual(audit['trace'][1]['need_gains']['B'], 0)
        _, pool = fuse_rankings([r['ranking'] for r in queries], corpus, depth=2)
        self.assertEqual(set(order[:len(pool)]), set(pool))
        self.assertEqual(order[len(pool):], [d for d in corpus if d not in pool])

    def test_exact_duplicate_and_query_order_invariance(self):
        queries = [q('a', ['A'], 'abc'), q('b', ['B'], 'bca')]
        expected, _ = fuse_need_coverage(queries, list('abc'), ['A', 'B'])
        for rows in [queries + [queries[0]], list(reversed(queries))]:
            actual, _ = fuse_need_coverage(rows, list('abc'), ['A', 'B'])
            self.assertEqual(actual, expected)

    def test_single_need_preserves_consensus(self):
        rows = [q('a', ['A'], 'cabd'), q('b', ['A'], 'bcad')]
        expected, _ = fuse_rankings([r['ranking'] for r in rows], list('abcd'))
        actual, audit = fuse_need_coverage(rows, list('abcd'), ['A'])
        self.assertEqual(actual, expected)
        self.assertTrue(all(t['marginal_gain'] == 0 for t in audit['trace'][1:]))
        self.assertFalse(audit['tail_is_semantic_stop_signal'])

    def test_monotone_objective_diminishing_chosen_gain_and_full_permutation(self):
        rows = [q('a', ['A'], 'abcdef'), q('b', ['B'], 'fecdab'),
                q('ab', ['A', 'B'], 'cdabef')]
        order, audit = fuse_need_coverage(rows, list('abcdef'), ['A', 'B', 'unqueried'])
        gains = [t['marginal_gain'] for t in audit['trace']]
        objectives = [t['prefix_objective'] for t in audit['trace']]
        self.assertEqual(sorted(order), list('abcdef'))
        self.assertEqual(objectives, sorted(objectives))
        self.assertTrue(all(a + 1e-12 >= b for a, b in zip(gains, gains[1:])))
        self.assertEqual(audit['unqueried_needs'], ['unqueried'])

    def test_empty_queries_keep_fallback(self):
        order, audit = fuse_need_coverage([], list('cba'), ['A'])
        self.assertEqual(order, list('cba'))
        self.assertEqual(audit['trace'], [])

    def test_reject_invalid_inputs(self):
        for rows in [[q('x', ['unknown'], 'ab')], [q('x', [], 'ab')],
                     [q('x', ['A'], 'aa')], [q('x', ['A'], 'ac')]]:
            with self.assertRaises(ValueError):
                fuse_need_coverage(rows, list('ab'), ['A'])
        with self.assertRaises(ValueError):
            fuse_need_coverage([], list('aa'), ['A'])
        with self.assertRaises(ValueError):
            fuse_need_coverage([], list('ab'), ['A'], depth=0)


if __name__ == '__main__':
    unittest.main()
