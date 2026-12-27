import copy
import unittest

from activeprobe.conditional_rank_v2 import canonicalize, materialize, rank_exchanges, score_exchange
from test_conditional_rank import packet, route


def duplicate(p, index):
    cloned = copy.deepcopy(p['atoms'][index])
    cloned['id'] += '-copy'
    for r in cloned['routes']:
        r['id'] += '-copy'
    p['atoms'].append(cloned)


class ExactDedupTests(unittest.TestCase):
    def test_duplicate_cannot_turn_equal_tradeoff_into_gain(self):
        p = packet([(1, [route('a', ['a'])]), (1, [route('c', ['c'])])])
        before = score_exchange(p, ['a'], ['c'])
        duplicate(p, 1)
        after = score_exchange(p, ['a'], ['c'])
        self.assertEqual(before['delta'], [0., 0.])
        self.assertEqual(before['delta'], after['delta'])
        self.assertEqual(len(canonicalize(p)[0]['atoms']), 2)

    def test_conflicting_importance_requires_review(self):
        p = packet([(1, [route('a', ['a'])])])
        duplicate(p, 0)
        p['atoms'][-1]['importance'] = 2
        with self.assertRaises(ValueError):
            canonicalize(p)

    def test_different_support_is_not_silently_merged(self):
        p = packet([(1, [route('a', ['a'])])])
        duplicate(p, 0)
        p['atoms'][-1]['routes'][0]['support'] = [0., 1.]
        self.assertEqual(len(canonicalize(p)[0]['atoms']), 2)

    def test_reader_uses_sources_and_binds_original_packet(self):
        p = packet([(1, [route('a', ['a'])]), (1, [route('c', ['c'])])])
        duplicate(p, 1)
        result = rank_exchanges(p)
        self.assertEqual(len(result['exact_duplicate_merges']), 1)
        context = materialize(p, result)
        self.assertEqual(set(context['documents'][0]), {'id', 'text'})
        p['review']['scope_note'] = 'changed'
        with self.assertRaises(ValueError):
            materialize(p, result)


if __name__ == '__main__':
    unittest.main()
