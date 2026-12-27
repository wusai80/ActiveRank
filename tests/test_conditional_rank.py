import copy
import unittest

from activeprobe.conditional_rank import (additive_control, materialize, rank_exchanges,
                                         score_exchange, validate)


def route(name, docs, support=(1., 1.)):
    return {'id': name, 'requires': docs, 'support': list(support),
            'quotes': [{'document_id': d, 'text': 'source ' + d} for d in docs],
            'rationale': 'Synthetic test evidence; not experimental data.'}


def packet(atoms):
    return {'schema_version': 1, 'query_id': 'synthetic', 'request': 'Resolve A and B.',
            'documents': [{'id': d, 'text': 'source ' + d, 'prior_rank': i}
                          for i, d in enumerate(['a', 'b', 'c', 'd'], 1)],
            'baseline_ids': ['a', 'b'], 'facets': ['facts'], 'decision_margin': 0.,
            'atoms': [{'id': str(i), 'facet': 'facts', 'description': 'fact ' + str(i),
                       'importance': weight, 'routes': routes}
                      for i, (weight, routes) in enumerate(atoms)],
            'review': {'reviewed_ids': ['a', 'b', 'c', 'd'],
                       'unmapped_content': {d: [] for d in ['a', 'b', 'c', 'd']}},
            'budget': {'max_documents': 2, 'max_source_words': 10,
                       'max_swaps': 2, 'max_evaluations': 100}}


class ConditionalRankTests(unittest.TestCase):
    def test_repeated_support_does_not_add_utility(self):
        p = packet([(1, [route('a', ['a']), route('copy', ['c'])])])
        self.assertEqual(score_exchange(p, ['b'], ['c'])['delta'], [0., 0.])
        self.assertEqual(rank_exchanges(p)['decision'], 'abstain')

    def test_losing_last_support_is_a_cost(self):
        p = packet([(1, [route('a', ['a'])]), (1, [route('b', ['b'])])])
        self.assertEqual(score_exchange(p, ['a'], ['c'])['delta'], [-.5, -.5])

    def test_shared_uncertainty_cancels(self):
        p = packet([(1, [route('uncertain', ['a'], (.2, .8))])])
        self.assertEqual(score_exchange(p, [], [])['delta'], [0., 0.])
        self.assertEqual(score_exchange(p, ['b'], ['c'])['delta'], [0., 0.])

    def test_same_candidate_has_context_dependent_gain(self):
        p = packet([(1, [route('a', ['a'])]),
                    (1, [route('new', ['c']), route('already_present', ['d'])])])
        self.assertEqual(score_exchange(p, ['b'], ['c'])['delta'], [.5, .5])
        p['baseline_ids'] = ['a', 'd']
        self.assertEqual(score_exchange(p, ['d'], ['c'])['delta'], [0., 0.])

    def test_shared_evidence_tightens_changed_interval(self):
        p = packet([(1, [route('shared', ['a'], (.4, .7)),
                         route('old', ['b'], (.2, .9)), route('new', ['c'], (.5, .8))])])
        lo, hi = score_exchange(p, ['b'], ['c'])['delta']
        self.assertAlmostEqual(lo, -.4)
        self.assertAlmostEqual(hi, .4)

    def test_new_uncertain_evidence_requires_positive_lower_gain(self):
        p = packet([(1, [route('tentative', ['c'], (0., 1.))])])
        self.assertEqual(score_exchange(p, ['b'], ['c'])['delta'], [0., 1.])
        self.assertEqual(rank_exchanges(p)['decision'], 'abstain')

    def test_clear_gain_and_source_only_materialization(self):
        p = packet([(1, [route('a', ['a'])]), (1, [route('new', ['c'])])])
        result = rank_exchanges(p)
        self.assertEqual(result['selected_ids'], ['a', 'c'])
        context = materialize(p, result)
        self.assertEqual(set(context), {'query_id', 'request', 'documents'})
        self.assertEqual(set(context['documents'][0]), {'id', 'text'})
        modified = copy.deepcopy(p)
        modified['documents'][0]['text'] += ' changed'
        with self.assertRaises(ValueError):
            materialize(modified, result)

    def test_joint_gain_requires_both_documents(self):
        p = packet([(1, [route('a', ['a'])]), (3, [route('joint', ['c', 'd'])])])
        self.assertEqual(score_exchange(p, ['b'], ['c'])['delta'], [0., 0.])
        self.assertEqual(score_exchange(p, ['a', 'b'], ['c', 'd'])['delta'], [.5, .5])
        self.assertEqual(rank_exchanges(p)['selected_ids'], ['c', 'd'])
        self.assertNotEqual(additive_control(p)['selected_ids'], ['c', 'd'])

    def test_word_budget_and_incomplete_loss_review_block_swap(self):
        p = packet([(1, [route('a', ['a'])]), (1, [route('c', ['c'])])])
        p['documents'][2]['text'] += ' long' * 20
        self.assertEqual(rank_exchanges(p)['decision'], 'abstain')
        p['documents'][2]['text'] = 'source c'
        p['review']['unmapped_content']['b'] = ['Unmapped potentially relevant fact']
        self.assertEqual(rank_exchanges(p)['decision'], 'abstain')

    def test_quote_and_interval_validation(self):
        p = packet([(1, [route('a', ['a'])])])
        p['atoms'][0]['routes'][0]['quotes'][0]['text'] = 'invented'
        with self.assertRaises(ValueError):
            validate(p)
        p['atoms'][0]['routes'][0]['quotes'][0]['text'] = 'source a'
        p['atoms'][0]['routes'][0]['support'] = [0., float('nan')]
        with self.assertRaises(ValueError):
            validate(p)

    def test_capped_search_reports_incompleteness(self):
        p = packet([(1, [route('a', ['a'])]), (3, [route('joint', ['c', 'd'])])])
        p['budget']['max_evaluations'] = 1
        result = rank_exchanges(p)
        self.assertFalse(result['search_complete'])
        self.assertEqual(result['evaluated_exchanges'], 1)
        self.assertEqual(result['possible_exchanges'], 5)


if __name__ == '__main__':
    unittest.main()
