import copy
import unittest
from activeprobe.exploration_budget import allocate


def fixture():
    payload = {'documents': [{'id': 'T3', 'library': 'table', 'rank': 3}],
               'images': [{'id': f'I{i}', 'library': 'image', 'rank': i} for i in range(1, 5)]}
    model = {'needs': [{'id': 'N1', 'description': 'attribute', 'state': 'resolved'},
                       {'id': 'N2', 'description': 'visual condition', 'state': 'missing'}],
             'queues': {
                 'table': {'anchor_ids': ['T3'], 'search_need_ids': [], 'read_need_ids': [],
                           'action': 'sufficient', 'direction': 'high', 'priority': 'none', 'reason': 'attribute observed'},
                 'image': {'anchor_ids': [], 'search_need_ids': ['N2'], 'read_need_ids': [],
                           'action': 'explore', 'direction': 'high', 'priority': 'high', 'reason': 'relevant but no match in preview'}}}
    return model, payload, {'table': 8, 'image': 8}


class ExplorationTests(unittest.TestCase):
    def test_relevant_negative_preview_still_gets_tail_budget(self):
        result = allocate(*fixture())
        self.assertEqual(result['quotas'], {'table': 3, 'image': 5})
        self.assertEqual(result['prefix_floors'], {'table': 3, 'image': 1})
        self.assertTrue(all(s['kind'] == 'exploration' for s in result['steps']))

    def test_unobserved_anchor_rejected(self):
        model, payload, cap = fixture()
        model['queues']['image']['anchor_ids'] = ['I5']
        with self.assertRaises(AssertionError):
            allocate(model, payload, cap)

    def test_reading_difficulty_not_search_pressure(self):
        model, payload, cap = fixture()
        q = model['queues']['image']
        q.update(action='inspect_existing', search_need_ids=[], read_need_ids=['N2'], priority='none')
        result = allocate(model, payload, cap)
        self.assertEqual(result['exploration_weights']['image'], 0)
        self.assertTrue(all(s['kind'] == 'fixed_budget_filler' for s in result['steps']))

    def test_multi_queue_capacity_and_order(self):
        model, payload, cap = fixture()
        model['queues']['text'] = copy.deepcopy(model['queues']['image'])
        cap['text'] = 2
        result = allocate(model, payload, cap, budget=10)
        self.assertEqual(sum(result['quotas'].values()), 10)
        self.assertEqual(result['quotas']['text'], 2)
        self.assertGreaterEqual(result['quotas']['table'], 3)
        model['queues'] = dict(reversed(list(model['queues'].items())))
        self.assertEqual(result, allocate(model, payload, dict(reversed(list(cap.items()))), budget=10))

    def test_infeasible_anchors_rejected(self):
        model, payload, cap = fixture()
        model['queues']['image']['anchor_ids'] = ['I4']
        with self.assertRaisesRegex(AssertionError, 'floors exceed budget'):
            allocate(model, payload, cap, budget=6)


if __name__ == '__main__':
    unittest.main()
