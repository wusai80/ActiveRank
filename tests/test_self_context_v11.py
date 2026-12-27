import json
import unittest
from copy import deepcopy
from scripts.self_context_v11 import parse_events, make_branches, grades_check, answer_check, ordinary, OLD, read


class SelfContextTests(unittest.TestCase):
    def test_rejects_tool_access_even_with_successful_result(self):
        rows = [{'type': 'system', 'subtype': 'init'}, {'type': 'tool_call'},
                {'type': 'result', 'subtype': 'success', 'result': '{"answer":"x"}'}]
        with self.assertRaises(ValueError):
            parse_events('\n'.join(map(json.dumps, rows)))

    def test_rejects_nested_tool_use(self):
        rows = [{'type': 'system', 'subtype': 'init'},
                {'type': 'assistant', 'message': {'content': [{'type': 'tool_use'}]}},
                {'type': 'result', 'subtype': 'success', 'result': '{}'}]
        with self.assertRaises(ValueError):
            parse_events('\n'.join(map(json.dumps, rows)))

    def test_plain_and_fenced_result(self):
        for result in ['{"ok":true}', '```json\n{"ok":true}\n```']:
            rows = [{'type': 'system', 'subtype': 'init', 'model': 'test'},
                    {'type': 'result', 'subtype': 'success', 'result': result}]
            self.assertEqual(parse_events('\n'.join(map(json.dumps, rows)))[0], {'ok': True})

    def test_branch_isolation_and_dedup(self):
        state = {'q_id': 1, 'question': 'q', 'observations': [{'quote_id': 'e', 'content': 'seen'}],
                 'initial_answer': {'answer': 'unknown', 'citations': []},
                 'candidates': [{'quote_id': str(i), 'content': 'hidden ' + str(i)} for i in range(6)]}
        original = deepcopy(state)
        choices = [{'target': 'A', 'q_id': 1, 'actions': {'s': ['0', '1']},
                    'methods': {'selector_A': 's', 'selector_B': 's', 'bm25': 's'}}]
        branches = make_branches([{'target': 'A', 'state': state}], choices)
        self.assertEqual(len(branches), 6)  # selected/control/full, each twice
        for b in branches:
            self.assertNotIn('candidates', b['payload'])
            self.assertNotIn('target', b['payload'])
            expected = ['e'] + b['added_ids']
            self.assertEqual([x['quote_id'] for x in b['payload']['observations']], expected)
        self.assertEqual(state, original)
        self.assertEqual(branches, make_branches([{'target': 'A', 'state': state}], choices))

    def test_no_unavailable_citation(self):
        with self.assertRaises(ValueError):
            answer_check({'answer': 'x', 'citations': ['secret']}, ['seen'])

    def test_grade_coverage_and_boolean_credit(self):
        p = {'answers': [{'id': 'a'}], 'required_units': [{'unit_id': 'u'}]}
        good = {'grades': [{'id': 'a', 'credits': {'u': 1}, 'extraneous_material_error': False, 'reason': 'supported'}]}
        grades_check(good, p)
        bad = deepcopy(good); bad['grades'][0]['credits']['u'] = True
        with self.assertRaises(ValueError):
            grades_check(bad, p)
        with self.assertRaises(ValueError):
            grades_check({'grades': good['grades'] * 2}, p)
        with self.assertRaises(ValueError):
            grades_check({'grades': []}, p)

    def test_cached_baseline_compatibility(self):
        s = read(OLD / 'states-without-answers.json')[0]
        s['initial_answer'] = {'answer': 'unknown', 'citations': []}
        result = ordinary(s, read(OLD / 'rankings.json')[str(s['q_id'])], read(OLD / 'embeddings.json')[str(s['q_id'])])
        self.assertEqual(set(result), {'bm25', 'rank', 'semantic'})
        self.assertTrue(all(v.startswith('set_') for v in result.values()))


if __name__ == '__main__':
    unittest.main()
