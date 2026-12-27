"""Verify that calls cannot pass audit with missing images or outside reads."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

MODULE = Path(__file__).resolve().parents[1] / 'scripts/m3doc_grok_comparison.py'
spec = importlib.util.spec_from_file_location('comparison', MODULE)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


class TraceAuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.work = Path(self.temp.name) / 'workspace'
        self.work.mkdir()
        for name in ['input.json'] + [f'E{i:02d}.png' for i in range(1, 5)]:
            (self.work / name).write_bytes(b'test')
        self.trace = Path(self.temp.name) / 'stdout.jsonl'
        self.events = [{'type': 'tool_call', 'subtype': 'completed', 'tool_call': {
            'readToolCall': {'args': {'path': str(path)}, 'result': {'success': {'exceededLimit': False}}}}}
            for path in sorted(self.work.iterdir())]
        response = {'answers': ['a'], 'evidence_ids': ['E01'], 'insufficient_evidence': False}
        self.events += [{'type': 'assistant', 'message': {'content': [{'type': 'text', 'text': json.dumps(response)}]}},
                        {'type': 'result', 'is_error': False, 'usage': {'inputTokens': 50}}]

    def audit(self):
        self.trace.write_text('\n'.join(json.dumps(e) for e in self.events))
        return m.validate_trace(self.trace, self.work, reader=True)

    def test_valid_full_image_read(self):
        self.assertEqual(self.audit()['opened_images'], 4)

    def test_missing_image_rejected(self):
        self.events.pop(0)
        with self.assertRaisesRegex(AssertionError, 'Unread'):
            self.audit()

    def test_outside_file_rejected(self):
        self.events[0]['tool_call']['readToolCall']['args']['path'] = '/tmp/outside-gold.json'
        with self.assertRaisesRegex(AssertionError, 'Unexpected read'):
            self.audit()

    def test_shell_tool_rejected(self):
        self.events[0]['tool_call'] = {'shellToolCall': {'args': {'command': 'cat input.json'}}}
        with self.assertRaisesRegex(AssertionError, 'Unexpected tool'):
            self.audit()

    def test_truncated_read_rejected(self):
        self.events[0]['tool_call']['readToolCall']['result']['success']['exceededLimit'] = True
        with self.assertRaisesRegex(AssertionError, 'truncated'):
            self.audit()

    def test_exact_local_input_lookup_allowed(self):
        self.events.insert(0, {'type': 'tool_call', 'subtype': 'completed', 'tool_call': {
            'globToolCall': {'args': {'globPattern': 'input.json'}, 'result': {'success': {
                'pattern': 'input.json', 'path': '', 'files': ['./input.json'], 'totalFiles': 1}}}}})
        self.assertEqual(self.audit()['opened_images'], 4)

    def test_parent_glob_still_rejected(self):
        self.events.insert(0, {'type': 'tool_call', 'subtype': 'started', 'tool_call': {
            'globToolCall': {'args': {'globPattern': '../**/*.json'}}}})
        with self.assertRaisesRegex(AssertionError, 'Unexpected file lookup'):
            self.audit()

    def test_only_supplied_images_can_be_enumerated(self):
        self.events.insert(0, {'type': 'tool_call', 'subtype': 'completed', 'tool_call': {
            'globToolCall': {'args': {'globPattern': '*.png', 'targetDirectory': str(self.work)},
            'result': {'success': {'pattern': '*.png', 'path': str(self.work),
                                  'files': [f'E{i:02d}.png' for i in range(1, 5)], 'totalFiles': 4}}}}})
        self.assertEqual(self.audit()['opened_images'], 4)
        self.events[0]['tool_call']['globToolCall']['result']['success']['files'][0] = '../gold.png'
        with self.assertRaisesRegex(AssertionError, 'Unexpected lookup results'):
            self.audit()

    def test_other_directory_enumeration_rejected(self):
        self.events.insert(0, {'type': 'tool_call', 'subtype': 'started', 'tool_call': {
            'globToolCall': {'args': {'globPattern': '*.png', 'targetDirectory': '/tmp'}}}})
        with self.assertRaisesRegex(AssertionError, 'Outside workspace'):
            self.audit()

    def test_recursive_png_equivalent_only_in_flat_supplied_workspace(self):
        self.events.insert(0, {'type': 'tool_call', 'subtype': 'completed', 'tool_call': {
            'globToolCall': {'args': {'globPattern': '**/*.png'}, 'result': {'success': {
                'pattern': '**/*.png', 'path': '',
                'files': [f'./E{i:02d}.png' for i in range(1, 5)], 'totalFiles': 4}}}}})
        self.assertEqual(self.audit()['opened_images'], 4)
        (self.work / 'extra').mkdir()
        with self.assertRaisesRegex(AssertionError, 'flat supplied-only'):
            self.audit()

    def test_glob_spellings_share_same_known_file_boundary(self):
        for pattern, names in [('**/*', ['input.json'] + [f'E{i:02d}.png' for i in range(1, 5)]),
                               ('**/*.json', ['input.json']),
                               ('./**/input.json', ['input.json']),
                               ('./*.png', [f'E{i:02d}.png' for i in range(1, 5)])]:
            with self.subTest(pattern=pattern):
                e = {'type': 'tool_call', 'subtype': 'completed', 'tool_call': {
                    'globToolCall': {'args': {'globPattern': pattern}, 'result': {'success': {
                        'pattern': pattern, 'path': '', 'files': names, 'totalFiles': len(names)}}}}}
                self.events.insert(0, e)
                self.assertEqual(self.audit()['opened_images'], 4)
                self.events.pop(0)

    def test_brace_glob_checks_actual_files_not_python_glob_dialect(self):
        names = ['input.json'] + [f'E{i:02d}.png' for i in range(1, 5)]
        self.events.insert(0, {'type': 'tool_call', 'subtype': 'completed', 'tool_call': {
            'globToolCall': {'args': {'globPattern': '*.{png,json}'}, 'result': {'success': {
                'pattern': '*.{png,json}', 'path': '', 'files': names, 'totalFiles': 5}}}}})
        self.assertEqual(self.audit()['opened_images'], 4)
        self.events[0]['tool_call']['globToolCall']['result']['success']['files'][0] = '../extra.json'
        with self.assertRaisesRegex(AssertionError, 'Unexpected lookup results'):
            self.audit()

    def test_enumeration_cannot_substitute_for_image_read(self):
        self.events.pop(0)
        names = [f'E{i:02d}.png' for i in range(1, 5)]
        self.events.insert(0, {'type': 'tool_call', 'subtype': 'completed', 'tool_call': {
            'globToolCall': {'args': {'globPattern': '*.png'}, 'result': {'success': {
                'pattern': '*.png', 'path': '', 'files': names, 'totalFiles': 4}}}}})
        with self.assertRaisesRegex(AssertionError, 'Unread'):
            self.audit()


if __name__ == '__main__':
    unittest.main()
