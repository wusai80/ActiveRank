import copy
import unittest

from activeprobe.atomic_reader_v18 import answer_kind, make_request, prompt, validate_answer


class AtomicReaderTests(unittest.TestCase):
    def context(self, question='Who wrote the book?'):
        return {'qid': 'private-case', 'question': question, 'common_table': None,
                'evidence': [{'id': 'T1', 'library': 'text', 'modality': 'text', 'title': 'Source',
                              'text': 'Source passage.', 'retrieval_features': {'rank': 1},
                              'gold_answer': 'never transmit'}]}

    def answer(self, request, values):
        return {'request_id': request['request_id'], 'answer': values,
                'citations': ['T1'], 'unresolved': []}

    def test_final_sentence_boolean_question(self):
        self.assertEqual(answer_kind('The artist is pictured above. Is she holding a microphone?'), 'yes_no')
        self.assertEqual(answer_kind('Which film was released first?'), 'short_answer')
        req = make_request(self.context('Is the author named?'))
        validate_answer(req, self.answer(req, ['yes']))
        validate_answer(req, self.answer(req, ['YES']))
        with self.assertRaises(ValueError):
            validate_answer(req, self.answer(req, ['Yes, the author is named.']))

    def test_blind_whitelisted_context(self):
        req = make_request(self.context())
        text = prompt(req)
        self.assertNotIn('private-case', text)
        self.assertNotIn('never transmit', text)
        self.assertNotIn('retrieval_features', text)
        self.assertEqual(req['evidence'][0]['text'], 'Source passage.')

    def test_binding_and_unknown_citation(self):
        req = make_request(self.context())
        answer = self.answer(req, ['Person X'])
        answer['request_id'] = 'different'
        with self.assertRaises(ValueError): validate_answer(req, answer)
        answer = self.answer(req, ['Person X']); answer['citations'] = ['TABLE']
        with self.assertRaises(ValueError): validate_answer(req, answer)
        changed = copy.deepcopy(req); changed['question'] = 'Different?'
        with self.assertRaises(ValueError): validate_answer(changed, self.answer(req, ['Person X']))

    def test_duplicate_rejected_without_rewriting(self):
        req = make_request(self.context()); answer = self.answer(req, ['Person X', 'person  x'])
        original = copy.deepcopy(answer)
        with self.assertRaises(ValueError): validate_answer(req, answer)
        self.assertEqual(answer, original)

    def test_names_and_multiple_requested_entities_not_trimmed(self):
        req = make_request(self.context('Which books are listed?'))
        answer = self.answer(req, ['A Very Long Book Title With More Than Eight Ordinary Words', 'Book (Part Two)'])
        self.assertEqual(validate_answer(req, answer), answer)

    def test_order_matters_and_no_automatic_semantic_repair(self):
        context = self.context()
        other = dict(context['evidence'][0], id='T2', text='Different source.')
        context['evidence'].append(other)
        forward = make_request(context)
        context['evidence'].reverse()
        self.assertNotEqual(forward['request_id'], make_request(context)['request_id'])
        # Generic entity verbosity cannot be ruled out safely by a word-count cap.
        verbose = self.answer(forward, ['The answer is Person X, according to the source.'])
        self.assertEqual(validate_answer(forward, verbose), verbose)


if __name__ == '__main__':
    unittest.main()
