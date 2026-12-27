import importlib.util
import json
import math
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('herb_v14', ROOT/'scripts/herb_fusion_v14.py')
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


class HerbFusionTests(unittest.TestCase):
    def test_stemming_repairs_plural_failure(self):
        index = mod.BM25([{'id':'a','text':'avocados'}, {'id':'b','text':'avocado'}, {'id':'c','text':'pear'}])
        scores = index.scores('avocado')
        self.assertEqual(scores['a'],scores['b'])
        self.assertNotIn('c',scores)

    def test_bm25_numeric_reference(self):
        index = mod.BM25([{'id':'a','text':'pear pear plum'}, {'id':'b','text':'plum'}])
        scores = index.scores('pear')
        expected = math.log(1+(2-1+.5)/(1+.5))*2*2.2/(2+1.2*(.25+.75*3/2))
        self.assertAlmostEqual(scores['a'],expected)
        self.assertEqual(index.scores('unknown'),{})

    def test_raw_renderer_ignores_annotation_fields(self):
        raw={'id':'x','type':'report','author':'eid_x','date':'2026','document_link':'internal',
             'content':'public content','ground_truth':['SECRET_LABEL'],'citations':['SECRET_CITATION']}
        text=mod.artifact_text('ProductA','documents',raw)
        self.assertIn('public content',text)
        self.assertNotIn('SECRET',text)

    def test_output_writer_refuses_overwrite(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'x.json';mod.write(p,{'a':1})
            with self.assertRaises(FileExistsError):mod.write(p,{'a':2})
            self.assertEqual(mod.read(p),{'a':1})

    def test_frozen_candidates_are_exact_gold_free_corpus_chunks(self):
        corpus={c['id']:c for c in mod.read(mod.OUT/'corpus.json')}
        for p in (mod.OUT/'requests').glob('*.json'):
            req=mod.read(p)
            self.assertEqual(len(req['candidates']),50)
            self.assertEqual(len({c['id'] for c in req['candidates']}),50)
            for c in req['candidates']:
                self.assertEqual(c['text'],corpus[c['id']]['text'])
                self.assertLessEqual(len(c['text'].split()),180)
                self.assertNotIn('ground_truth',c)
                self.assertNotIn('citations',c)

    def test_pre_gold_inputs_and_answers_unchanged(self):
        seal=mod.read(mod.OUT/'pre-gold-seal.json')
        for path,sha in seal['sha256'].items():
            self.assertEqual(mod.digest(mod.OUT/path),sha,path)

    def test_actual_answer_ids_must_have_selected_support(self):
        decisions=mod.read(mod.OUT/'assistant-decisions.json')+mod.read(mod.OUT/'ordinary-answers.json')
        for a in decisions:
            methods=mod.read(mod.OUT/'baselines'/f"{a['question_id']}.json")['methods']
            selected=a['selected'] if 'selected' in a else methods[a['method']]
            req=mod.read(mod.OUT/'requests'/f"{a['question_id']}.json")
            byid={c['candidate_id']:c for c in req['candidates']}
            self.assertEqual(set(a['employee_ids']),set(a['support']))
            for eid,cs in a['support'].items():
                self.assertTrue(set(cs)<=set(selected))
                self.assertTrue(any(eid in byid[c]['text'] for c in cs))


if __name__=='__main__':unittest.main()
