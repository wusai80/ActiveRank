"""Preserve equivalent saved JSON; serialize NumPy counters in files and stdout."""
import json
from types import SimpleNamespace
import time
import mmqa_single_probe as e
from finalize_mmqa_single_probe import native


def main():
    protocol=e.verify();raw_save=e.save
    raw_save(e.OUT/'protocol-amendment-output-serialization-v2.json',{
        'scope':'Same output-only NumPy conversion as previous amendment; also handle console JSON and preserve existing semantically identical JSON despite nonsemantic dictionary-key order changes.',
        'no_model_calls':True,'no_scores_changed':True,
        'existing_results_sha256':e.sha(e.OUT/'evaluation/results.json'),
        'previous_finalizer_sha256':e.sha('scripts/finalize_mmqa_single_probe.py'),
        'finalizer_sha256':e.sha(__file__)})
    def guarded_save(path,value):
        value=native(value)
        if path.exists():
            assert json.loads(path.read_text())==value, f'Changed result values: {path}'
            return
        raw_save(path,value)
    e.save=guarded_save
    e.json=SimpleNamespace(loads=json.loads,dumps=lambda obj,*args,**kwargs:json.dumps(native(obj),*args,**kwargs))
    e.evaluate(protocol)
    (e.OUT/'status.json').write_text(json.dumps({'phase':'complete','time':time.time(),'output_serialization_fix_only':True})+'\n')
    guarded_save(e.OUT/'manifest.json',{str(p.relative_to(e.OUT)):e.sha(p) for p in e.OUT.rglob('*') if p.is_file()})


if __name__=='__main__':main()
