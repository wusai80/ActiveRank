"""Output-only NumPy scalar serialization fix; no model calls or score changes."""
import json
from pathlib import Path
import time
import numpy as np
import mmqa_single_probe as e


def native(value):
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,dict):return {k:native(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [native(v) for v in value]
    return value


def main():
    protocol=e.verify()
    raw_save=e.save
    raw_save(e.OUT/'protocol-amendment-output-serialization.json',{
        'scope':'Convert numpy scalar result counters to equivalent builtin scalars when saving JSON. No model rerun, change of quotas, answers, metrics, sample or prompts.',
        'original_error':'Object of type int64 is not JSON serializable',
        'original_completed_results_sha256':e.sha(e.OUT/'evaluation/results.json'),
        'finalizer_sha256':e.sha(__file__),
        'validated_model_calls_before':len(list((e.OUT/'calls').glob('*/validated.json')))})
    e.save=lambda path,value:raw_save(path,native(value))
    e.evaluate(protocol)
    (e.OUT/'status.json').write_text(json.dumps({'phase':'complete','time':time.time(),'output_serialization_fix_only':True})+'\n')
    e.save(e.OUT/'manifest.json',{str(p.relative_to(e.OUT)):e.sha(p) for p in e.OUT.rglob('*') if p.is_file()})


if __name__=='__main__':main()
