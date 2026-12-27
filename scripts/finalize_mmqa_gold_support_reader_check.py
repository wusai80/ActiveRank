"""Finish scoring from immutable receipts, using a cached local dependency wheel."""
import sys
from pathlib import Path
import mmqa_gold_support_reader_check as a

wheel=Path('/Users/wusai/Library/Caches/pip/wheels/3f/92/b7/eb4483edaab986632f586a777a6fcbef8d1fe0cb212b5f26a8/word2number-1.1-py3-none-any.whl')
assert wheel.is_file()
sys.path.insert(0,str(wheel))


def cached_only(job_id,workspace,prompt,reader=False):
    directory=a.OUT/'calls'/job_id
    assert (directory/'validated.json').exists(),'No new inference permitted'
    result=a.e.load(directory/'validated.json')
    assert a.e.sha(directory/'stdout.jsonl')==result['trace_sha256']
    assert a.e.load(directory/'started.json')['prompt']==prompt
    return result


if __name__=='__main__':
    a.bind()
    a.e.save(a.OUT/'protocol-amendment-local-dependency.json',{
        'reason':'Both model calls completed; official scoring failed because the old temporary word2number package files were unavailable.',
        'resolution':'Import word2number1.1 directly from an existing local cached wheel. Re-run local finalization with transport replaced by a read-only receipt loader.',
        'new_model_calls':0,'prompts_or_model_outputs_changed':False,
        'wheel':str(wheel),'wheel_sha256':a.e.sha(wheel),'finalizer_sha256':a.e.sha(__file__)})
    a.e.transport.call=cached_only
    a.run()
