"""Isolated visual-reader transport derived from the existing audited Grok transport.
Only reader evidence-ID validation is generalized to the supplied document/image IDs.
Existing frozen experiment code is unchanged.
"""
import json
import math
from pathlib import Path
import subprocess
import time
from m3doc_grok_comparison import MODEL, CLI, sha, write_new, extract_json
OUT = Path(__file__).resolve().parents[1] / 'outputs/mmqa-complex-visual-difficulty-20261117'

def validate_trace(path, workspace, reader):
    events = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    finals = [e for e in events if e.get('type') == 'result']
    assert len(finals) == 1 and not finals[0].get('is_error'), 'CLI result missing or failed'
    allowed = {p.resolve() for p in workspace.glob('*.png')} | {(workspace / 'input.json').resolve()}
    opened = set()
    for e in events:
        if e.get('type') != 'tool_call':
            continue
        call = e['tool_call']
        tool_keys = [k for k in call if k.endswith('ToolCall')]
        if tool_keys == ['globToolCall']:
            # File enumeration exposes only already-supplied input/image names.
            # Require the exact current workspace and check every returned path.
            glob = call['globToolCall']
            args = glob['args']
            assert set(args) <= {'globPattern', 'targetDirectory'}, 'Unexpected file lookup'
            pattern = args.get('globPattern', '')
            # Normalize ordinary current-directory / recursive glob syntax,
            # instead of adding exceptions for individual patterns. Enumeration
            # is confined to a verified flat supplied-only workspace throughout.
            entries = list(workspace.iterdir())
            assert all(p.is_file() and not p.is_symlink() and p.resolve() in allowed
                       for p in entries), 'File lookup requires a flat supplied-only workspace'
            assert pattern and '\\' not in pattern and not pattern.startswith('/'), 'Unexpected file lookup'
            segments = pattern.split('/')
            assert all(s in ('.', '**') for s in segments[:-1]), 'Unexpected file lookup'
            matching_pattern = segments[-1]
            assert matching_pattern and '..' not in matching_pattern, 'Unexpected file lookup'
            target = Path(args.get('targetDirectory') or str(workspace))
            target = (workspace / target).resolve() if not target.is_absolute() else target.resolve()
            assert target == workspace.resolve(), 'Outside workspace file lookup'
            if e.get('subtype') == 'completed':
                success = glob.get('result', {}).get('success', {})
                assert success.get('pattern') == pattern
                assert success.get('path') in ('', '.', str(workspace), str(workspace.resolve()))
                returned = []
                for name in success.get('files', []):
                    p = Path(name)
                    returned.append((workspace / p).resolve() if not p.is_absolute() else p.resolve())
                # Cursor supports glob syntax (such as brace expansion) beyond
                # Python fnmatch. Audit the actual information boundary instead
                # of interpreting that dialect: every returned file must be a
                # supplied input, with no duplicates. Required image consumption
                # is checked independently from successful read-tool events.
                assert set(returned) <= allowed and len(returned) == len(set(returned)), 'Unexpected lookup results'
                assert success.get('totalFiles') == len(returned)
                assert not success.get('clientTruncated') and not success.get('ripgrepTruncated')
            continue
        assert tool_keys == ['readToolCall'], f'Unexpected tool: {tool_keys}'
        read = call['readToolCall']
        p = Path(read['args']['path'])
        p = (workspace / p).resolve() if not p.is_absolute() else p.resolve()
        assert p in allowed, f'Unexpected read: {p}'
        if e.get('subtype') == 'completed':
            assert 'success' in read.get('result', {}), f'Read failed: {p}'
            assert not read['result']['success'].get('exceededLimit'), f'Read truncated: {p}'
            opened.add(p)
    assert allowed <= opened, f'Unread required files: {len(allowed - opened)}'
    messages = [e for e in events if e.get('type') == 'assistant']
    text = '\n'.join(c.get('text', '') for c in messages[-1]['message'].get('content', [])
                     if c.get('type') == 'text')
    obj = extract_json(text)
    if reader:
        assert isinstance(obj.get('answers'), list) and all(isinstance(x, str) for x in obj['answers'])
        assert isinstance(obj.get('insufficient_evidence'), bool)
        assert isinstance(obj.get('evidence_ids'), list)
        payload = json.loads((workspace / 'input.json').read_text())
        expected_ids = {d['id'] for d in payload['documents'] + payload['images']}
        assert set(obj['evidence_ids']) <= expected_ids
    elif 'scores' in obj:
        rows = obj['scores']
        assert len(rows) == 30 and {r['id'] for r in rows} == {f'P{i:02d}' for i in range(1, 31)}
        assert all(type(r['score']) in (int, float) and math.isfinite(r['score']) and 0 <= r['score'] <= 100 for r in rows)
    else:
        ids = obj.get('selected_ids', [])
        assert len(ids) == len(set(ids)) == 4
        assert set(ids) <= {f'P{i:02d}' for i in range(1, 31)}
    return {'response': obj, 'usage': finals[0].get('usage'),
            'duration_ms': finals[0].get('duration_ms'), 'session_id': finals[0].get('session_id'),
            'opened_images': len([p for p in opened if p.suffix == '.png']),
            'trace_sha256': sha(path)}


def call(job_id, workspace, prompt, reader=False):
    directory = OUT / 'calls' / job_id
    directory.mkdir(parents=True, exist_ok=True)
    done = directory / 'validated.json'
    if done.exists():
        result = json.loads(done.read_text())
        assert result['trace_sha256'] == sha(directory / 'stdout.jsonl')
        return result
    if (directory / 'started.json').exists():
        expected = None
        amendment_name = None
        for amendment in sorted(OUT.glob('protocol-amendment-*.json')):
            amended = json.loads(amendment.read_text())
            if job_id in amended.get('revalidate_existing_calls', {}):
                expected = amended['revalidate_existing_calls'][job_id]
                amendment_name = amendment.name
        if expected and sha(directory / 'stdout.jsonl') == expected:
            result = validate_trace(directory / 'stdout.jsonl', workspace, reader)
            result['wall_seconds'] = json.loads((directory / 'failed.json').read_text())['wall_seconds']
            result['audit_amendment'] = amendment_name + '; revalidated original trace, no repeated inference'
            write_new(done, result)
            write_new(directory / 'resolution.json', {'amendment': amendment_name, 'new_inference': False,
                      'original_failure_retained': True, 'trace_sha256': expected})
            return result
        raise ValueError(f'Prior unfinished call; do not silently repeat: {job_id}')
    command = [CLI, '--print', '--trust', '--mode', 'ask', '--model', MODEL,
               '--sandbox', 'enabled', '--workspace', str(workspace),
               '--output-format', 'stream-json', prompt]
    write_new(directory / 'started.json', {'job_id': job_id, 'model': MODEL,
              'started_unix': time.time(), 'input_sha256': sha(workspace / 'input.json'),
              'prompt': prompt})
    start = time.monotonic()
    try:
        with (directory / 'stdout.jsonl').open('x') as out, (directory / 'stderr.txt').open('x') as err:
            proc = subprocess.run(command, cwd=workspace, stdout=out, stderr=err, timeout=600)
        assert proc.returncode == 0, f'CLI exit {proc.returncode}'
        result = validate_trace(directory / 'stdout.jsonl', workspace, reader)
        result['wall_seconds'] = time.monotonic() - start
        write_new(done, result)
        print(json.dumps({'event': 'validated', 'job_id': job_id,
                          'images': result['opened_images'], 'seconds': result['wall_seconds']}), flush=True)
        return result
    except Exception as e:
        write_new(directory / 'failed.json', {'error': str(e), 'wall_seconds': time.monotonic() - start})
        raise

