"""Audit pixel reads and parse the last assistant message, never merged narration."""
import base64
import hashlib
import json
from pathlib import Path


def image_receipt(path):
    path = Path(path).resolve()
    data = path.read_bytes()
    digest = hashlib.sha256(data).digest()
    return {'path': str(path), 'size': len(data), 'sha256': digest.hex(),
            'blob_id': base64.b64encode(digest).decode()}


def validate_trace(raw, expected_images):
    """Each supplied image must be read successfully; no other tools or paths."""
    events = [json.loads(line) for line in raw.splitlines() if line.strip()]
    allowed = {r['path']: r for r in expected_images}
    if len(allowed) != len(expected_images):
        raise ValueError('duplicate expected image path')
    started, completed, seen = {}, {}, set()
    last_read_index = -1
    for index, e in enumerate(events):
        if e.get('type') == 'tool_call':
            call = e.get('tool_call', {})
            kinds = [k for k in call if k.endswith('ToolCall')]
            if kinds != ['readToolCall']:
                raise ValueError('non-image-read tool used')
            read = call['readToolCall']; args = read.get('args', {})
            if set(args) != {'path'} or args['path'] not in allowed:
                raise ValueError('unexpected file or partial read')
            call_id = e['call_id']; path = args['path']
            if e.get('subtype') == 'started':
                if call_id in started:
                    raise ValueError('duplicate read start')
                started[call_id] = path
            elif e.get('subtype') == 'completed':
                if call_id in completed or started.get(call_id) != path:
                    raise ValueError('read completion without matching start')
                s = read.get('result', {}).get('success')
                r = allowed[path]
                if not s or s.get('path') != path or s.get('isEmpty') or s.get('exceededLimit'):
                    raise ValueError('image unavailable or truncated')
                if s.get('dataBlobId') != r['blob_id'] or s.get('fileSize') != r['size']:
                    raise ValueError('image blob does not match frozen bytes')
                completed[call_id] = path; seen.add(path); last_read_index = index
            else:
                raise ValueError('unknown tool event phase')
    if set(started) != set(completed) or seen != set(allowed):
        raise ValueError('incomplete required image delivery')
    results = [e for e in events if e.get('type') == 'result']
    if len(results) != 1 or results[0].get('subtype') != 'success' or results[0].get('is_error'):
        raise ValueError('missing or failed terminal result')
    assistants = [(i, e) for i, e in enumerate(events) if e.get('type') == 'assistant']
    if not assistants or assistants[-1][0] < last_read_index:
        raise ValueError('no answer after image delivery')
    final = ''.join(c.get('text', '') for c in assistants[-1][1]['message']['content'] if c.get('type') == 'text').strip()
    if final.startswith('```') and final.endswith('```'):
        final = final.split('\n', 1)[1].rsplit('```', 1)[0].strip()
    value = json.loads(final)
    init = [e for e in events if e.get('type') == 'system' and e.get('subtype') == 'init']
    if len(init) != 1:
        raise ValueError('missing unique initialization')
    return {'value': value, 'model_label': init[0].get('model'), 'session_id': init[0].get('session_id'),
            'image_reads': len(completed), 'unique_images': len(seen), 'usage': results[0].get('usage'),
            'request_id': results[0].get('request_id')}
