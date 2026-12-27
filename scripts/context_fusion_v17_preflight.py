#!/usr/bin/env python3
"""One bounded, auditable Cursor image check; never retries or runs benchmarks."""
import hashlib
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from activeprobe.native_cursor_v12 import image_receipt, validate_trace
from PIL import Image, ImageDraw

OUT = ROOT / 'outputs/context-fusion-v17-execution/preflight'
MODEL = 'claude-opus-5-5-medium'


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def main():
    global OUT, MODEL
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default=MODEL)
    parser.add_argument('--output', type=Path, default=OUT)
    parser.add_argument('--model-family', default='claude')
    args = parser.parse_args()
    OUT, MODEL = args.output.resolve(), args.model
    # Existing attempt is final, including an interrupted or failed attempt.
    OUT.mkdir(parents=True, exist_ok=False)
    workspace = Path(tempfile.mkdtemp(prefix='activerank-v17-preflight-'))
    path = workspace / 'probe.png'
    image = Image.new('RGB', (600, 600))
    draw = ImageDraw.Draw(image)
    for box, color in [((0, 0, 299, 299), 'blue'),
                       ((300, 0, 599, 299), 'yellow'),
                       ((300, 300, 599, 599), 'red'),
                       ((0, 300, 299, 599), 'green')]:
        draw.rectangle(box, fill=color)
    image.save(path)
    receipt = image_receipt(path)
    expected = {'clockwise_colors': ['blue', 'yellow', 'red', 'green'],
                'viewed_pixels': True}
    prompt = (
        'This is an image transport check, not a coding task. Use the image-capable '
        'file reading tool to view ONLY ' + str(path) + '. Do not read other files, '
        'use shell, write code, browse, use OCR, or delegate. Inspect the pixels. '
        'Return only JSON {"clockwise_colors":[...],"viewed_pixels":true}, listing '
        'the four quadrant colors clockwise starting at top left. If unable to view '
        'pixels, return {"viewed_pixels":false}.')
    write(OUT / 'request.json', {
        'started_utc': datetime.now(timezone.utc).isoformat(),
        'model': MODEL, 'workspace': str(workspace), 'prompt': prompt,
        'expected_image': receipt, 'expected_answer': expected,
        'benchmark_data': False, 'max_calls': 1, 'timeout_seconds': 180,
        'protocol': 'Fresh ask session; only specified image read permitted; no retry.'})
    started = time.monotonic()
    timed_out = False
    with (OUT / 'events.jsonl').open('x') as stdout, (OUT / 'stderr.txt').open('x') as stderr:
        process = subprocess.Popen([
            'agent', '--print', '--mode', 'ask', '--model', MODEL,
            '--output-format', 'stream-json', '--workspace', str(workspace),
            '--trust', prompt], cwd=workspace, stdout=stdout, stderr=stderr,
            start_new_session=True)
        try:
            code = process.wait(timeout=180)
        except subprocess.TimeoutExpired:
            timed_out = True
            os.killpg(process.pid, signal.SIGKILL)
            code = process.wait()
    raw = (OUT / 'events.jsonl').read_text()
    err = (OUT / 'stderr.txt').read_text()
    combined = (raw + '\n' + err).lower()
    fatal = any(term in combined for term in (
        'unauthenticated', 'unauthorized', 'rate limit', 'rate_limit',
        'quota', 'usage limit', 'insufficient credits', 'insufficient balance',
        'usage-based pricing', 'spending limit', 'spend limit'))
    record = {
        'status': 'failed', 'exit_code': code, 'fatal_service_error': fatal,
        'elapsed_seconds': time.monotonic() - started,
        'ended_utc': datetime.now(timezone.utc).isoformat(),
        'events_sha256': hashlib.sha256(raw.encode()).hexdigest(),
        'stderr_sha256': hashlib.sha256(err.encode()).hexdigest(),
        'cost_usd': None, 'benchmark_calls': 0}
    if timed_out:
        record['error'] = 'timeout'
    elif code:
        record['error'] = 'service_or_client_exit'
    else:
        try:
            parsed = validate_trace(raw, [receipt])
            if parsed['value'] != expected:
                raise ValueError('incorrect pixel qualification answer')
            if args.model_family.lower() not in str(parsed['model_label']).lower():
                raise ValueError('unexpected model family')
            record.update(status='ok', **parsed)
        except (ValueError, KeyError, TypeError) as error:
            record['error'] = str(error)
    write(OUT / 'record.json', record)
    # Do not print service logs: they can contain account information.
    print(json.dumps(record, ensure_ascii=False))


if __name__ == '__main__':
    main()
