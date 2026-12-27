#!/usr/bin/env python3
"""Check that Cursor delivers pixels, using a non-text synthetic control."""
from concurrent.futures import ThreadPoolExecutor
import json
import argparse
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/native-context-v12-transport'
MODELS = {'A': 'grok-4.7-medium-fast', 'B': 'claude-opus-5-5-medium'}
ATTEMPT = 1


def run(item):
    tag, model = item
    manifest = json.loads((OUT / 'manifest.json').read_text())
    prompt = ('This is an image transport check, not a coding task. '
              'Use the image-capable file reading tool to view ONLY ' + manifest['image_path'] + '. '
              'Do not read any other file, use the shell, write code, browse, use OCR, or delegate. '
              'Inspect the image pixels. Return only JSON {"clockwise_colors":["color",...],'
              '"viewed_pixels":true} listing the colors of the four circles clockwise starting '
              'at top left. Do not guess from the filename. If the tool cannot provide pixels, '
              'return {"clockwise_colors":[],"viewed_pixels":false}.')
    folder = OUT / ('attempt-' + str(ATTEMPT)) / tag
    folder.parent.mkdir(exist_ok=True)
    folder.mkdir(exist_ok=False)
    (folder / 'request.json').write_text(json.dumps({'model': model, 'prompt': prompt}, indent=2))
    start = time.monotonic()
    with (folder / 'events.jsonl').open('x') as stdout, (folder / 'stderr.txt').open('x') as stderr:
        p = subprocess.run(['agent', '--print', '--mode', 'ask', '--model', model,
                            '--output-format', 'stream-json', '--workspace', manifest['workspace'],
                            '--trust', prompt], cwd=manifest['workspace'], stdout=stdout, stderr=stderr,
                           timeout=180)
    (folder / 'status.json').write_text(json.dumps({'exit_code': p.returncode, 'elapsed_seconds': time.monotonic()-start}))
    print(tag, 'transport request completed, exit', p.returncode, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--attempt', type=int, choices=[2])
    ATTEMPT = parser.parse_args().attempt or 1
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(run, MODELS.items()))
