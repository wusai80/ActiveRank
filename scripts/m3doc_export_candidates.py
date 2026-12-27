"""Export only frozen retrieved pages using the indexing-time PDF renderer."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import time


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True)
    parser.add_argument('--request', required=True)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    root = Path(args.root)
    os.environ['PATH'] = str(root / 'render-env/bin') + os.pathsep + os.environ['PATH']
    request = json.loads(Path(args.request).read_text())
    out = root / 'candidate-images-20261116'
    out.mkdir(exist_ok=True)
    spec = importlib.util.spec_from_file_location('renderer', root / 'upstream/pdfs.py')
    renderer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(renderer)

    def export(item):
        doc, pages = item
        receipt = json.loads((root / 'encoding-receipts' / (doc + '.json')).read_text())
        pdf = root / 'assets/dataset/pdfs_dev' / (doc + '.pdf')
        if sha(pdf) != receipt['pdf_sha256']:
            raise ValueError('PDF changed: ' + doc)
        saved = out / (doc + '.json')
        if saved.exists():
            existing = json.loads(saved.read_text())
            if (existing['pdf_sha256'] == receipt['pdf_sha256']
                    and sorted(existing['pages']) == sorted(pages)
                    and all(sha(out / p['file']) == p['sha256'] for p in existing['images'])):
                return existing
            raise ValueError('Existing export does not match request: ' + doc)
        start = time.monotonic()
        images = renderer.get_images_from_pdf(pdf)
        if len(images) != receipt['pages']:
            raise ValueError('Page count changed: ' + doc)
        records = []
        for page in pages:
            name = f'{doc}-p{page:04d}.png'
            images[page].save(out / name)
            records.append({'page_index': page, 'file': name, 'size': list(images[page].size),
                            'sha256': sha(out / name)})
        for image in images:
            image.close()
        result = {'doc_id': doc, 'pdf_sha256': receipt['pdf_sha256'], 'pages': pages,
                  'renderer_sha256': sha(root / 'upstream/pdfs.py'), 'dpi': 144,
                  'images': records, 'seconds': time.monotonic() - start}
        saved.write_text(json.dumps(result, indent=2) + '\n')
        return result

    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(export, request.items()):
            results.append(result)
            print(json.dumps({'documents': len(results), 'total': len(request),
                              'pages': sum(len(r['pages']) for r in results)}), flush=True)
    (out / 'manifest.json').write_text(json.dumps({'request_sha256': sha(args.request),
        'documents': len(results), 'pages': sum(len(r['pages']) for r in results),
        'receipts': {r['doc_id'] + '.json': sha(out / (r['doc_id'] + '.json')) for r in results}}, indent=2) + '\n')


if __name__ == '__main__':
    main()
