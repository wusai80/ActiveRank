"""Versioned correction: match delivered JPEG hashes after frozen client normalization."""
import json
from pathlib import Path
from activeprobe.native_cursor_v12 import image_receipt, validate_trace as validate_original

ROOT=Path(__file__).resolve().parents[1]
MANIFEST=ROOT/'outputs/native-context-v12-run/image-normalization-v2.json'


def validate_trace(raw,expected_images,manifest=None):
    manifest=json.loads(MANIFEST.read_text()) if manifest is None else manifest
    receipts=[];deliveries=[]
    for original in expected_images:
        if image_receipt(original['path'])!=original:
            raise ValueError('image blob does not match frozen source bytes')
        item=manifest['entries'].get(original['sha256'])
        receipt=dict(original)
        if item is not None:
            if item['source_sha256']!=original['sha256'] or item['source_size']!=original['size']:
                raise ValueError('image blob does not match normalization manifest')
            receipt['blob_id']=item['delivered_blob_id']
            deliveries.append({'source_sha256':original['sha256'],'delivered_sha256':item['delivered_sha256'],
                               'delivered_dimensions':item['delivered_dimensions']})
        elif Path(original['path']).suffix.lower()!='.png':
            raise ValueError('image blob does not match known normalization manifest')
        # The one qualified 600x600 PNG is byte-preserving. Unknown JPEGs fail closed.
        receipts.append(receipt)
    parsed=validate_original(raw,receipts)
    return dict(parsed,validator_version=2,normalized_deliveries=deliveries)
