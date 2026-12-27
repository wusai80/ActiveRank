import copy
import json
from pathlib import Path
import unittest
from activeprobe.native_cursor_v12_normalized import validate_trace,MANIFEST

ROOT=Path(__file__).resolve().parents[1]


class NormalizedReceiptTests(unittest.TestCase):
    def fixture(self):
        folder=ROOT/'outputs/native-context-v12-run/calls/select-c01-A-pixels-A'
        if not folder.exists():self.skipTest('archived experiment fixture unavailable')
        return (folder/'events.jsonl').read_text(),json.loads((folder/'request.json').read_text())['job']['expected_images']

    def test_real_jpeg_receipts_match_reproduced_resize(self):
        raw,images=self.fixture();result=validate_trace(raw,images)
        self.assertEqual(result['unique_images'],8)
        self.assertEqual(result['value']['selected_ids'],['image4','text3'])
        self.assertTrue(all(max(d['delivered_dimensions'])==1024 for d in result['normalized_deliveries']))

    def test_wrong_transmitted_hash_still_rejected(self):
        raw,images=self.fixture();m=json.loads(MANIFEST.read_text())
        m['entries'][images[0]['sha256']]['delivered_blob_id']='wrong'
        with self.assertRaisesRegex(ValueError,'blob does not match'):validate_trace(raw,images,m)

    def test_missing_normalization_entry_fails_closed(self):
        raw,images=self.fixture();m=json.loads(MANIFEST.read_text());del m['entries'][images[0]['sha256']]
        with self.assertRaisesRegex(ValueError,'known normalization'):validate_trace(raw,images,m)

    def test_source_identity_still_checked(self):
        raw,images=self.fixture();images=copy.deepcopy(images);images[0]['size']+=1
        with self.assertRaisesRegex(ValueError,'frozen source'):validate_trace(raw,images)
