import json
import unittest
from copy import deepcopy
from activeprobe.native_cursor_v12 import validate_trace


class NativeCursorTests(unittest.TestCase):
    def setUp(self):
        self.receipt = {'path':'/tmp/example.png','size':23,'blob_id':'expected','sha256':'unused'}
        read = {'args':{'path':'/tmp/example.png'}}
        done = {**read,'result':{'success':{'path':'/tmp/example.png','isEmpty':False,'exceededLimit':False,
                                          'fileSize':23,'dataBlobId':'expected'}}}
        self.events = [{'type':'system','subtype':'init','model':'test','session_id':'new'},
                       {'type':'assistant','message':{'content':[{'type':'text','text':'I will inspect the image.'}]}},
                       {'type':'tool_call','subtype':'started','call_id':'r','tool_call':{'readToolCall':read}},
                       {'type':'tool_call','subtype':'completed','call_id':'r','tool_call':{'readToolCall':done}},
                       {'type':'assistant','message':{'content':[{'type':'text','text':'{"answer":"blue"}'}]}},
                       {'type':'result','subtype':'success','is_error':False,
                        'result':'I will inspect the image.{"answer":"blue"}'}]

    def parse(self, events, receipts=None):
        return validate_trace('\n'.join(map(json.dumps,events)), [self.receipt] if receipts is None else receipts)

    def test_final_json_not_combined_narration(self):
        r=self.parse(self.events)
        self.assertEqual(r['value'],{'answer':'blue'})
        self.assertEqual(r['unique_images'],1)

    def test_rejects_no_pixels_even_if_answer_claims_them(self):
        with self.assertRaises(ValueError):
            self.parse([e for e in self.events if e['type']!='tool_call'])

    def test_rejects_wrong_file_or_other_tool(self):
        for change in ['path','shell']:
            rows=deepcopy(self.events)
            if change=='path':rows[2]['tool_call']['readToolCall']['args']['path']='/tmp/secret.json'
            else:rows[2]['tool_call']={'shellToolCall':{'args':{'command':'cat secret'}}}
            with self.assertRaises(ValueError):self.parse(rows)

    def test_rejects_truncated_or_different_blob(self):
        for key,value in [('exceededLimit',True),('dataBlobId','wrong'),('fileSize',24)]:
            rows=deepcopy(self.events);rows[3]['tool_call']['readToolCall']['result']['success'][key]=value
            with self.assertRaises(ValueError):self.parse(rows)

    def test_requires_all_images_not_just_one(self):
        with self.assertRaises(ValueError):
            self.parse(self.events,[self.receipt,{**self.receipt,'path':'/tmp/other.png'}])

    def test_text_only_request_cannot_read_image(self):
        with self.assertRaises(ValueError):self.parse(self.events,[])
        rows=[e for e in self.events if e['type']!='tool_call']
        self.assertEqual(self.parse(rows,[])['image_reads'],0)


if __name__=='__main__':unittest.main()
