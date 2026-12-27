#!/usr/bin/env python3
"""Non-generative contact sheets; originals remain the authoritative source."""
import json
from pathlib import Path
from PIL import Image,ImageOps,ImageDraw
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs/composition-prevalence-v10';ASSETS=ROOT/'outputs/composition-prevalence-v10-assets';DEST=ASSETS/'contacts';DEST.mkdir(exist_ok=True)
for c in json.loads((OUT/'cases.json').read_text()):
 sources=[s for s in c['sources'] if 'img_path' in s]
 if not all((ASSETS/s['img_path']).is_file() for s in sources):continue
 for start in range(0,len(sources),4):
  canvas=Image.new('RGB',(2000,1440),'#e4e4e4');d=ImageDraw.Draw(canvas)
  for j,s in enumerate(sources[start:start+4]):
   x=(j%2)*1000;y=(j//2)*720
   d.text((x+12,y+6),f"{c['case_id']} {s['quote_id']} p{s.get('page_id')} layout{s.get('layout_id')}",fill='black')
   im=Image.open(ASSETS/s['img_path']).convert('RGB');im=ImageOps.contain(im,(980,680));canvas.paste(im,(x+(1000-im.width)//2,y+30+(680-im.height)//2))
  canvas.save(DEST/f"{c['case_id']}-{start}.jpg",quality=94)
print('contacts',len(list(DEST.glob('*.jpg'))),'images',len(list((ASSETS/'images').glob('*.jpg'))))
