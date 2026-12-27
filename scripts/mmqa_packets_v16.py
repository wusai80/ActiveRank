"""Render frozen direct-diagnostic inputs; do not expose answer labels."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from mmqa_fusion_v16 import OUT,read,write,sha


def build(phase):
    from PIL import Image,ImageDraw,ImageFont
    qids=read(OUT/'sample-lock.json')['qids']
    if phase in ['pool','oracle']:
        prev='baseline' if phase=='pool' else 'pool'
        assert all((OUT/'direct-answers'/prev/f'{q}.json').exists() for q in qids), 'lock all previous answers first'
    for idx,qid in enumerate(qids,1):
        req=read(OUT/'requests'/f'{qid}.json');bas=read(OUT/'baselines'/f'{qid}.json')
        aliases={}; counts={'text':0,'image':0}
        for c in req['candidates']:
            counts[c['modality']]+=1;aliases[c['id']]=('T' if c['modality']=='text' else 'I')+f'{counts[c["modality"]]:02d}'
        if phase=='baseline':selected=bas['rankings']['hybrid_clip_roundrobin'][:4]
        elif phase=='pool': selected=[c['id'] for c in req['candidates']]
        else:selected=read(OUT/'labels'/f'{qid}.json')['support_ids']
        cs=[c for c in req['candidates'] if c['id'] in selected]
        text=[f'CASE {idx} QID {qid}',f'QUESTION: {req["question"]}',
              'Use only evidence supplied in this condition. Return a short answer list, cite aliases, and record missing evidence. Do not guess from memory.']
        if phase=='pool':text+=['Select at most FOUR candidate documents that together support the answer; table is shared context.']
        t=req['common_table'];text += [f'COMMON TABLE: {t["title"]} / {t["table_name"]}', ' | '.join(t['header'])]
        text+=[' | '.join(row) for row in t['rows']]
        for c in cs:
            text += [f'\n{aliases[c["id"]]} ({c["modality"]}) TITLE: {c["title"]}']
            if c['modality']=='text':text += [c['text']]
        images=[c for c in cs if c['modality']=='image'];sheets=[]
        dest=OUT/'packets'/phase/f'case-{idx}'
        dest.mkdir(parents=True,exist_ok=True)
        for start in range(0,len(images),6):
            group=images[start:start+6];w,h=420,350
            sheet=Image.new('RGB',(w*2,h*((len(group)+1)//2)),(255,255,255));draw=ImageDraw.Draw(sheet)
            for j,c in enumerate(group):
                x=(j%2)*w;y=(j//2)*h
                draw.text((x+6,y+6),f'{aliases[c["id"]]} {c["title"]}',fill=(0,0,0))
                with Image.open(c['image_path']) as im:
                    im=im.convert('RGB');im.thumbnail((w-12,h-40));sheet.paste(im,(x+(w-im.width)//2,y+30+(h-40-im.height)//2))
            p=dest/f'images-{start//6+1}.png';assert not p.exists();sheet.save(p);sheets.append(str(p))
        prompt=dest/'input.txt';assert not prompt.exists();prompt.write_text('\n'.join(text)+'\n')
        write(dest/'manifest.json',{'qid':qid,'phase':phase,'selected_ids':selected,'alias_to_id':{v:k for k,v in aliases.items()},
              'prompt_sha256':sha(prompt.read_bytes()),'sheets':{p:sha(Path(p).read_bytes()) for p in sheets},
              'source_images':{c['id']:{'path':c['image_path'],'sha256':sha(Path(c['image_path']).read_bytes())} for c in images},
              'common_table_words':len(str(req['common_table']).split()),'candidate_text_words':sum(len(c.get('text','').split()) for c in cs)})
    print('built',phase,'six cases')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['baseline','pool','oracle']);build(p.parse_args().phase)
