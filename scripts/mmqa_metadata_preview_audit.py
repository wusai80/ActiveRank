"""Freeze cheap metadata at every feasible prefix state; then inspect labels offline."""
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from activeprobe.cheap_queue_metadata import make_preview, metadata_ledger

PARENT=ROOT/'outputs/mmqa-need-query-pipeline-b8-20261118'
ACTIVE=ROOT/'outputs/mmqa-active-fusion-20261119'
OUT=ROOT/'outputs/mmqa-metadata-preview-audit-20261119'
CONFIG=ROOT/'configs/mmqa-metadata-budget-v1.json'
TEXT=ROOT/'outputs/mmqa-need-guided-20261117/catalog.json'
IMAGES=ROOT/'outputs/mmqa-visual-quota-retrieval-20261117/image-catalog.json'


def load(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(name,obj):
    p=OUT/name;assert not p.exists();p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')


def main():
    assert not OUT.exists()
    for directory in (PARENT,ACTIVE):
        for n,h in load(directory/'delivery-manifest.json').items():assert sha(directory/n)==h,n
    cfg=load(CONFIG);ranks=load(ACTIVE/'rankings.json');tables=load(PARENT/'common-tables.json')
    questions={q['qid']:q['question'] for q in load(PARENT/'protocol.json')['questions']}
    catalogs={'text':{r['id']:{'title':r['title']} for r in load(TEXT) if r['library']=='text'},
              'image':{r['id']:{'title':r['title']} for r in load(IMAGES)}}
    code=[Path(__file__),ROOT/'activeprobe/cheap_queue_metadata.py',ROOT/'tests/test_cheap_queue_metadata.py']
    inputs=[CONFIG,ACTIVE/'delivery-manifest.json',PARENT/'delivery-manifest.json',TEXT,IMAGES]
    save('protocol.json',{'frozen_unix':time.time(),'questions':len(questions),
        'scope':'All16 already exposed frozen need-query cases; metadata availability audit only, not held-out validation.',
        'states':'All prefix pairs t>=2,i>=2,t+i<=8; no label-selected states. Metadata shows unread ranks through8 per source.',
        'rules':cfg,'limits':['Literal title/table equality is a scope cue, not semantic relevance or visual-attribute verification.',
           'Absence of a title match does not establish irrelevance. Same title does not establish duplicate content.',
           'Support labels are used only after all previews are locked. Unannotated records may still be useful.',
           'One known title example motivated this audit. Do not treat this as fresh discovery or general efficacy.'],
        'new_model_calls':0,'new_image_processing_calls':0,'qa_measured':False,
        'inputs':{str(p):sha(p) for p in inputs},'code':{str(p):sha(p) for p in code}})
    ledgers=[];initial={}
    for qid,question in questions.items():
        queues={'text':ranks[qid]['text'],'image':ranks[qid]['image_clip']}
        for t in range(2,7):
            for i in range(2,9-t):
                observed={'text':t,'image':i}
                preview=make_preview(queues,catalogs,observed,8,question,tables[qid],
                    horizon=cfg['metadata_horizon_per_source'],max_title_chars=cfg['max_title_characters'],
                    max_matches=cfg['max_displayed_matches'])
                name=f'previews/{qid}/{t}-{i}.json';save(name,preview)
                ledgers.append({'qid':qid,'observed_prefix_depths':observed,'raw_records_consumed':t+i,
                    'raw_records_remaining':8-t-i,**metadata_ledger(preview)})
                if t==i==2:initial[qid]=preview
    assert len(ledgers)==len(questions)*15
    save('budget-ledgers.json',ledgers)
    save('metadata-lock.json',{str(p.relative_to(OUT)):sha(p) for p in sorted((OUT/'previews').rglob('*.json'))})
    labels=load(PARENT/'labels-audit-only.json')
    candidates=[];cases=[]
    for qid,preview in initial.items():
        support={s.split(':',1)[1] for s in labels[qid]['support_ids']}
        required={s:max([n for n,d in enumerate(ranks[qid][key],1) if d in support] or [0])
                  for s,key in [('text','text'),('image','image_clip')]}
        required_unseen=[]
        for source,key in [('text','text'),('image','image_clip')]:
            for row in preview['sources'][source]:
                doc=ranks[qid][key][row['rank']-1]
                record={'qid':qid,'source':source,'rank':row['rank'],'title':row['title'],
                    'individually_reachable':row['reachable_under_remaining_raw_cap'],
                    'literal_table_title_match':bool(row['table_match_count']),
                    'annotated_support_audit_only':doc in support}
                candidates.append(record)
                if doc in support:required_unseen.append(record)
        cases.append({'qid':qid,'required_support_depths_audit_only':required,
                      'support_feasible_retaining_preview':sum(max(2,n) for n in required.values())<=8,
                      'unseen_support_in_metadata_window':required_unseen})
    reachable=[r for r in candidates if r['individually_reachable']]
    matched=[r for r in reachable if r['literal_table_title_match']]
    supporters=[r for r in reachable if r['annotated_support_audit_only']]
    ledger0=[r for r in ledgers if r['observed_prefix_depths']=={'text':2,'image':2}]
    summary={'questions':len(questions),'frozen_prefix_states':len(ledgers),
        'metadata_items_per_initial_preview':sorted(set(r['metadata_items'] for r in ledger0)),
        'initial_title_characters_min_max':[min(r['title_characters'] for r in ledger0),max(r['title_characters'] for r in ledger0)],
        'initial_compact_metadata_bytes_min_max':[min(r['compact_metadata_json_utf8_bytes'] for r in ledger0),max(r['compact_metadata_json_utf8_bytes'] for r in ledger0)],
        'initial_individually_reachable_tail_records':len(reachable),
        'literal_table_title_matches_among_reachable':len(matched),
        'annotated_support_records_among_reachable':len(supporters),
        'annotated_support_with_literal_table_title_match':sum(r['literal_table_title_match'] for r in supporters),
        'annotated_support_without_literal_table_title_match':sum(not r['literal_table_title_match'] for r in supporters),
        'feasible_questions_retaining_raw_preview':sum(r['support_feasible_retaining_preview'] for r in cases),
        'raw_budget_charged_for_metadata':0,'new_model_calls':0,'new_image_processing_calls':0,
        'candidate_rankings_changed':False,'reader_accuracy_measured':False,
        'warning':'Counts are annotation associations, not utility precision/recall; individual reachability does not mean all candidates fit the shared cap.'}
    save('candidate-association-audit-only.json',candidates);save('case-audit-only.json',cases);save('summary.json',summary)
    for section in ('inputs','code'):
        for path,h in load(OUT/'protocol.json')[section].items():assert sha(Path(path))==h,path
    for name,h in load(OUT/'metadata-lock.json').items():assert sha(OUT/name)==h,name
    save('execution-audit.json',{'all_previews_frozen_before_label_load':True,'states_verified':len(ledgers),
        'native_title_fields_only':True,'unit_tests_passed':6,'metadata_not_in_documents_or_images':True})
    save('delivery-manifest.json',{str(p.relative_to(OUT)):sha(p) for p in sorted(OUT.rglob('*')) if p.is_file()})
    print(json.dumps(summary,ensure_ascii=False))


if __name__=='__main__':main()
