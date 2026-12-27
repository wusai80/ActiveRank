"""Fresh GPT needs/parameters for the same36 fixed queues, three within-GPT arms."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import time
import mmqa_single_grok_scale36 as engine
import mmqa_gpt_native_transport as native

ROOT=engine.ROOT
SOURCE=ROOT/'outputs/mmqa-single-grok-scale36-20261122'
OUT=native.OUT
WORK=Path('/private/tmp/activerank-single-gpt-scale36-20261123')
QUAL=ROOT/'outputs/mmqa-gpt-native-qualification-20261123'
load,write,sha,tree=engine.load,engine.write,engine.sha,engine.tree


def audit_read(j):
    workspace=Path(j['workspace'])
    assert tree(workspace)==j['input_hashes']
    receipt=native.validate_trace(OUT/'calls'/j['job']/'stdout.jsonl',workspace,True)
    request=load(OUT/'calls'/j['job']/'request.json')
    assert request['core_prompt']==j['prompt']
    assert request['submitted_prompt']==j['prompt']+native.NATIVE+'\nattachment_order='+json.dumps(request['attachment_order'])+'\n<input.json>\n'+request['input_text']+'\n</input.json>\n'
    assert receipt['tools_used']==0


def bind():
    engine.OUT=OUT;engine.WORK=WORK;engine.transport=native
    engine.audit_read=audit_read
    engine.resources.cache_clear();engine.canonical_image.cache_clear()


def prepare():
    assert not OUT.exists() and not WORK.exists()
    q=load(QUAL/'passed.json');assert q['passed'] and q['model']==native.MODEL
    assert q['transport_code_sha256']==sha(Path(native.__file__))
    for name,digest in load(SOURCE/'amended-delivery-manifest.json').items():assert sha(SOURCE/name)==digest,name
    source=load(SOURCE/'protocol.json')
    for name in ('rankings.json','sample-lock.json','common-tables.json','allocator-config.json'):
        write(OUT/name,load(SOURCE/name))
    shutil.copytree(SOURCE/'canonical-images',OUT/'canonical-images')
    assert tree(OUT/'canonical-images')==tree(SOURCE/'canonical-images')
    protocol=dict(source)
    protocol.update(model=native.MODEL,effort=native.EFFORT,cli=native.CLI,
        cli_version='codex-cli 0.157.1',single_model_only=True,max_calls=288,concurrency=4,
        qualification_calls_separate=1,
        transport='Native image attachments in recorded order; entire frozen input.json verbatim via stdin. No model tools. Ephemeral new session for every call; ignore user config, host skill discovery disabled, plugins/apps/shell/browsing/memory/multi-agent disabled for this process only.',
        gate='First2 fixed-order full trajectories check native image request, tool absence and budget/fallback validity only. Then original first20 reliability gate and remaining16. No outcome selection or prompt repair.',
        primary_comparison='Within-GPT dynamic versus GPT initial static and GPT old-evidence rethink. All requirements and parameters freshly produced by GPT; no Grok judgment reused.',
        model_choice='Use existing local configured GPT-6-astra/high; explicitly pinned, no automatic substitute. Not asserted to be the exact model serving the coordinating chat.',
        cross_model_qualification='Same36 public train queries/queues/images/B12/algorithm, but prior Grok results known to experiment designer. This is a model/service replication, not a pristine held-out study. Codex native attachments versus Cursor file tools confound a pure model-weights comparison.',
        image_access='Byte hashes and submitted native image arguments audited, qualified using synthetic visual control; native attachments do not provide per-image tool-open events or prove model attention.',
        failure='Same predeclared initial uniform fallback and last-valid-plan feedback fallback. No response repairs or retries. Any transport/access failure stops dispatch. Pending is not a failed inference.',
        inherited_protocol_clarification='Any Grok-host audit amendment, trace metadata exception or empty-TLS retry is historical only and is not activated in this separate GPT run.',
        native_transport_suffix=native.NATIVE,
        docs=['https://learn.chatgpt.com/docs/non-interactive-mode','https://learn.chatgpt.com/docs/developer-commands?surface=cli'])
    protocol['code']=dict(source['code'])|{str(Path(__file__)):sha(Path(__file__)),str(Path(native.__file__)):sha(Path(native.__file__))}
    protocol['inputs']=dict(source['inputs'])|{str(SOURCE/'amended-delivery-manifest.json'):sha(SOURCE/'amended-delivery-manifest.json'),str(QUAL/'passed.json'):sha(QUAL/'passed.json')}
    write(OUT/'protocol.json',protocol);write(OUT/'prepared-manifest.json',tree(OUT))
    print(json.dumps({'prepared':len(protocol['questions']),'model':native.MODEL,'max_calls':288,'pilot':2}),flush=True)


def status(obj):
    file=OUT/'completion-status.json'
    if file.exists():
        history=OUT/'status-history'/(str(time.time_ns())+'.json');history.parent.mkdir(parents=True,exist_ok=True);file.rename(history)
    if obj is not None:write(file,dict(obj,updated_unix=time.time()))


def supplement():
    gpt=load(OUT/'evaluation/results.json');grok=load(SOURCE/'evaluation/results.json');pairs={}
    for arm in engine.ARMS:
        ga={r['qid']:r for r in gpt if r['arm']==arm};gr={r['qid']:r for r in grok if r['arm']==arm}
        assert set(ga)==set(gr)
        pairs[arm]={'gpt_covered':sum(x['covered'] for x in ga.values()),'grok_covered':sum(x['covered'] for x in gr.values()),
            'gpt_wins':sorted(q for q in ga if ga[q]['covered'] and not gr[q]['covered']),
            'gpt_losses':sorted(q for q in ga if gr[q]['covered'] and not ga[q]['covered'])}
    write(OUT/'grok-service-comparison.json',{'pairs':pairs,'qualification':'Different model and host image transport. Within-GPT dynamic contrast is primary. No cross-model shared needs or parameters.'})
    write(OUT/'native-transport-audit.json',{'model':native.MODEL,'effort':native.EFFORT,
        'qualification_calls':1,'benchmark_calls':len(list((OUT/'calls').glob('*/started.json'))),
        'input_mode':'Entire text JSON in stdin; exact source PNG bytes as ordered native image attachments.',
        'scope_note':'Frozen engine execution-audit field input_and_image_access_audited means attachment requests/hash equality here, not Cursor file-read traces. No claim that every submitted image received equal model attention.',
        'retries':0,'no_model_tool_calls':True})
    for name,digest in load(OUT/'delivery-manifest.json').items():assert sha(OUT/name)==digest,name
    write(OUT/'report-delivery-manifest.json',tree(OUT))


def run():
    p=engine.verify();assert not list((OUT/'transport-blocks').glob('*.json'))
    status({'status':'running','model':native.MODEL,'phase':'first2_then36'})
    pointer=ROOT/'configs/mmqa-current-workflow.json';config=load(pointer)
    config.update(latest_single_gpt_scale='outputs/mmqa-single-gpt-scale36-20261123/protocol.json',
        latest_single_gpt_scale_status='Running: fresh GPT-6-astra/high, same36/B12 static-rethink-dynamic, native images, no Grok judgments in inputs.')
    pointer.write_text(json.dumps(config,ensure_ascii=False,indent=2)+'\n')
    try:
        if not (OUT/'first2-native-gate.json').exists():
            with ThreadPoolExecutor(max_workers=2) as pool:
                for future in [pool.submit(engine.run_question,q,p) for q in p['questions'][:2]]:future.result()
            if engine.STOP.is_set():
                status({'status':'blocked','phase':'first2','blocks':[str(f) for f in (OUT/'transport-blocks').glob('*.json')]});return
            for q in p['questions'][:2]:
                assert all((OUT/'terminal'/arm/(q['qid']+'.json')).exists() for arm in engine.ARMS)
            write(OUT/'first2-native-gate.json',{'passed':True,'questions':2,'labels_read':False,'coverage_computed':False})
        engine.run()
        if engine.STOP.is_set():
            status({'status':'blocked','blocks':[str(f) for f in (OUT/'transport-blocks').glob('*.json')]});return
        status(None);engine.evaluate();supplement()
        status({'status':'complete','model':native.MODEL,'inference_complete':True,'evaluation_complete':True,
                'report_manifest':'report-delivery-manifest.json'})
        config=load(pointer);config.update(latest_single_gpt_scale='outputs/mmqa-single-gpt-scale36-20261123/interpretation.json',
            latest_single_gpt_scale_status='Complete:36 GPT-6-astra/high paired cases; within-model coverage plus qualified Grok service comparison.',
            latest_single_gpt_scale_manifest='outputs/mmqa-single-gpt-scale36-20261123/report-delivery-manifest.json')
        pointer.write_text(json.dumps(config,ensure_ascii=False,indent=2)+'\n')
    except BaseException as exc:
        status({'status':'execution_error','error':str(exc),'type':type(exc).__name__});raise


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['prepare','run','verify'])
    args=parser.parse_args();bind()
    if args.command=='verify':engine.verify()
    else:globals()[args.command]()
