"""Consolidate B30 results without overwriting frozen historical experiments."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT/'outputs/mmqa-common400-results-20261130'
NEW = ROOT/'outputs/mmqa-common400-deeper-initial-20261202'
OUT = ROOT/'outputs/mmqa-common400-b30-summary-20261202'
load = lambda p: json.loads(p.read_text())
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    historical = load(OLD/'results400.json')
    deeper = {r['qid']:r for r in load(NEW/'results400.json')}
    assert len(historical)==len(deeper)==400
    assert {r['qid'] for r in historical}==set(deeper)
    old_summary,new_summary=load(OLD/'summary.json'),load(NEW/'summary.json')
    methods={}
    for method in old_summary['coverage']:
        methods['h36_'+method]=dict(method=method,horizon=36,run='historical',
            evaluation='Frozen H36 evaluation; GME results are not expanded-pool controls.')
    for h in (36,60,100,200):
        for method in new_summary['overall']['horizons'][str(h)]['methods']:
            methods[f'replay_h{h}_{method}']=dict(method=method,horizon=h,run='deeper_initial',
                evaluation='Offline selected-record replay; frozen initial judgments/quotas; no new LLM calls or dynamic feedback.')
    rows=[]
    for prior in historical:
        other=deeper[prior['qid']]
        assert prior['cohort']==other['cohort']
        details={}
        for key,spec in methods.items():
            if spec['run']=='historical':
                d=prior['details'][spec['method']]
                details[key]=dict(complete=d['covered'],recall=d['recall'],selected=d['selected_count'])
            else:
                d=other['horizons'][str(spec['horizon'])]['methods'][spec['method']]
                details[key]={k:d[k] for k in ('complete','recall','selected')}
        assert details['h36_static_jump']==details['replay_h36_initial_jump']
        assert details['h36_llm_initial_fixed_prefix']==details['replay_h36_initial_filtered_prefix']
        rows.append(dict(qid=prior['qid'],cohort=prior['cohort'],index=prior['index'],methods=details))

    def aggregate(rs):
        result={}
        for key in methods:
            ds=[r['methods'][key] for r in rs]
            result[key]=dict(complete=sum(d['complete'] for d in ds),
                coverage_percent=100*sum(d['complete'] for d in ds)/len(ds),
                macro_evidence_recall_percent=100*sum(d['recall'] for d in ds)/len(ds),
                selected_total=sum(d['selected'] for d in ds),
                mean_selected=sum(d['selected'] for d in ds)/len(ds))
        return result

    stats=aggregate(rows)
    for m,n in old_summary['coverage'].items(): assert stats['h36_'+m]['complete']==n
    for h in (36,60,100,200):
        for m,v in new_summary['overall']['horizons'][str(h)]['methods'].items():
            assert stats[f'replay_h{h}_{m}']['complete']==v['complete']
    assert stats['replay_h200_initial_jump']['selected_total']==11633
    comparisons=[]
    target='replay_h200_initial_jump'
    for baseline in ('replay_h200_equal_filtered_prefix','replay_h200_initial_filtered_prefix','replay_h36_initial_jump'):
        wins=sum(r['methods'][target]['complete'] and not r['methods'][baseline]['complete'] for r in rows)
        losses=sum(not r['methods'][target]['complete'] and r['methods'][baseline]['complete'] for r in rows)
        comparisons.append(dict(first=target,second=baseline,wins=wins,losses=losses,
            net_questions=wins-losses,difference_pp=100*(wins-losses)/len(rows),
            interpretation='Same access horizon' if baseline.startswith('replay_h200') else 'Same initial-only method, access horizon changed'))
    summary=dict(questions=400,budget_cap=30,metric='Complete annotated text+image support coverage, not answer accuracy',
        current_wider_access_variant=target,methods=methods,stats=stats,comparisons=comparisons,
        cohorts={c:dict(questions=sum(r['cohort']==c for r in rows),stats=aggregate([r for r in rows if r['cohort']==c]))
                 for c in ('original100_reconciled','fresh300')},
        horizon_diagnostics={h:{k:v[k] for k in ('raw_complete','eligible_complete')} for h,v in new_summary['overall']['horizons'].items()},
        pending=[dict(method='gme_raw_fixed_top30',horizon=200,result=None),
                 dict(method='joint_dynamic',horizon=200,result=None)],
        new_llm_calls=0,
        qualifications=[
            'H200 is a tested local access horizon, not an established optimum or inherent method limit.',
            'The 179 result is initial judgments plus local jump selection. Do not relabel it as a newly tested dynamic-feedback result.',
            'Historical GME H36 results are reference results with different candidate access; no H200 superiority claim over GME is established.',
            'The two cohorts consist of previously evaluated official training questions; expansion is exploratory, not a new untouched test.',
            'Selected-record plans and annotation coverage do not constitute final answer generation or answer accuracy.',
            'No new LLM usage for this replay. The reused initial judgments have historical LLM cost; local filtering also costs computation.',
            'Historical feedback checkpoints retained in a separate replay give the same179 coverage; no paid reads are refunded in that variant.'])
    lines=['B30 总结果更新：400 题', '',
        '指标：完整覆盖官方文本＋图片证据；不是回答准确率。共同表格为固定背景。',
        'B30 = 两个来源合计最多30条；H = 每个来源可访问的原始排名深度。', '',
        '当前 H200 离线结果（需求、初始配额、过滤阈值均保持原样）：',
        '方法 | 完整覆盖 | 覆盖率 | 平均证据召回率 | 平均选取记录数']
    for label,key in [('等额配额＋过滤后顺序取','replay_h200_equal_filtered_prefix'),
                      ('LLM初始配额＋过滤后顺序取','replay_h200_initial_filtered_prefix'),
                      ('EASE初始配额＋本地跳选','replay_h200_initial_jump'),
                      ('保留历史已读检查点＋本地跳选','replay_h200_checkpoint_retained_jump')]:
        s=stats[key]
        lines.append(f"{label} | {s['complete']}/400 | {s['coverage_percent']:.2f}% | {s['macro_evidence_recall_percent']:.2f}% | {s['mean_selected']:.4f}")
    lines+=['','访问范围分析（相同初始配额＋跳选，B30）：']
    for h in (36,60,100,200):
        s=stats[f'replay_h{h}_initial_jump'];lines.append(f"H{h}: {s['complete']}/400 ({s['coverage_percent']:.2f}%), 平均选取 {s['mean_selected']:.4f} 条")
    lines+=['','历史 H36 结果（不可当成 H200 同候选范围对照）：']
    for label,key in [('完整动态反馈版','h36_joint_dynamic'),('GME 原始候选池 Top-30','h36_gme_raw_fixed_top30'),('GME 过滤候选池 Top-30','h36_gme_fixed_top30')]:
        s=stats[key];lines.append(f"{label}: {s['complete']}/400 ({s['coverage_percent']:.2f}%), 平均选取 {s['mean_selected']:.4f} 条")
    lines+=['','H200 初始配额＋跳选分组：']
    for c,v in summary['cohorts'].items():
        s=v['stats'][target];lines.append(f"{c}: {s['complete']}/{v['questions']} ({s['coverage_percent']:.2f}%)")
    lines+=['','H200 深候选池 GME、H200 新动态反馈结果：尚未测试。','新增 LLM 调用：0。','']+summary['qualifications']
    pins=[Path(__file__)]+[folder/name for folder in (OLD,NEW) for name in ('results400.json','summary.json','protocol.json')]+[NEW/'verification.json',NEW/'selection-lock.json']
    protocol=dict(input_hashes={str(p.relative_to(ROOT)):sha(p) for p in pins},
                  operation='Read-only consolidation of frozen results; no algorithm or experiment artifact changed.')
    OUT.mkdir(exist_ok=True)
    for name,value in [('summary.json',summary),('results400.json',rows),('provenance.json',protocol)]:
        (OUT/name).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
    (OUT/'report.txt').write_text('\n'.join(lines)+'\n')
    print((OUT/'report.txt').read_text())
    print(json.dumps(comparisons,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
