"""Finalize frozen EASE results, paired statistics, and label-blind budget replay.

No generation, encoder inference, parameter fitting, or source-ranking changes.
Selection files are sealed before loading support annotations. The manuscript
export consumes these results; older H36 policies remain explicitly separate.
"""
from pathlib import Path
import gzip
import hashlib
import json
import os
import sys
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts'), '/private/tmp/activerank-wide-eval-deps-20261124']
os.environ.setdefault('MPLCONFIGDIR', '/private/tmp/ease-final-matplotlib')
os.environ.setdefault('XDG_CACHE_HOME', '/private/tmp/ease-final-cache')
import numpy as np
from scipy.stats import binomtest
from activeprobe.rag_baseline_adapters import Upstream, adaptive_k
from replay_mmqa_budget_10_20_30 import proportional_prefix

OUT = ROOT / 'outputs/ease-final-results-20261204'
GME = ROOT / 'outputs/mmqa-gme-common400-h800-20261204'
STREAM = ROOT / 'outputs/mmqa-streaming-scan-limits400-20261204'
RUN = ROOT / 'outputs/mmqa-best400-run-20261203'
SOURCES = ('text', 'image')
HORIZONS = (200, 400, 800)
PINS = {}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load(p):
    p = Path(p)
    PINS[str(p.relative_to(ROOT))] = sha(p)
    return json.loads(p.read_text())


def save(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def paired(a, b, groups=None):
    a, b = np.asarray(a, dtype=int), np.asarray(b, dtype=int)
    d = a - b
    wins, losses = int((d > 0).sum()), int((d < 0).sum())
    rng = np.random.default_rng(20261204)
    ix = rng.integers(len(d), size=(10000, len(d)))
    ci = np.percentile(d[ix].mean(axis=1) * 100, [2.5, 97.5]).tolist()
    result = dict(n=len(d), wins=wins, losses=losses, both=int((a & b).sum()),
                  neither=int(((1-a) & (1-b)).sum()), delta_pp=float(d.mean()*100),
                  query_bootstrap95_pp=ci,
                  mcnemar_exact_two_sided_p=float(binomtest(wins, wins+losses).pvalue) if wins+losses else 1.)
    if groups is not None:
        names = sorted(set(groups)); sums = np.array([d[np.array(groups)==g].sum() for g in names])
        sizes = np.array([groups.count(g) for g in names])
        rng = np.random.default_rng(20261204)
        ix = rng.integers(len(names), size=(10000, len(names)))
        result['table_cluster_bootstrap95_pp'] = np.percentile(100*sums[ix].sum(axis=1)/sizes[ix].sum(axis=1), [2.5,97.5]).tolist()
        result['table_clusters'] = len(names)
    return result


def aggregate(rows):
    return dict(n=len(rows), strict_covered=sum(r['strict_complete'] for r in rows),
                strict_coverage_percent=100*np.mean([r['strict_complete'] for r in rows]),
                strict_recall_percent=100*np.mean([r['strict_recall'] for r in rows]),
                mean_records=float(np.mean([r['paid'] for r in rows])))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    results = load(GME/'results400.json')
    baseplans = load(GME/'all-selections.json')
    glock = load(GME/'selection-lock.json'); assert sha(GME/'all-selections.json') == glock['sha256']
    slock = load(STREAM/'selection-lock.json')
    encoder = load(GME/'remote-results/encoder-summary.json')
    assert glock['encoder_summary_sha256'] == sha(GME/'remote-results/encoder-summary.json')
    assert glock['ease_lock_sha256'] == sha(STREAM/'selection-lock.json')
    questions = {q['qid']:q for q in load(GME/'payload/questions.json')}
    old = {r['qid']:r for r in load(RUN/'results400.json')}
    assert len(results) == len(questions) == len(old) == 400
    table_ids = {}
    for cohort in ('old100-common400','validation300'):
        table_ids.update(load(ROOT/f'outputs/mmqa-{cohort}-run-20261130/evaluation-contract.json')['table_groups'])
    qids = [r['qid'] for r in results]; assert len(set(qids)) == 400
    groups = [table_ids[q] for q in qids]
    upstream = Upstream(ROOT/'upstream/rag-baseline-sources-20261126')
    PINS['upstream/rag-baseline-sources-20261126/manifest.json'] = sha(upstream.root/'manifest.json')
    plans = []; reproduction = 0
    for r in results:
        qid = r['qid']; q = questions[qid]
        sp = STREAM/'selections'/f'{qid}.json'; assert sha(sp)==slock['files'][sp.name]
        stream = load(sp); p = load(RUN/'plans'/f'{qid}.json'); terminal = load(RUN/'terminal'/f'{qid}.json')
        scorepath = GME/'remote-results/terminal'/f"P{r['index']:03}.json"
        assert sha(scorepath)==encoder['terminal_hashes'][scorepath.name]
        scores = load(scorepath)['scores']; byid = {x['id']:x for x in scores}
        def docs(ids):
            return {s:[q['candidates'][s][int(i[1:])-1] for i in ids[s]] for s in SOURCES}
        budgetplans = {}
        full = stream['methods']['800']['selected']
        anchors = p['checkpoint']
        if not p['feedback_required']:
            anchors = {s:full[s][:2] for s in SOURCES}
        for b in (10,20,30):
            sel = proportional_prefix(full, anchors, b)
            ordered = sorted(scores,key=lambda x:(-x['score'],x['id']))[:b]
            methods = {'ease':dict(docs=docs(sel),paid=sum(map(len,sel.values())),ids=sel),
                       'gme':dict(docs={s:[x['doc_id'] for x in ordered if x['library']==s] for s in SOURCES},paid=b)}
            for name in ('equal_fixed_prefix','llm_initial_fixed_prefix'):
                complete = {s:terminal['methods'][name]['details'][s]['read_ids'] for s in SOURCES}
                if name=='equal_fixed_prefix': chosen={s:complete[s][:b//2] for s in SOURCES}
                else: chosen=proportional_prefix(complete,{s:complete[s][:2] for s in SOURCES},b)
                methods[name]=dict(docs=docs(chosen),paid=sum(map(len,chosen.values())),ids=chosen)
                if b==30: assert chosen==complete
            budgetplans[str(b)]=methods
            if b==30:
                assert sel==full
                for method in ('ease','gme'):
                    ref=next(x for x in baseplans if x['qid']==qid)['arms']['800'][method]
                    assert all(set(methods[method]['docs'][s])==set(ref['strict_docs'][s]) for s in SOURCES)
                    reproduction+=1
        for lo,hi in ((10,20),(20,30)):
            for method in budgetplans[str(lo)]:
                assert all(set(budgetplans[str(lo)][method]['docs'][s])<=set(budgetplans[str(hi)][method]['docs'][s]) for s in SOURCES)
        adaptive = {}
        for h in (36,200,400,800):
            rs=[dict(x,score_space='gme-official-unit-cosine') for x in scores if x['rank']<=h]
            cutoff=adaptive_k(upstream,rs,score_space='gme-official-unit-cosine',cap=30)
            chosen=[byid[i] for i in cutoff['selected_ids']]
            adaptive[str(h)]=dict(docs={s:[x['doc_id'] for x in chosen if x['library']==s] for s in SOURCES},paid=len(chosen),natural_k=cutoff['natural_k'])
        plans.append(dict(qid=qid,cohort=old[qid]['cohort'],budgets=budgetplans,adaptive=adaptive))
    save('selection-plans.json', plans)
    save('selection-lock.json', dict(sha256=sha(OUT/'selection-plans.json'),source_hashes=PINS.copy(),script_sha256=sha(__file__),new_llm_calls=0))
    # Official support labels are loaded only after all new selections are sealed.
    with gzip.open(ROOT/'data/mmqa/MMQA_train.jsonl.gz','rt') as f:
        gold={q['qid']:{s:{x['doc_id'] for x in q['supporting_context'] if x['doc_part']==s} for s in SOURCES}
              for line in f if (q:=json.loads(line))['qid'] in questions}
    def metric(qid,selection):
        g=gold[qid];d={s:set(v) for s,v in selection['docs'].items()}
        return dict(strict_complete=all(g[s]<=d[s] for s in SOURCES),strict_recall=sum(len(g[s]&d[s]) for s in SOURCES)/sum(map(len,g.values())),paid=selection['paid'])
    replay=[]
    for p in plans:
        rr=dict(qid=p['qid'],cohort=p['cohort'],budgets={b:{m:metric(p['qid'],v) for m,v in methods.items()} for b,methods in p['budgets'].items()},
                adaptive={h:metric(p['qid'],v) for h,v in p['adaptive'].items()})
        for method in ('ease','gme'):
            assert rr['budgets']['30'][method]=={k:next(x for x in results if x['qid']==p['qid'])['arms']['800'][method][k] for k in ('strict_complete','strict_recall','paid')}
        for method in ('equal_fixed_prefix','llm_initial_fixed_prefix'):
            assert rr['budgets']['30'][method]['strict_complete']==old[p['qid']]['metrics'][method]['strict_complete']
        replay.append(rr)
    save('replay-results400.json',replay)
    mainstats={}; comparisons={}; cohorts={}; availability={}
    for h in HORIZONS:
        hs=str(h); mainstats[hs]={}
        for m in ('ease','gme'):
            ms=[r['arms'][hs][m] for r in results]
            mainstats[hs][m]=dict(aggregate(ms),uniform_exact_covered=sum(x['uniform_complete'] for x in ms))
        mainstats[hs]['adaptive_k']=aggregate([r['adaptive'][hs] for r in replay])
        comparisons[hs]=paired([r['arms'][hs]['ease']['strict_complete'] for r in results],[r['arms'][hs]['gme']['strict_complete'] for r in results],groups)
        cohorts[hs]={c:{m:aggregate([r['arms'][hs][m] for r in results if old[r['qid']]['cohort']==c]) for m in ('ease','gme')} for c in sorted({v['cohort'] for v in old.values()})}
        avail=[all(gold[qid][s]<=set(questions[qid]['candidates'][s][:h]) for s in SOURCES) for qid in qids]
        available=sum(avail); covered=mainstats[hs]['ease']['strict_covered']
        assert all(not r['arms'][hs]['ease']['strict_complete'] or a for r,a in zip(results,avail))
        availability[hs]=dict(raw_complete_available=available,outside_horizon=400-available,available_but_not_selected=available-covered)
    running=0
    for j,h in enumerate(sorted(comparisons,key=lambda h:comparisons[h]['mcnemar_exact_two_sided_p'])):
        running=max(running,min(1.,comparisons[h]['mcnemar_exact_two_sided_p']*(3-j)))
        comparisons[h]['holm_p_three_horizons']=running
    budgets={b:{m:aggregate([r['budgets'][b][m] for r in replay]) for m in replay[0]['budgets'][b]} for b in ('10','20','30')}
    h36=load(RUN/'summary.json'); scans=load(STREAM/'summary.json')
    probes=load(ROOT/'outputs/mmqa-streaming-skip400-20261203/summary.json')
    initial=load(ROOT/'outputs/mmqa-v13-experiment-refresh400-20261202/summary.json')['initial_usage']
    feedback=h36['new_feedback_usage']; initialtokens=initial['input_tokens']+initial['output_tokens']; feedbacktokens=feedback['input_tokens']+feedback['output_tokens']
    costs=dict(initial_logical_calls=795,feedback_valid_calls=383,initial_tokens=initialtokens,feedback_tokens=feedbacktokens,
               total_controller_tokens=initialtokens+feedbacktokens,mean_controller_tokens=(initialtokens+feedbacktokens)/400,
               selected_records=sum(r['arms']['800']['ease']['paid'] for r in results),
               records_per_1k_controller_tokens=1000*sum(r['arms']['800']['ease']['paid'] for r in results)/(initialtokens+feedbacktokens),
               added_generation_calls_for_scan_and_finalization=0,feedback_failed_transport_attempts=3,
               unknown_failure_usage='Excluded because no returned usage; not assumed zero.',
               initial_usage=initial,feedback_usage=feedback,local_scan=scans['execution'])
    fresh=load(ROOT/'outputs/mmqa-fresh30-run-20261203/summary.json')
    freshrows=load(ROOT/'outputs/mmqa-fresh30-run-20261203/results.json')
    fr={m:{r['qid']:r for r in freshrows if r['method']==m} for m in fresh['methods']}
    freshpairs={m:paired([fr['ease'][q]['scores']['list_em'] for q in fr['ease']],[fr[m][q]['scores']['list_em'] for q in fr['ease']]) for m in fr if m!='ease'}
    current_h36= {m:dict(v) for m,v in h36['all400']['methods'].items()}
    transitions={}
    for low,high in ((200,400),(400,800),(200,800)):
        transitions[f'{low}_to_{high}']=paired([r['arms'][str(high)]['ease']['strict_complete'] for r in results],[r['arms'][str(low)]['ease']['strict_complete'] for r in results],groups)
    summary=dict(questions=400,budget=30,primary_metric='Complete annotated support coverage using strict document IDs',
        horizons=mainstats,paired_ease_vs_gme=comparisons,cohorts=cohorts,availability=availability,budget_replay=budgets,
        h36_fixed_quota_controls=current_h36,streaming_diagnostics=probes['all400'],scan_transitions=transitions,
        scan_costs=scans['all400'],costs=costs,fresh30_h36_answer_pilot=dict(summary=fresh,paired_em=freshpairs),
        statistics=dict(seed=20261204,bootstrap_resamples=10000,cluster_unit='shared table',clusters=len(set(groups)),
                        caveat='Descriptive analysis on previously inspected questions. Holm corrects only the three reported EASE/GME horizon tests, not development selection.'),
        scope=['400 previously inspected training-split questions; no held-out generalization claim.',
               'EASE retains original H36 initial quotas, checkpoint and stop decisions; only causal local continuation changes.',
               'B10/20 are truncations of B30-conditioned plans, not freshly budget-conditioned LLM runs.',
               'Initial-prefix and equal-prefix controls retain their H36 screened pools; EASE/GME/Adaptive-k use H800 in budget plot.',
               'Matched source horizon and record cap do not match compute or input conditioning: EASE has LLM needs and shared table; original GME query does not.',
               'Fresh30 QA belongs to H36 fixed-quota policy; H800 QA is unmeasured.'])
    save('summary.json',summary)
    save('verification.json',dict(questions=400,matched_b30_endpoint_checks=reproduction,budget_method_metrics=400*3*4,
         all_budgets_nested=True,all_checkpoint_anchors_retained=True,all_400_questions_retained=True,
         table_clusters=len(set(groups)),source_hashes=PINS,script_sha256=sha(__file__),new_llm_calls=0))
    render(summary)
    report(summary)
    print(json.dumps(dict(paired=comparisons,budgets=budgets,availability=availability,costs={k:v for k,v in costs.items() if not isinstance(v,dict)}),indent=2))


def render(s):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,'ps.fonttype':42})
    palette={'ease':'#174f7a','gme':'#cf713e','adaptive_k':'#8778a7',
             'equal_fixed_prefix':'#6a8d73','llm_initial_fixed_prefix':'#8b8b8b'}
    def finish(fig,name):
        fig.savefig(OUT/f'{name}.pdf',bbox_inches='tight');fig.savefig(OUT/f'{name}.png',dpi=200,bbox_inches='tight');plt.close(fig)
    fig,ax=plt.subplots(figsize=(5.7,3.1));x=np.arange(3);w=.24
    for i,(m,label) in enumerate([('gme','GME Top-30'),('adaptive_k','Adaptive-k + GME'),('ease','EASE')]):
        vals=[s['horizons'][str(h)][m]['strict_coverage_percent'] for h in HORIZONS]
        bars=ax.bar(x+(i-1)*w,vals,w,label=label,color=palette[m]);ax.bar_label(bars,fmt='%.2f',fontsize=8,padding=2)
    ax.set(xticks=x,xticklabels=HORIZONS,xlabel='Candidate scan limit per source (H)',ylabel='Complete evidence coverage (%)',ylim=(0,76))
    ax.legend(ncols=3,fontsize=8,loc='upper left');ax.spines[['top','right']].set_visible(False);finish(fig,'matched-horizon')
    fig,ax=plt.subplots(figsize=(6.5,3.1));w=.19
    labels=[('equal_fixed_prefix','Equal prefix (H36)'),('llm_initial_fixed_prefix','Initial-LLM prefix (H36)'),('gme','GME Top-B (H800)'),('ease','EASE replay (H800)')]
    for i,(m,label) in enumerate(labels):
        vals=[s['budget_replay'][str(b)][m]['strict_coverage_percent'] for b in (10,20,30)]
        bars=ax.bar(x+(i-1.5)*w,vals,w,label=label,color=palette[m]);ax.bar_label(bars,fmt='%.1f',fontsize=8,padding=2)
    ax.set(xticks=x,xticklabels=[10,20,30],xlabel='Selected-record cap (B)',ylabel='Complete evidence coverage (%)',ylim=(0,80))
    ax.legend(ncols=2,fontsize=8,loc='upper left');ax.spines[['top','right']].set_visible(False);finish(fig,'budget-replay-final')
    fig,ax=plt.subplots(figsize=(5.4,3.1))
    methods=s['h36_fixed_quota_controls'];initial=s['costs']['initial_tokens'];total=s['costs']['total_controller_tokens']
    labels=['Equal\nprefix','Initial-LLM\nprefix','Static\njump','EASE\nH36','EASE\nH800']
    vals=[1000*methods[m]['mean_selected']*400/initial for m in ('equal_fixed_prefix','llm_initial_fixed_prefix','static_jump')]+[s['costs']['records_per_1k_controller_tokens']]*2
    bars=ax.bar(np.arange(5),vals,color=[palette['equal_fixed_prefix'],palette['llm_initial_fixed_prefix'],'#8778a7']+[palette['ease']]*2);ax.bar_label(bars,fmt='%.3f',padding=2)
    ax.set(xticks=np.arange(5),xticklabels=labels,ylabel='Selected records / 1k controller tokens',ylim=(0,1.1));ax.spines[['top','right']].set_visible(False);finish(fig,'records-per-token-final')


def report(s):
    lines=['# EASE 最终实验汇总（2026-12-04）','',
      '固定 B30、400 道已曝光的 MMQA 训练集问题。主指标使用严格文档 ID 的完整标注证据覆盖率；不将覆盖率称为回答准确率。本轮仅离线汇总、配对统计与预算回放，新增 LLM 调用为 0。','',
      '## 同候选范围主结果','',
      '| 每源 H | GME Top-30 | Adaptive-k + GME | EASE | EASE − GME |','|---|---:|---:|---:|---:|']
    for h,v in s['horizons'].items():
        fmt=lambda m:f"{v[m]['strict_covered']}/400 ({v[m]['strict_coverage_percent']:.2f}%)"
        lines.append(f"| {h} | {fmt('gme')} | {fmt('adaptive_k')} | {fmt('ease')} | +{s['paired_ease_vs_gme'][h]['delta_pp']:.2f} pp |")
    lines+=['','GME 从两源候选的并集中取总共 30 条，并非每源各取 30。Adaptive-k 使用锁定的原始 largest-gap 实现（+5 buffer、10% tail exclusion），最多 30 条，不补满。EASE 平均选取 25.16 条，GME 为 30；扩大 H 不改变 EASE 每题每源的已冻结配额或实际记录数。','',
       '![同范围主结果](matched-horizon.png)','', '## 配对统计','',
       '| H | EASE 独有成功 / GME 独有成功 | 差值 pp | 95% 问题 bootstrap | 95% 表格聚类 bootstrap | exact McNemar p |','|---|---:|---:|---|---|---:|']
    for h,p in s['paired_ease_vs_gme'].items():
        fmt=lambda a:f'[{a[0]:.2f}, {a[1]:.2f}]'
        lines.append(f"| {h} | {p['wins']} / {p['losses']} | {p['delta_pp']:.2f} | {fmt(p['query_bootstrap95_pp'])} | {fmt(p['table_cluster_bootstrap95_pp'])} | {p['mcnemar_exact_two_sided_p']:.3g} |")
    lines+=['','固定随机种子 20261204，10,000 次重采样，表格聚类共 321 个。JSON 另报三个 horizon 对照的 Holm 校正。统计量描述现有样本，不消除已曝光样本上的方法开发与 H 选择偏差。','',
       '## 分批一致性（H800）','', '| 批次 | EASE | GME |','|---|---:|---:|']
    for c,ms in s['cohorts']['800'].items():lines.append(f"| {c} | {ms['ease']['strict_covered']}/{ms['ease']['n']} | {ms['gme']['strict_covered']}/{ms['gme']['n']} |")
    lines+=['','## 机制与消融','',
       'H36 的 exact-only 固定配额版本：等额前缀严格覆盖 104，LLM 初始配额前缀 114，静态跳选 136，加入固定配额反馈/停止后 142。各步实际记录数不同，反馈和停止的合并变化不能单独归因于某一组件。',
       '同一已付费 checkpoint、配额、停止状态下：仅顺序过滤为 127；H200 的线索引导延后选取为 222；H400 为 239；H800 为 250。200→800 增加 28 道完整覆盖，损失 0 道，每题每源记录数完全相同。无正面线索表示未知，进入缓冲区；不是断言无关。到扫描上限后按原顺序回填。',
       '因此当前结果支持“需求条件下的来源分配 + 非前缀选择 + 更深的廉价扫描”。本轮没有修改初始配额，不支持把增益归因于读后动态改配额，也未单独分离 LLM 需求与普通元数据线索的贡献。','',
       '## B10/B20/B30 回放','', '| 方法 | B10 | B20 | B30 |','|---|---:|---:|---:|']
    for m in s['budget_replay']['10']:
        lines.append('| '+m+' | '+' | '.join(f"{s['budget_replay'][str(b)][m]['strict_covered']}/400" for b in (10,20,30))+' |')
    lines+=['','EASE 使用 H800 B30 已冻结选择的嵌套截断，保留已读 checkpoint，按剩余来源配额比例合并；不重问 LLM，不声称这是 B10/B20 最优规划。前缀控制沿用 H36 过滤池，图中明确标注；GME 使用相同 H800 原始池取 Top-B。','',
      '## 可达性与剩余误差','', '| H | 原始候选有完整支持 | 支持在范围外 | 范围内但 EASE 未取齐 |','|---|---:|---:|---:|']
    for h,a in s['availability'].items():lines.append(f"| {h} | {a['raw_complete_available']} | {a['outside_horizon']} | {a['available_but_not_selected']} |")
    c=s['costs']
    lines+=['','可达性使用答案证据标签事后诊断，不参与选取。它不是 B30 下可识别、可选中的保证。','', '## 成本','',
      f"EASE 初始规划归因 {c['initial_tokens']:,} tokens；本版反馈 {c['feedback_tokens']:,} tokens；合计 {c['total_controller_tokens']:,}，平均每题 {c['mean_controller_tokens']:,.1f}。10,064 条选中记录对应 {c['records_per_1k_controller_tokens']:.3f} records/1k controller tokens。缓存输入、推理输出是总输入/输出的子集，不重复计数。",
      'H200/400/800 复用同一规划与反馈，新增生成调用为 0，但归因成本并非 0。三档本地扫描合计约 31.13 秒，是已有特征缓存下的增量开销；不含历史 LLM 生成，也不能直接与 GME 编码时间比较。GME 不使用生成 token，但需要离线多模态编码和在线查询编码。3 次无有效返回的网络失败用量未知。',
      'Records/1k tokens 仅表示选中记录吞吐，不表示证据效用或总成本优越。EASE 在不同 H 下吞吐相同、覆盖不同。','',
      '## 独立 30 题回答试验（仅 H36 历史版本）','',
      '真实生成：EASE 17/30（56.67%），等额前缀、初始 LLM 前缀和 GME 各 14/30（46.67%）；对各基线均 3 胜 0 负，exact McNemar p=0.25。60 次初始、29 次反馈、100 次 reader，共 189 次有效调用，20 个完全相同上下文复用 reader。此小样本不足以确立回答准确率的统计优势，尤其不能作为 H800 版本的回答分数。',
      'EASE 的 reader-only token 较少，但规划+反馈+reader 总量 2,030,506，高于 GME 的 577,835，不能宣称端到端 token 更省。','',
      '## 论文可支持的结论','',
      '> 在相同候选范围和 B30 记录上限下，EASE 的严格完整证据覆盖显著高于原始 GME Top-30：H800 为 62.50% 对 33.75%，增加 28.75 个百分点，同时平均选择 25.16 而非 30 条。扩大廉价扫描范围带来覆盖收益，而不增加选中记录数或生成调用。',
      '', '候选范围已对齐，但整个系统的信息条件和计算成本不同：EASE 利用共享表格、LLM 需求及 checkpoint，原始 GME 只编码原始问题。因此这是系统级对照，不是纯配额组件的因果证明。400 题为开发曝光样本，H800 的实际回答生成与跨 benchmark 泛化尚未测量。','',
      '## 复现','', '`scripts/finalize_ease_results_20261204.py` 从锁定结果生成本报告、JSON、图形；`selection-lock.json` 固定回放选择及输入哈希，`verification.json` 记录校验。400 题全部保留，无按结果剔除。']
    (OUT/'FINAL_RESULTS.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    main()
