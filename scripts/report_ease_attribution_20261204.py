"""Human-readable report of the complete prespecified attribution experiment."""
from pathlib import Path
import hashlib,json
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/ease-attribution400-20261204'
load=lambda p:json.loads(p.read_text())

def main():
    s=load(OUT/'summary.json');v=load(OUT/'query-only-independent-verification.json')
    assert v['exact_method_question_reproductions']==800
    m=s['methods'];p=s['comparisons'];lines=[
      '# EASE 配额、跳选、需求信息与 MMR：400 题离线验证','',
      '**主要结论：在这批已曝光问题上，没有观察到 LLM 初始配额或需求文本给同款跳选带来独立覆盖增益。原始查询、共享表格和标题线索驱动的普通跳选已覆盖 248/400，历史完整 EASE 为 250/400。**','',
      '本实验不说明 LLM 在其他任务上没有价值，也不把未显著的负差值解释为普遍劣势。它限制了此前将相对 GME 的大幅提升归因于 LLM 语义判断的论证。','',
      '## 协议','',
      '- 400 道原有 MMQA 训练集问题，H800、B30；全部保留，严格文档 ID 完整证据覆盖率为主指标。',
      '- 主消融只保留初始 T01/T02/I01/I02，不使用 checkpoint、反馈优先级、初始停止或反馈停止。实际均选满 30 条。',
      '- 初始配额已分满的 378 题保持不变；11 题因原池容量不足而未分满，按原剩余配额比例补齐；11 题原计划仅保留初始观察，关闭停止后统一15/15。另报378题子集。六个初始语义失败仍采用等额回退。',
      '- 前缀是同一筛选规则下的顺序选择；跳选是当前 cue-defer：有正面线索则选取，未知候选延后，扫描上限处按原顺序回填。',
      '- 图像仅精确去重；文本 overlap0.95、low-match0.20 不变。筛选统一以已选记录为去重参照，逐条处理。',
      '- needs 特征使用缓存的初始需求文本和绑定保护；query 特征只使用原问题、共享表格、原始标题和初始记录的原始标题，不使用需求、绑定或反馈。LLM配额＋query仍保留LLM配额，不能称为完全无LLM。',
      '- MMR 在原始 H800 候选并集上使用缓存 GME 向量；不设来源配额，不使用需求或共享表格增强查询。λ=0.5为预先声明的主设置，0.75和0.9为敏感性设置，全部报告。',
      '- 所有选择封存并校验之后才读取官方支持标签，没有根据本轮标签选择阈值或最优λ。','',
      '## 1. 相同需求特征下：配额 × 选择方式','',
      '| 配额 | 前缀 | 跳选 |','|---|---:|---:|',
      f"| 等额 | {m['equal_prefix_needs']['complete']}/400 (26.25%) | {m['equal_jump_needs']['complete']}/400 (61.75%) |",
      f"| LLM 初始配额 | {m['llm_prefix_needs']['complete']}/400 (28.75%) | {m['llm_jump_needs']['complete']}/400 (60.00%) |",'',
      '配额在前缀选择下增加10道覆盖（13胜/3负），但在同款跳选下减少7道（6胜/13负）。等额配额下，跳选增加142道（149胜/7负）；LLM配额下增加125道（131胜/6负）。主要可见收益来自非前缀选择。',
      '跳选时 LLM 配额相对等额的差值为 −1.75 个百分点，表格聚类95%区间 [−3.93, 0.26]，exact McNemar p=0.167。不能宣称其显著更差，也没有证据支持它带来增益。','',
      '## 2. 去除 LLM 需求信息','',
      '| 配额 | 特征 | 前缀覆盖 | 跳选覆盖 |','|---|---|---:|---:|',
      '| 等额 | 原问题＋普通线索，无LLM | 105/400 | **248/400** |',
      '| 等额 | LLM需求＋普通线索 | 105/400 | 247/400 |',
      '| LLM初始配额 | 原问题＋普通线索 | 114/400 | 241/400 |',
      '| LLM初始配额 | LLM需求＋普通线索 | 115/400 | 240/400 |','',
      '固定配额方式后，引入需求文本及绑定保护在跳选中均为1胜/2负，净少1题，差值−0.25个百分点。这里测到的是需求信息经当前筛选/保护接口的作用，不能据此断言其他需求级算法不会有效。',
      '真正无LLM的普通跳选为 equal_jump_query。独立复核程序仅打开公共候选、共享表格、确定性图像哈希和本地编码缓存，重现400题的前缀/跳选共800组选集；选择函数不接收需求、LLM配额、绑定、反馈、停止状态或支持标签。','',
      '## 3. 所有方法的完整结果','',
      '| 方法 | 严格覆盖 /400 | 覆盖率 | 宏平均召回率 | 平均选中条数 |','|---|---:|---:|---:|---:|']
    labels={'equal_prefix_query':'等额＋前缀＋原问题','equal_jump_query':'等额＋跳选＋原问题（无LLM）',
       'llm_prefix_query':'LLM配额＋前缀＋原问题','llm_jump_query':'LLM配额＋跳选＋原问题',
       'equal_prefix_needs':'等额＋前缀＋需求','equal_jump_needs':'等额＋跳选＋需求',
       'llm_prefix_needs':'LLM配额＋前缀＋需求','llm_jump_needs':'LLM配额＋跳选＋需求',
       'gme_mmr_0.5':'GME＋MMR λ=0.5（预设主参数）','gme_mmr_0.75':'GME＋MMR λ=0.75','gme_mmr_0.9':'GME＋MMR λ=0.9',
       'gme_reference':'GME Top-30','ease_reference':'历史完整 EASE（含checkpoint/停止）'}
    for name,a in m.items():lines.append(f"| {labels[name]} | {a['complete']} | {a['coverage_percent']:.2f}% | {a['recall_percent']:.2f}% | {a['mean_records']:.2f} |")
    lines+=['','MMR 沿用 [Carbonell 与 Goldstein 的原始公式](https://www.cs.cmu.edu/afs/cs/Web/People/jgc/publication/MMR_DiversityBased_Reranking_SIGIR_1998.pdf)：λ·query similarity − (1−λ)·最大已选记录相似度。本轮为公式的忠实实现，使用GME共同向量空间，不是作者提供的官方实现。λ=1在400题上精确还原GME Top-30；640,000个缓存query-document分数复核通过，最大误差约1.79e−7。',
      '预设的三个MMR权重都低于GME Top-30，不能宣称普通向量去冗余解释了EASE的收益；有力的普通对照是同款查询/表格/标题线索驱动的跳选。','',
      '## 4. 与历史完整 EASE 的关系','',
      '历史完整 EASE 为250/400、平均25.16条；无LLM普通跳选为248/400、平均30条。两者的独有成功分别为26题和24题，差值+0.50个百分点，表格聚类95%区间[−3.19,4.10]，exact McNemar p=0.888。',
      '历史 EASE 使用不同的checkpoint/停止过程，因此这不是单独的“反馈组件”消融。它提示LLM可能仍具有节约选中条数的价值，但本轮没有证明总token成本更低，也没有进行新的回答生成。',
      '相对GME的62.50%对33.75%仍然是有效系统比较；新增普通跳选基线的62.00%意味着不能再用这一差距证明LLM需求或LLM来源配额是主要增益来源。','',
      '## 5. 补齐预算是否改变结论','',
      '| 原初始预算已为30的378题 | 完整覆盖 |','|---|---:|']
    sub=s['original_total30_subset']['methods']
    for name in ['equal_prefix_needs','llm_prefix_needs','equal_jump_needs','llm_jump_needs','equal_jump_query','ease_reference']:
        lines.append(f"| {labels[name]} | {sub[name]['complete']}/378 |")
    lines+=['','该子集中，跳选下LLM配额仍净少6题（6胜/12负），不是22题预算补齐造成的方向翻转。全体400题中，只有152题的LLM配额不同于15/15；配额对比的6胜/13负均发生在这些题上。该子集按配额、而非结果定义。','',
      '## 6. 配对统计','',
      '| 对比（前者−后者） | 胜/负 | 差值pp | 95%表格聚类区间 | exact p |','|---|---:|---:|---|---:|']
    for name in ['quota_effect_prefix','quota_effect_jump','jump_effect_equal','jump_effect_llm','needs_effect_equal_jump','needs_effect_llm_jump','initial_llm_vs_no_llm','full_reference_vs_no_llm','full_reference_vs_mmr']:
        a=p[name];ci=a['table_cluster_bootstrap95_pp'];lines.append(f"| {name} | {a['wins']}/{a['losses']} | {a['delta_pp']:+.2f} | [{ci[0]:.2f}, {ci[1]:.2f}] | {a['mcnemar_exact_two_sided_p']:.3g} |")
    lines+=['','10,000次bootstrap，随机种子20261204，共321个共享表格聚类。JSON同时保留问题bootstrap区间及对全部15项预声明比较的Holm校正；上表p值为未校正值。所有区间仍是对开发曝光样本的描述，不消除方法选择偏差。','',
      '## 7. 开销与复现','',
      '- 新增生成式LLM调用：0。',
      '- 本地八组选择约22.35秒，复用9,854项编码缓存，仅新增22次普通MiniLM文本编码。',
      '- 远程MMR选择约19.15秒，使用CPU和已有GME向量，新增编码0次。两项时间都是缓存条件下的增量计算，不是端到端延迟。',
      '- 400题×13个方法/设置，共5,200个方法—问题指标；所有八个控制组与MMR均实际选取30条。',
      '- 独立普通基线复核800组选集；MMR λ=1验证400组选集；原始查询分数验证640,000项。','',
      '脚本：`scripts/run_ease_attribution_20261204.py`、`scripts/run_ease_mmr_cached_20261204.py`、`scripts/evaluate_ease_attribution_20261204.py`、`scripts/verify_ease_query_only_20261204.py`。结果、锁文件、协议和逐题指标均位于本目录。','',
      '## 对论文的直接影响','',
      '1. 将无LLM普通跳选纳入主结果，展示所有MMR预设权重。',
      '2. 将“已证明LLM配额/需求带来主要提升”降为尚未确立；保留非前缀选择和廉价深扫描的实验发现。',
      '3. 将历史EASE的较小选中上下文与其额外控制器成本一起报告，不能用少选记录直接推出总token节省。',
      '4. 当前规则冻结。下一步研究应围绕这些结果明确的未解问题设计，避免继续用同400题逐项调整直至得到正结果。']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    rows=load(OUT/'results400.json');diagnostics={}
    for name in ['quota_effect_jump','initial_llm_vs_no_llm','full_reference_vs_no_llm']:
        a=p[name]['a'];b=p[name]['b']
        diagnostics[name]=dict(wins=[r['qid'] for r in rows if r['metrics'][a]['complete'] and not r['metrics'][b]['complete']],losses=[r['qid'] for r in rows if r['metrics'][b]['complete'] and not r['metrics'][a]['complete']])
    (OUT/'paired-case-ids.json').write_text(json.dumps(diagnostics,indent=2)+'\n')
    manifest=dict(report=str(OUT/'REPORT.md'),summary=str(OUT/'summary.json'),verification=str(OUT/'query-only-independent-verification.json'),
       hashes={n:hashlib.sha256((OUT/n).read_bytes()).hexdigest() for n in ['REPORT.md','summary.json','results400.json','protocol.json','selection-lock.json','query-only-independent-verification.json']},new_generation_calls=0)
    (OUT/'delivery-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('Report and paired case IDs saved.')

if __name__=='__main__':main()
