"""Report preregistered fresh-question quota confirmation, without pooled tuning."""
import json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/ease-quota-fresh30-run-20261204'
load=lambda p:json.loads(p.read_text())
s=load(OUT/'summary.json');rs=load(OUT/'results.json');p=load(OUT/'protocol.json')
labels={'equal15_15':'等额15/15','development_fixed18_12':'开发集固定18/12','local_mapper':'原LLM语义＋本地配额转换','explicit_llm':'LLM显式数值配额'}
lines=['# 未曝光30题：冻结提示的来源配额验证','',
'## 设计','',
'固定 B30、每源初始2条、每源最多扫描800条、相同需求特征与跳选器。四组共享初始语义状态和选择规则，仅来源配额不同。固定18/12来自旧400题开发集，本轮没有重新调参；显式配额提示与前12题试验逐字相同。','',
'按固定种子从项目登记之外的190个候选问题中选取30道官方train题；排除所有已登记ID及规范化同文问句，不按证据排名、可覆盖性、答案或方法胜负筛选。30题全部保留。它们在项目中未曝光，但不是官方test、文档不交叉或预训练无污染的保证。','',
'文本队列沿用原始问题BM25，图像队列沿用原始问题CLIP。公共库在旧库上加入本轮题目的原生候选元数据所引用的文档；没有按官方支持标签建库。原CLIP权重哈希固定，8个缓存向量复算差异为零。','',
'## 主结果：严格完整标注证据覆盖','',
'| 方法 | 完整覆盖 | 比例 | 支持文档宏平均召回 | 平均选入记录 |','|---|---:|---:|---:|---:|']
for n,a in s['methods'].items():lines.append(f"| {labels[n]} | {a['complete']}/30 | {100*a['complete']/30:.2f}% | {100*a['recall']:.2f}% | {a['mean_records']:.2f} |")
lines+=['','以上是检索到全部官方标注文档的指标，不是生成答案正确率；替代文档可能支持同一事实，但本轮不为任何方法额外放宽证据判定。','',
'## 显式配额的配对差异','',
'| 对照 | 新增/损失题数 | 差值（百分点） | 表格聚类95%区间 | 精确McNemar p | 三比较Holm p |',
'|---|---:|---:|---:|---:|---:|']
for n,c in s['explicit_vs'].items():
 lo,hi=c['table_cluster_bootstrap95_pp']
 interval=f'[{lo:.2f}, {hi:.2f}]' if c['wins']+c['losses'] else '重采样退化，不作总体区间'
 lines.append(f"| {labels[n]} | {c['wins']}/{c['losses']} | {c['delta_pp']:+.2f} | {interval} | {c['mcnemar_exact_two_sided_p']:.4g} | {c['holm_p']:.4g} |")
lines+=['','使用10,000次配对重采样，种子20261204；三组预先声明的比较全部报告。30题样本仍小，区间与检验不能被省略后只报道有利点估计。','',
 '如果全部配对差异均为零，普通bootstrap只能反复抽到零差异，数值输出的[0,0]属于重采样退化；不能把它解释成总体收益确定为零，也不能据此认定方法等效。本报告不将该退化输出当作有效总体区间。','',
 f"显式估计在 {s['quota_changed']}/30 题改变了原转换器的配额。原配额不足30时，沿用已冻结的比例补齐规则，共 {s['quota_normalized']} 题；所有正式对照均B30。初始语义失败 {s['initial_failures']} 题，四组共享查询特征15/15跳选回退；显式配额格式失败 {s['numeric_failures']} 题，按原转换器回退。失败题未移出总分母。",'',
'## 模型成本','',
'四组都使用同一份初始LLM需求。因此这里隔离的是配额作用，不是与完全不调用LLM的检索系统作成本对比。显式配额在共享的原两次初始判断上再增加一次调用；本轮没有最终答案生成。','',
'| 阶段 | 有效调用 | 输入tokens | 其中缓存输入 | 输出tokens |','|---|---:|---:|---:|---:|']
for stage,u in s['usage'].items():lines.append(f"| {stage} | {s['call_counts'][stage]} | {u.get('input_tokens',0):,} | {u.get('cached_input_tokens',0):,} | {u.get('output_tokens',0):,} |")
lines+=['','缓存输入是输入的子集；推理输出是输出的子集，均不重复加总。显式配额若最终保留，仍需检验能否合并进原初始调用，这一成本优化尚未在本轮验证。','',
'## 逐题配额与覆盖','',
'| 新题编号 | 原转换器 文/图 | 显式 文/图 | 等额 | 固定18/12 | 原转换器 | 显式 |','|---|---:|---:|---|---|---|---|']
for r in rs:
 a=r['methods'];old=a['local_mapper']['quotas'];new=a['explicit_llm']['quotas']
 lines.append(f"| {r['index']} | {old['text']}/{old['image']} | {new['text']}/{new['image']} | "+' | '.join('✓' if a[n]['complete'] else '—' for n in labels)+' |')
lines+=['','## 范围与可复现性','',
'- 本轮采用原两次初始化程序，保留历史B8需求/B12参数接口，再把状态用于B30本地规划；显式配额按B30输出。没有悄悄改写原初始化提示。',
'- 无反馈后配额修改、无提前停止、无答案生成、无模型训练或依据本轮标签调参。',
'- 显式配额最多见前36条元数据，执行器可扫描800条；模型没有看过未来文本/像素。元数据和额外模型推理仍有计算及token成本。',
'- 初始失败时共享回退，因此另在summary.json列出有效初始状态子集；正文主分母仍为全部30题。',
'- protocol.json保存冻结输入/代码哈希；inputs/、calls/保存原始模型输入输出；selection-lock.json在读取标注前冻结全部四组选择。',
'- 新结果单独报告，不与此前已曝光400题或开发12题合并成新的“未曝光”样本。','']
diagnostic=ROOT/'outputs/ease-quota-fresh30-opportunity-20261204'
if (diagnostic/'summary.json').exists():
 d=load(diagnostic/'summary.json')
 lines += ['## 事后配额空间检查（不计作方法成绩）','',
  f"在主实验全部冻结并完成评分后，保持选择器不变，对每题离线执行全部27种B30配额。先冻结所有网格选择，再重读标注。共810个网格方案，120个原对照选择精确复现，未增加LLM调用或本地嵌入计算。事后最佳配额最多覆盖 {d['diagnostic_oracle']}/30，等额为 {d['equal15']}/30。",'',
  '只有新题23属于等额失败但换配额可覆盖的情况。其问题是识别美国独立战争中爱国者及法国盟友未能攻下的城市，再判断该现代城市是否位于海岸。固定跳选器至少需要文本6条、图片17条；B30下文本6—13、图片24—17的配额都可覆盖。显式LLM却给出20/10，未利用这一机会。','',
  '模型理由强调历史事件识别和文本可能同时支持地理关系，因此增加文本份额。这说明来源承担的语义任务更多，并不自动意味着需要更多检索名额。对本题的官方文档覆盖而言，分配方向估计错误；未进行回答生成，不能据此断言文本中不存在替代支持。','',
  '其余无法通过当前选择器的B30配额覆盖的13题：3题证据在H800之外，9题至少一个来源即使分到28条仍未选齐，1题两边各自可达到但合计超出30。它们不是仅靠在两源间重新分配B30就能解决的题。','',
  '**结论：本轮未复现12题开发试验的新增覆盖，不能支持LLM配额已经优于固定配额的核心论断。与此同时，本样本仅有一个可由配额挽回的失败，无法据此证明所有LLM配额方法无效。这唯一的机会也未被当前显式预测抓住。**','',
  '不应针对第23题改提示后继续把本批当验证集，也不应将事后上限17/30记为EASE成绩。若继续研究，需首先区分语义来源重要性与实际检索工作量，并明确如何在不读取未来内容的情况下估计后者。','']
(OUT/'REPORT.md').write_text('\n'.join(lines))
manifest={n:hashlib.sha256((OUT/n).read_bytes()).hexdigest() for n in ('protocol.json','selection-lock.json','summary.json','results.json','REPORT.md')}
(OUT/'delivery-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(OUT/'REPORT.md')
