"""Report quota-only diagnostics without treating retrospective oracles as methods."""
import json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/ease-quota-opportunity400-20261204'
load=lambda p:json.loads(p.read_text())
s=load(OUT/'summary.json');rows=load(OUT/'results400.json')
a=s['subsets']['all']['needs'];q=s['subsets']['all']['query'];audit=s['allocator_audit']
loss=[r for r in rows if r['modes']['needs']['equal_complete'] and not r['modes']['needs']['llm_complete']]
zero_demand=[]
for r in loss:
    for source,short in r['modes']['needs']['llm_short_of_minimum'].items():
        if short and not any(c['affinity'].get(source,'none')!='none' for c in r['allocator']['open_requirements']):
            zero_demand.append(r['index'])
assert len(zero_demand)==12
best=max(a['fixed_quota_curve'],key=a['fixed_quota_curve'].get)
lines=[
'# LLM 来源配额专项诊断（400 题，2026-12-04）','',
'结论：来源配额仍有可量化的收益空间，但当前实现没有兑现。现有实验不能支持“LLM 配额优于等额配额”的核心论断，也不能推出任何 LLM 配额预测都无效。','',
'## 1. 固定选择器，只改变来源配额','',
'B30、每源扫描 H800、每源初始两条、原跳选/过滤规则全部保持不变；关闭反馈和提前停止。每源 k=2…28 分别执行真实流式选择，冻结全部结果后才读取官方支持标注。枚举仅用于事后诊断上限，不是在线算法。无新增 LLM 调用，也无新增本地嵌入编码。','',
'| 特征 | 等额 15/15 | 当前 LLM 驱动配额 | 逐题事后最优配额 | 相对等额的潜在新增 |',
'|---|---:|---:|---:|---:|',
f"| 含缓存 LLM 需求 | {a['equal']}/400 (61.75%) | {a['llm']}/400 (60.00%) | {a['diagnostic_oracle']}/400 (69.25%) | {a['equal_misses_rescuable']} 题 / 7.50 个百分点 |",
f"| 原始查询、无 LLM 需求特征 | {q['equal']}/400 (62.00%) | {q['llm']}/400 (60.25%) | {q['diagnostic_oracle']}/400 (69.25%) | {q['equal_misses_rescuable']} 题 / 7.25 个百分点 |",'',
'所有数字都是严格文档 ID 的完整标注证据覆盖，不能当作回答准确率。第二行的“当前配额”仍使用 LLM 驱动配额；只有等额对照完全不使用 LLM 输出。','',
'在需求特征对照中，当前配额挽回等额失败的 6 题，但损失等额成功的 13 题；另外还有 24 题两者都失败、仅调整配额可覆盖。共 30 个等额失败可挽回，其中当前方法捕获 6 个（20%），同时产生 13 个损失。','',
f"全体开发题上事后选择一个统一固定比例，最好的 {best}/{30-int(best)} 可覆盖 {a['fixed_quota_curve'][best]}/400；它也经过同集结果挑选，不能冒充未调参基线。逐题上限相对这一事后固定比例只剩 {a['diagnostic_oracle']-a['fixed_quota_curve'][best]} 题（4.50 个百分点）。因此不能把相对 15/15 的全部空间都归因于逐题个性化。",'',
'378 题原配额总和就是 30 的子集：等额 228、当前配额 222、事后上限 258。结论不是另外 22 题补齐预算产生的。','',
'## 2. 当前配额到底由谁决定','',
'LLM 生成需求状态、来源亲和性、实体绑定等；本地 need_conditioned_online.plan 再用代理收益、来源保留量和曝光折扣计算数值配额。不能把这个版本表述为“LLM 直接预测数值 k”。',
'',f"394 个有效初始状态的本地分配结果已逐一精确重现；另 6 题原先就是失败回退。当前标准化后，248 题是 15/15，109 题是 28/2 或 2/28，仅 43 题是其他非等额比例。",'',
f"**双源保留量锁定：** exclusive_need_reserve_fraction=1.0；若两边都有足够权重的独占未满足需求，就各保留 15 条。{audit['both_reserves15']} 题的保留量正是 15/15，已用尽 B30；其中 {audit['forced_equal_rescuable_misses']} 题改配额本可挽回。这是规则造成的限制，不是 LLM 明确预测两边工作量相同。",'',
'**来源硬门控：** 没有 open/conflicted 需求映射到某来源时，该来源不再获得追加预算。13 个覆盖损失中，12 个发生在这种来源只保留初始 2 条的情况。但这可能源于需求遗漏、来源映射问题，也可能因为其他已读文档已支持该事实，必须分别核实。不能仅凭官方文档未被选中，把所有情况称为语义判断错误。','',
'## 3. 代表性例子','',
'“最少文本/图片”指固定跳选器读到全部标注证据所需的付费记录数，包含初始记录；不是标注支持文档的数量，也不是原始队列深度。','',
'| 题号 | 当前文本/图片配额 | 固定跳选器最少文本/图片 | 诊断 |',
'|---|---:|---:|---|',
'| 13 | 15/15 | 18/3 | 双方各保留 15 导致文本不足；18/12 可覆盖。 |',
'| 174 | 17/13 | 13/16 | 分配方向偏向文本；13/17 或 14/16 可覆盖。 |',
'| 330 | 16/14 | 18/12 | B30 下只有 18/12 能覆盖，说明准确配额确有作用。 |',
'| 111 | 2/28 | 12/8 | 官方文本未覆盖，但初始 T01 已明确支持 Andy Murray 获胜；不能据此判定减少文本预算就是语义错误。 |','',
'第 111 题缓存状态还保留了男子单打与轮椅男子单打的解释分支；引用该例仅说明替代文档与标注覆盖可能不一致，不声称最终回答正确。','',
'## 4. 配额无法解决的部分','',
'277 题可以通过某种 B30 配额覆盖；其余 123 题中，26 题标注证据在 H800 之外，91 题至少一个来源即使分到 28 条仍不能由当前跳选器选齐，6 题两个来源各自可达到但所需总和超过 30。该分类属于固定选择器诊断，不是全体候选的内容最优上限。','',
'## 5. 下一步应如何验证核心论调','',
'先固定问题定义：配额面向补足回答所需事实，而非保证读取某一指定文档。完整标注覆盖保留为统一主指标；替代证据的支持性应单独核验，不能只为 EASE 放宽判据。','',
'下一轮应直接检验“语义判断到数值预算”的转换：使用同一初始证据、同一廉价候选信息、同一跳选器，比较等额、在独立开发集冻结的统一比例、当前本地转换器，以及 LLM 显式预测数值配额。数值预测需要说明每源剩余事实、候选歧义和覆盖难度；不能只问哪个来源重要。','',
'先冻结这一对照，不在当前 400 题上调保留比例直到分数上升。400 题全部已曝光；后续验证需未曝光样本。此轮未修改生产算法、未重写论文结论、未进行新模型调用。','',
'## 6. 可复现性','',
'- 43,200 个来源×特征×配额的流式选择结果；1,600 个已有跳选对照完全复现。',
'- 每个 k 均独立执行选择器；事后检查发现本轮所选集合随 k 嵌套，没有预先假设这一性质。',
'- protocol.json、selection-lock.json 与 selections/ 保存决策冻结和哈希；summary.json、results400.json 保存评估及逐题来源短缺。',
'- diagnose_ease_quota_opportunity_20261204.py 为选择阶段，evaluate_ease_quota_opportunity_20261204.py 为标注后评估，report_ease_quota_opportunity_20261204.py 生成本报告。','']
(OUT/'REPORT.md').write_text('\n'.join(lines))
manifest={'completed':True,'new_llm_calls':0,'files':{n:hashlib.sha256((OUT/n).read_bytes()).hexdigest() for n in ('protocol.json','selection-lock.json','summary.json','results400.json','REPORT.md')}}
(OUT/'delivery-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(OUT/'REPORT.md')
