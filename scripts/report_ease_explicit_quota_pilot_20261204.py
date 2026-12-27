"""Render the sealed numerical-quota pilot's descriptive results."""
import json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/ease-explicit-quota-pilot12-20261204'
load=lambda p:json.loads(p.read_text())
s=load(OUT/'summary.json');rs=load(OUT/'results.json')
labels={'equal15_15':'等额 15/15','cached_local_mapper':'原 LLM 语义＋本地配额转换器','explicit_llm':'LLM 显式数值配额'}
lines=['# 显式来源配额：12 题开发试验','',
'## 实验范围','',
'固定 B30、每源扫描 H800、每源初始 2 条、共享 C01、现有需求特征和跳选器。新模型只见相同初始文本/图片、缓存语义判断和最多前 36 条元数据；不见后续内容、旧配额、标准答案、支持标注或其他方法成绩。最终选择直接复用已冻结的逐来源配额选择结果，避免其他算法变化。','',
'从 394 个具有有效初始语义状态的旧开发题中，按固定种子的 SHA256 顺序抽取 12 题；未按胜负或配额收益选题。原有 6 个初始失败不属于这次“已取得语义判断后的配额转换”条件实验。所有题均曾曝光，不能作泛化验证。','',
'## 结果','',
'| 方法 | 完整标注证据覆盖 |', '|---|---:|']
for n,d in s['methods'].items():lines.append(f"| {labels[n]} | {d['complete']}/12 ({100*d['complete']/12:.2f}%) |")
lines+=['',f"显式配额相对等额：新增 {s['explicit_vs']['equal15_15']['wins']} 题、损失 {s['explicit_vs']['equal15_15']['losses']} 题。",
 f"显式配额相对原转换器：新增 {s['explicit_vs']['cached_local_mapper']['wins']} 题、损失 {s['explicit_vs']['cached_local_mapper']['losses']} 题。",
 f"{s['quota_changed_from_mapper']}/12 题改变了原数值配额；{s['schema_failures']} 个响应不合约并按协议回退。",'',
'这些是文档 ID 的完整支持覆盖，不是回答准确率。样本小且已曝光，不据此宣称统计显著或 LLM 普遍更优。','',
'## 逐题配额（文本／图片）','',
'| 原题号 | 原配额 | 显式配额 | 等额覆盖 | 原配额覆盖 | 显式覆盖 |','|---|---|---|---|---|---|']
for r in rs:
 a=r['arms'];old=a['cached_local_mapper']['quotas'];new=a['explicit_llm']['quotas']
 lines.append(f"| {r['index']} | {old['text']}/{old['image']} | {new['text']}/{new['image']} | "+' | '.join('是' if a[n]['complete'] else '否' for n in labels)+' |')
u=s['new_usage']
lines+=['','## 成本与限制','',
 f"本轮新增 {s['new_calls']} 次配额判断，未生成最终答案。API 报告新增输入 {u.get('input_tokens',0):,} tokens（其中缓存输入 {u.get('cached_input_tokens',0):,}），输出 {u.get('output_tokens',0):,} tokens。缓存输入是输入的子集，不再次加总。",'',
'这是在已有两次初始判断之上增加一次推理的机制试验，不能称为同调用次数或同 token 成本比较；若保留该设计，后续需要把数值配额输出合并到原有初始调用再重新验证。','',
'没有采用事后在同一 400 题上调出的 18/12 固定比例作为独立基线；后续未曝光评估应同时纳入预先冻结的普通固定配额基线。','',
'## 复现文件','',
'- protocol.json：抽样、输入限制、调用上限、失败处理和代码哈希。',
'- inputs/ 与 calls/：模型实际输入、图片、请求、原始响应和用量。',
'- terminal/ 与 selection-lock.json：标注读取前冻结的全部三组选择。',
'- results.json 与 summary.json：逐题和汇总评估。','']
diag={r['qid']:r for r in load(ROOT/'outputs/ease-quota-opportunity400-20261204/results400.json')}
assert sum(diag[r['qid']]['modes']['needs']['oracle_feasible'] for r in rs)==7
lines += ['## 机制诊断（配额冻结后的标注分析）','',
 '本样本中，固定跳选器下有 7/12 题存在能覆盖全部标注证据的 B30 配额。等额的两个可挽回失败是第 174 和第 52 题，显式估计挽回其中一个。这个 7/12 是事后上限，不是可部署模型成绩。','',
 '- 第 174 题：原转换器 17/13，显式配额 13/17；固定跳选器至少需要文本 13 条、图片 16 条。模型的理由是黄色三角形赞助商标志仍未解决，图片标题无法揭示其是否可见，需要更多图片检查；表格已提供排名数值，文本主要承担人物和车号关系。分配方向与实际瓶颈一致。',
 '- 第 52 题：原 15/15 改为 18/12，方向转向文本，但至少需要 24/3，仍未覆盖。模型识别了作品与城市关系难找，却低估了所需检查数量。','',
 '上述最少数量是固定跳选器的累计付费记录数，包含初始 2+2，不是支持文档个数，也不是原始排名。','',
 '这轮表明显式数值估计能够改变原转换器的分配并产生个别收益；尚不能确认整体稳定优势。下一步应冻结现有提示，在独立样本比较同样的三组，并逐步检验能否将数值配额合并到原初始调用。不能针对这两题调提示后继续把本样本当验证集。','']
(OUT/'REPORT.md').write_text('\n'.join(lines))
manifest={n:hashlib.sha256((OUT/n).read_bytes()).hexdigest() for n in ('protocol.json','selection-lock.json','summary.json','results.json','REPORT.md')}
(OUT/'delivery-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(OUT/'REPORT.md')
