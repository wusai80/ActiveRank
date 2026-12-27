#!/usr/bin/env python3
"""Render stage-two evidence and limitations without inventing certainty."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.native_context_v12_run import read,write,sha,MODES,JUDGES,lockcheck
from scripts.native_context_v12_stage2 import OUT


def cell(metric):
    lo,hi=metric['lower'],metric['upper']
    score=f'{lo:+.4f}' if lo==hi else f'[{lo:+.4f}, {hi:+.4f}]'
    observed=metric.get('complete_pair_mean');n=metric.get('fully_graded_pairs');total=metric.get('planned_pairs')
    if n is not None:score+=f'；可评分 {n}/{total}'
    if observed is not None:score+=f'，配对均值 {observed:+.4f}'
    return score


def main():
    audit=read(OUT/'execution-audit.json');assert audit['passed']
    a=read(OUT/'analysis.json');judges=a['judges'];agreement=a['agreement']
    breakdown=read(OUT/'agreement-audit.json')['groups']
    primary_agreement=breakdown['fixed_primary_cases']
    rows=['| 评审 | 条件 | 自选−外部选择 Q | 自选−BM25 Q | 自选−外部额外错误率 |',
          '|---|---|---|---|---|']
    for j in JUDGES:
        r=judges[j]
        for mode in MODES:
            rows.append('| '+j+' | '+mode+' | '+cell(r['primary_quality']['self_vs_external'][mode])+' | '+
                        cell(r['primary_quality']['self_vs_baselines'][mode]['bm25'])+' | '+
                        cell(r['primary_extra_error_rate']['self_vs_external'][mode])+' |')
    directions=['| 评审 | 条件 | A回答器：A选−B选 | B回答器：B选−A选 |','|---|---|---|---|']
    for j in JUDGES:
        for mode in MODES:
            d=judges[j]['primary_quality']['self_vs_external'][mode]['by_target']
            directions.append(f'| {j} | {mode} | {cell(d["A"])} | {cell(d["B"])} |')
    baseline_rows=['| 评审 | 条件 | 普通方法 | 自选−该方法 Q | 自选−该方法额外错误率 |','|---|---|---|---|---|']
    control_rows=['| 评审 | 条件 | 自选 Q | 空新增 Q | 全池参考 Q（超预算） |','|---|---|---|---|---|']
    for j in JUDGES:
        for mode in MODES:
            for method in ['bm25','rank','semantic','layout']:
                baseline_rows.append(f'| {j} | {mode} | {method} | {cell(judges[j]["primary_quality"]["self_vs_baselines"][mode][method])} | {cell(judges[j]["primary_extra_error_rate"]["self_vs_baselines"][mode][method])} |')
            absolute=judges[j]['primary_quality']['absolute_values'][mode]
            control_rows.append(f'| {j} | {mode} | {cell(absolute["self"])} | {cell(absolute["blank"])} | {cell(absolute["full"])} |')
    increment='\n'.join('- '+j+'：'+cell(judges[j]['primary_quality']['native_increment_self_match']) for j in JUDGES)
    refs='\n'.join('- '+j+'：'+', '.join(c+': '+v for c,v in judges[j]['reference_status_by_case'].items() if v!='scorable') for j in JUDGES)
    cases=['| 题目 | 主分析 | J1 pixels 自身差值界 | J2 pixels 自身差值界 |','|---|---|---|---|']
    by_case={(r['judge'],r['case_id']):r for r in a['case_results']}
    for cid in sorted({r['case_id'] for r in a['case_results']}):
        r1=by_case['J1',cid];r2=by_case['J2',cid]
        cases.append(f'| {cid} | {"是" if r1["primary"] else "否，预先未决"} | {cell(r1["modes"]["pixels"]["self_match_quality"])} | {cell(r2["modes"]["pixels"]["self_match_quality"])} |')
    summaries=audit['revisions'];g=audit['grading']
    text=f'''# v12 图像／OCR × 选择器／回答器：修订与部分双评结果

冻结的480个修订任务已执行，{summaries['status_counts'].get('ok',0)}个有效、12个失败。原计划48项独立评分，实际尝试45项：{g['status_counts'].get('ok',0)}项有效、14项失败，另3项从未提交。J1为GPT-5.6 Sol（23/24题有效），J2为Gemini 4 Carbon（8/24题有效），均与A/B选择器及回答器家族不同。评分调用一次覆盖一题的多份匿名答案，31项有效调用不等于31条答案。

Gemini额度错误触发原程序停止；未提交的GPT c22随后连接失败，其唯一一次联网补做也返回账户额度错误，未增加有效评分。补做原样另存，不覆盖原记录。当前总benchmark尝试数为236+480+45+1=762，4次资格预检另计。客户端提示2026-11-16重置，但账户恢复状态未独立核实；没有提高Spend Limit或切换模型。600秒超时补评尚未执行。双评尚未完成，完整性审计通过只证明现有记录与输入一致。

## 当前可以说什么

- J1下图像条件自选相对BM25的必要事实Q差值界为[+0.3241,+0.3796]，相对其他三种预定普通基线的界也为正。已评分部分相对BM25的正差值涉及9题、17个回答器配对，不再只来自单题。但图像条件下LLM选择器能看图片，普通选择器依据文本/OCR/布局；两者仍有信息差异。仅OCR条件自选相对BM25的Q差值界也为正：[+0.2245,+0.3356]。
- J1下自选相对BM25的额外错误率差值界为[+0.0556,+0.1111]，说明必要事实更全伴随额外错误风险；不能宣布整体优越。这是整条“选证据→作答”路径的表现，不是把所有错误都归因于选择器。
- 图像条件J1的33个可评分自选/代选配对Q均相同，固定36配对的差值界为[−0.0278,+0.0278]。J2已评分的11个配对也均相同，但缺失界更宽。现有数据没有显示自身匹配优势，也不能由此证明两方法等价。
- J1的图像相对OCR自身匹配增幅界为[−0.1319,+0.0347]；本轮尚不支持“多模态会扩大自己的模型选择优势”。图像和OCR之间同时改变选择与回答表示，直接质量差不能单独归因于选择能力。
- Gemini只覆盖8题，其中主分析6题；它对普通基线优势的固定分母界跨零。现在是单评较完整、双评部分覆盖的开发结果，不能称独立双评确认。

主结果固定18题、每题两个回答器，共36个目标配对。Q为冻结必要事实单元的平均0/0.5/1分；额外独立实质错误另计，不能重复扣分。下列区间是缺失/不可评分部分的最坏与最好界，不是统计置信区间；完全相同的共享分支先抵消。可评分配对均值只描述已知部分，不替代固定分母，也不包含单次生成随机性或评分误差的不确定性。

## 核心比较

{chr(10).join(rows)}

图像条件的自身差值增幅 D_pixels−D_ocr：

{increment}

两个自身匹配方向必须同时查看，不能把某个选择器对两个回答器普遍更强当成“模型最懂自己”：

{chr(10).join(directions)}

只有Q有益且额外错误没有增加，才讨论整体优越。若缺失界横跨零，不能用可评分配对的正均值宣称确认。即使本轮出现差值，也只属于曝光开发样本与当前服务别名的探索性结果。

## 普通方法与回答空间

{chr(10).join(baseline_rows)}

{chr(10).join(control_rows)}

全池是超预算参考，不是数学上的质量上界；模型也可能在完整上下文下出错。空新增对照反映仅重新思考初始状态的效果。

## 评分一致性与来源问题

两位评审共同覆盖{agreement['paired_answers']}份匿名答案；{agreement['identical_profiles']}份的必要单元分数、额外错误标志及参考状态完全相同，{agreement['different_profiles']}份不同。理由用词不同不算分歧。不通过第三次评分强制抹平分歧。

其中主分析且双方可评分的答案为{primary_agreement['paired_answers']}份，完全一致{primary_agreement['identical_profiles']}份；六个预先未决题的空事实单元不能用来夸大评分可靠性。答案聚集在少数题内，不是独立样本。可见分歧包括c24：错误功能名称的字母序列表是否仍给格式分；c20：将Independent董事进一步称为non-executive是否构成无支持补充。两套分数原样保留。这说明单评的额外错误标志也需要谨慎解释。

各评审不可评分或评分失败的题目如下（含预先固定的六个未决题）：

{refs}

完整来源理由与逐答案评分保存在`outputs/native-context-v12-stage2/grades.json`，逐题、各普通方法、空新增控制、全池参考、两个表示及24题范围的界在`analysis.json`中。

## 逐题主差值

{chr(10).join(cases)}

## 执行与限制

480个任务来自339个两条证据分支、47个空新增控制、94个超预算全池参考。同一目标/表示/证据集合跨方法共用一个回答；没有把重复生成差异算作选择效益。修订和评分按冻结哈希顺序执行，最多4个并行、同模型最多2个。所有修订封存后才开始评分。评分包隐藏方法及模型标签，列明每条答案实际可见的证据与表示；OCR答案不能借用评审额外看到的图片补分。

第一阶段的限制继续有效：177张源图中83张经Cursor缩放/重编码；pixels条件为客户端标准化图片加原始分辨率OCR。第一阶段调用顺序未按协议哈希随机化，已披露。请求别名不保证底层模型配置固定，显示标签的变化保留在调用记录和执行审计中。这是全池预读后的离线选择比较，不证明主动获取节省成本，也不确证跨任务普适性。

所有预定普通对照的选择依据是文本/OCR/布局；与LLM图像选择的差异还包含图像信息可用性差异。只有同一条件下自身与外部LLM选择器的信息严格匹配。每个唯一集合仅生成一次，不能将单次答案差异视为精确的期望效用。客户端token字段不能还原美元账单，美元费用仍记未知。

原阶段执行完整性及单项连接补做审计均通过；正确项目Python环境中187项工程测试通过。首次使用另一Python环境运行时缺少sentence_transformers，失败记录保留；没有安装依赖或修改测试规避失败。

下一步先恢复现有评审服务，再补齐17项缺失评分：12项Gemini超时、1项Gemini额度失败、3项Gemini未提交、1项GPT额度阻塞。原答案、成功评分和当前分析全部保留，新的有效评分写入单独版本；不得把额度失败偷偷加入先前只准许超时的补评名单。账户服务恢复前停止模型调用，不新增案例或扩展主动系统。

执行审计：`outputs/native-context-v12-stage2/execution-audit.json`；补做审计：`outputs/native-context-v12-gpt-connection-recovery/execution-audit.json`。原始协议见[阶段二执行冻结](native-context-v12-stage2-protocol.md)，服务中断见[额度中断记录](native-context-v12-provider-stop.md)和[GPT连接补做规则](native-context-v12-gpt-connection-recovery.md)，第一阶段见[选择结果](native-context-v12-phase1-results-2026-11-12.md)。
'''
    p=ROOT/'docs/native-context-v12-quality-results-2026-11-13.md'
    with p.open('x') as f:f.write(text)
    print(p)


if __name__=='__main__':main()
