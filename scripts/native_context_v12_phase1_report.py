#!/usr/bin/env python3
"""Summarize locked phase one without converting choice differences to utility claims."""
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.native_context_v12_run import OUT,read,write,sha,lockcheck
from scripts.native_context_v12_resume import effective_read


def main():
    lockcheck(OUT/'selection-lock.json');lockcheck(OUT/'normalization-amendment-lock.json')
    s=read(OUT/'phase1-summary.json');assert read(OUT/'phase1-audit.json')['passed']
    prep=ROOT/'outputs/native-context-v12-revision-preparation';lockcheck(prep/'input-lock.json');p=read(prep/'config.json')
    assert read(prep/'audit.json')['passed']
    failures=[]
    for folder in sorted((OUT/'calls').iterdir()):
        r=effective_read(folder/'record.json')
        if r['status']!='ok':failures.append(f"- `{folder.name}`: {r.get('error','unknown')}，保留缺失，不重试。")
    agreement=s['self_external_agreement'];change=s['pixel_vs_ocr_selection_changes'];target=s['target_state_selection_changes']
    same=lambda m:f"{agreement[m]['same']}/{agreement[m]['valid_pairs']}"
    text=f'''# v12 图像／OCR 交叉选择：第一阶段结果

24题完整候选池的真实选择阶段已完成。共{s['benchmark_client_requests']}次benchmark请求，以及本轮{s['qualification_requests_this_run']}次独立评审像素预检。另有封存的首次预检{s['archived_preflight_qualification_requests']}次，不计入benchmark结果；含预检合计{s['all_phase_one_client_requests_including_archived_preflight']}次客户端请求。初始答案有效{s['initial_status_counts'].get('ok',0)}/48；选择有效{s['selection_status_counts'].get('ok',0)}/192。选择已封存，尚未生成本轮修订答案或运行质量评分，因此本报告不能回答自选是否提高了答案质量。

## 已执行的对照

A=Grok 4.7 Medium Fast，B=Claude Opus 5.5 Medium，实际客户端标签见机器报告。每个目标初始答案在pixels与OCR条件共用；每个目标/表示下，两个选择器收到逐字相同的输入和图像路径，从完整候选池选择两条证据。普通方法BM25、模态内倒数排名、MiniLM及布局对照均已冻结。

同一请求别名的返回标签并非始终相同：4次Claude请求标为`Claude Opus 5.5 1M`，而通常为`Claude Opus 5.5 300K Medium`；6次Grok标签省略了通常显示的256K字样。逐次标签保存在`model-label-audit.json`。标签差异本身既不能证明底层配置改变，也不能证明只是显示差异。因此自身/外部关系按冻结请求别名定义，底层模型版本及配置全程固定尚未证实；这一限制必须延续到后续质量结论，不能删除这些调用来制造更整齐的结果。

| 选择行为（不是质量指标） | 结果 |
|---|---:|
| pixels：自身与外部选择器选中相同集合 | {same('pixels')}个有效配对（计划48） |
| OCR：自身与外部选择器选中相同集合 | {same('ocr')}个有效配对（计划48） |
| 同一目标/选择器，pixels与OCR选集不同 | {change['changed']}/{change['valid_pairs']}个有效配对（计划96） |
| 同一选择器/表示，不同目标状态选集不同 | {target['changed']}/{target['valid_pairs']}个有效配对（计划96） |

这些计数只描述本次输出是否不同，差异也可能包含作答随机性，不能单独归因于图像或目标状态。相同集合没有选择差异；不同集合也可能得到同样好、同样差或方向相反的答案。不能从这里宣布大模型优于普通排序，更不能宣布自身选择器优于外部模型。

## 校验、失败与限制

累计验证{s['pixel_image_read_tool_calls']}次图像读取；所有有效请求都有独立会话，原图分支读取全部指定候选、OCR分支无工具读取。成功输出经过精确路径、图像blob、JSON模式和候选ID校验。失败如下：

{chr(10).join(failures) or '- 无调用失败。'}

两份首波原图输出被旧校验器误拒绝。客户端对177张图中的{s['normalized_image_sources']}张做了缩放/重编码，传输blob标识不等于源文件哈希；已用同一客户端的Jimp实现独立复现转换，两份旧输出的16次读取逐一匹配。原始错误记录不改写，另外保存机械重验结果，模型调用未重做。实验中的pixels应表述为**客户端缩放后的图片加相同OCR**，并非原始分辨率；OCR来自完整分辨率原图。

调用顺序另有偏差：初始答案和选择按固定题目/目标/表示顺序运行，未实现协议所写的哈希顺序。实际时间和次序全部保留；不能排除时间相关服务变化。修订任务已按预定种子哈希排序。完整记录见[技术修订](native-context-v12-normalization-amendment.md)及[执行偏差](native-context-v12-execution-deviations.md)。

评分仍坚持预先固定18题主分析、6题来源未决诊断，不根据本轮胜负筛题。技术缺失必须继续传递，并在固定分母上报告界限；这24题是曝光开发样本，单次修订不会提供平均随机作答效用的精确估计。

## 下一阶段已准备，未调用

去重后已准备{p['planned_revision_requests']}个修订任务：{p['branch_role_counts'].get('budget_two',0)}个预算两条证据的分支、{p['branch_role_counts'].get('blank_control',0)}个无新增证据控制和{p['branch_role_counts'].get('full_pool_reference',0)}个超预算全池参考。同一目标/表示/证据集合跨方法共用一次回答；方法标签、选择器理由和未选证据不进入修订提示。两个独立评审已通过像素预检，但尚未评分。

本轮阶段请求上限仍为240个benchmark逻辑任务；缺失初始答案导致4个依赖选择未提交，不填充其他任务来用满额度。后续修订有独立阶段检查点和720请求上限，当前准备脚本没有提交任何修订请求。

工程验证：169项测试通过；选择轨迹与480个准备任务的独立输入审计通过。这些检查验证执行完整性，不验证研究假设。

机器记录：`outputs/native-context-v12-run/phase1-summary.json`、`phase1-audit.json`；下一阶段输入：`outputs/native-context-v12-revision-preparation/`。美元费用未知，CLI token字段不能当作美元账单。
'''
    path=ROOT/'docs/native-context-v12-phase1-results-2026-11-12.md'
    with path.open('x') as f:f.write(text)
    print(path)


if __name__=='__main__':main()
