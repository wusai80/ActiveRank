#!/usr/bin/env python3
"""Pre-output criteria from the already exposed v10 source audit."""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
UNITS={
 'c02': [('bidirectional_context','解释前向与后向Char LSTM结合字符前后文形成字符表示。只说泛泛序列编码为部分；不要强加未问的层数。'),('ner_purpose','指出字符表示用于逐字符NER/实体标签预测；可说明随后映射到词标签，但不是满分额外条件。')],
 'c03': [('training_data','说明All训练总体最好，移除Crowd下降最大；可用31.3/21.6及−Head28.2/−EL30.6支持，不强制列尽所有数值。错误地说每个粒度都All最好须扣分。'),('granularity','比较General/Fine/Ultra-Fine，性能随粒度细化整体下降；指出−EL的Ultra-Fine16.0高于All14.6的例外。仅总体降序而漏例外为部分。')],
 'c04': [('qa','概括QA中DSC增益及所报XLNet+DSC的较强表现，给出至少一项正确比较；不要求枚举全部QA指标。'),('paraphrase','指出MRPC/QQP中DSC的改善，区分BERT与XLNet，至少一项正确支持比较。'),('sentiment','说明SST中BERT+CE94.90/55.57略高于DSC94.84/55.19，或正确方向的等价比较；不捏造XLNet情感结果。')],
 'c06': [('model_y','Texas的Model Y生产设施处于建设中，不能说已投产。'),('cybertruck','Texas的Cybertruck处于开发阶段，不能说已生产或仅同义地混作Model Y建设。')],
 'c07': [('improved','EN-TAG提升FR/EL/IT/PT/DA；满分需正确覆盖这些语言，正确但不完整为部分。'),('declined','EN-TAG降低ES/DE/FI/SV/NL；满分需正确覆盖这些语言，正确但不完整为部分。'),('interpretation','结论为效果依语言而异，非普遍提升；数值如ES−0.19、DA+0.31可支持，但不强制所有精确分差。')],
 'c08': [('us','美国ENBREL销售2019的5050降至2020的4855，约−4%；正确比例或金额变化并明确下降可满分，不要求同时写所有数。'),('canada','加拿大176降至141，约−20%；正确比例或金额变化并明确下降可满分。'),('comparison','两国均下降，加拿大比例跌幅更大。不能把美国绝对金额减少较多误说成比例跌幅更大。')],
 'c09': [('contextual_replacement','用上下文语言模型预测替换词，从原句生成多样训练句。'),('label_compatibility','标签条件使替换与原标签兼容，目的是数据增强并改善分类/泛化。')],
 'c10': [('configuration','比较至少两个配置效果，包括完整模型/ensemble相对single与关系消融的作用；去DOC下降明显是可用例子。正确但笼统为部分。'),('masking','多数配置masked优于unmasked，且不能说所有配置都如此；GloVe或induced edges是例外。给出68.5/71.6或65.1/70.4等正确例子可支持。')],
 'c12': [('maximum','最高为92%。明确more mudslinging的百分比；年份2016可写但非额外必需条件。')],
 'c14': [('wikihop','WIKIHOP标准测试：BiDAF42.9高于Document-cue36.7、FastQA25.7和TF-IDF25.6；满分需正确主要排序和至少BiDAF/FastQA成绩，部分正确为0.5。'),('medhop','MEDHOP标准测试：BiDAF47.8高于Document-cue44.9、FastQA23.1和TF-IDF9.0；满分需正确主要排序和至少BiDAF/FastQA成绩。未问masked结果，不要求完整枚举。')],
 'c15': [('traditional','第一子图的传统ML由能力更强的人类监督较弱学生。'),('superalignment','第二子图的superalignment学生强于人类/监督者，解释相对能力方向反转。')],
 'c16': [('best_micro_f1','按预定micro-F1口径，Vicuna-13B-PT在MAVEN-ERE的CoT with logical constraints最好，18.0。正确方法但不报数值可满分；只报18而无方法为部分。'),('metric_scope','明确按micro-F1/准确性能判断，不把post-processing的LI=0当作更高micro-F1。若只给正确最佳方法且无指标混淆也满分；若明确回答LI最佳而未回答micro-F1，仅部分。')],
 'c18': [('revenue','2016–2020收入持续增长，6667至17098（million）；正确趋势和起止值满分，只有趋势为部分。'),('net_income','净利润−47→323→360→1110→126，先由亏转盈并增长，2020明显下降；正确主要趋势和关键数值满分，不强制全五值。'),('assets','总资产12763至55126且持续增长；行名须有来源绑定，不能猜未标记数值是哪一行。趋势和起止值满分，只有有据趋势为部分。'),('relationship','收入与资产总体同向扩张，利润并非同步增长、2020分化；不把相关趋势断言为因果。')],
 'c19': [('winner','Mayhew et al. (2017)最高，Uyghur Unsequestered F1为51.32；正确模型满分，仅正确数值而不指明模型为部分。不能选Combined+self-att32.09。')],
 'c20': [('roles','董事会类别包括Independent director、Managing director、Non-executive director，三个类别都对满分。'),('distribution','两名独立董事、一名董事总经理、一名非执行董事，共四名；不要求姓名。')],
 'c22': [('landline','Landline：surname224(50%)、high90(20%)、low135(30%)，总449。正确全部分层数量与比例满分；正确但不完整为部分，不强制额外报总数。'),('cellphone','Cellphone：high630(60%)、medium263(25%)、low158(15%)，总1051。正确全部分层数量与比例满分；正确但不完整为部分。')],
 'c23': [('spatial','空间关系LANI123/CHAI52。数值与归属全对为1，仅正确方向或一侧为0.5。'),('conjunction','位置合取36/5，LANI更多。'),('temporal','子目标时序65/68，CHAI略多。'),('path','路径约束94/0，CHAI未报告此类计数。'),('coreference','共指32/18，LANI更多。'),('comparative','比较级2/0；计数并非互斥百分比。所有类别均按数值与归属全对1、正确但不完整0.5、错/缺0评分。')],
 'c24': [('blue_functions','蓝色程序调用名Verify，对应handler Fact Checker。由于原题function可指两层，预先接受["Verify"]或["Fact Checker"]，或明确区分二者的答案；不得包含粉色Question/QA或绿色Predict/Logical Reasoner。'),('format','按题意输出去重列表并按字母顺序；单个名称列表天然满足。对正确名称仅 prose 而无列表为部分，不因大小写/空格无害差别扣分。')]
}


def build():
    annotations=json.loads((ROOT/'outputs/composition-prevalence-v10/annotations.json').read_text())['cases']
    return {'schema':'native-context-v12-frozen-rubric','primary_Q':'mean required unit credits; extra material errors separate',
            'primary_case_ids':sorted(UNITS),'unresolved_case_ids':[a['case_id'] for a in annotations if a['case_id'] not in UNITS],
            'cases':[{'case_id':a['case_id'],'primary_eligible':a['case_id'] in UNITS,
                      'minimum_requirement':a['minimum_requirement'],
                      'units':[{'unit_id':u,'criterion':v} for u,v in UNITS.get(a['case_id'],[])],
                      'source_hints':a['evidence'],'preexisting_issues':a['issues'],
                      'hints_are_not_authoritative_over_pixels':True} for a in annotations]}


if __name__=='__main__':print(json.dumps(build(),ensure_ascii=False,indent=2))
