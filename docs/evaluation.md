##### 正式比赛的评价对象

2026 Q4 Contest 的评分期覆盖 10 月 12 日至 12 月 15 日。每个事件在指定期限内的第一条有效预测参与评分。同一条目可以在赛段内更新策略，新配置应用于随后发生的事件

官方对统一的可评分事件样本计算 $\Delta R^2$，对漏交与无效预测按提交条目自己的有效预测均值填补。因此正式分数衡量整个赛段的累计预测质量与覆盖表现

##### 前瞻实验协议

历史研究后保留一个固定候选，与当前正式策略使用同一批未来事件的官方材料产生预测。保存最早材料、时间、资产身份、冻结模型和实际提交回执，等待官方归档的结果标签

- 预先冻结不少于 100 个可评分资产的选择规则
- 候选与正式策略使用完全相同的有资格事件，配对覆盖至少 95%
- 按冻结官方口径计算缺失填补及 $\Delta R^2$
- 晋级参考门槛为配对增量至少 0.01，日期聚类 Bootstrap 的 95% 区间下界大于零

`experiments/evaluation/prospective_eval.py` 负责评估实际提交，`experiments/evaluation/twitter_forward.py` 和 `experiments/evaluation/finbert_forward.py` 负责固定候选的后续事件回放，`experiments/evaluation/policy_comparison.py` 实现对实际提交策略和候选的配对比较。普通回放产生本地研究分数，正式比赛回执由官方接口返回

参考 [官方规则](https://explainingmarkets.ai/contest-rules) 与 [研究动机](https://explainingmarkets.ai/about)
