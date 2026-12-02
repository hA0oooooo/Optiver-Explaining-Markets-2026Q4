# Optiver Explaining Markets 2026Q4 — Model Card

##### 任务与输入

财报事件后的相对市场反应预测，输出下一交易日市场调整后异常收益的百分位。使用官方财报事实、可选的事件前 preview 和期权统计，遵守事件的 `knowledge_cutoff`

##### 策略

| 模型 | 输入及方法 |
| --- | --- |
| DeepSeek V4-Pro | 官方材料与结构化 JSON 输出，比较披露结果和市场预期 |
| Lexical-v1 | 财报事实的 TF-IDF 特征与 Ridge 收益残差回归 |
| CardiffNLP + Ridge | 固定情绪编码器与词特征联合回归，独立研究候选 |

正式实时实现每资产一次 LLM 调用，进行输出范围校验，推理错误或预算不足时可回退到词模型。默认公开配置使用 Lexical-v1

##### 训练与评测

词模型和情绪联合模型使用 2025Q4 至 2026Q2 的历史资料拟合，并在完整 Q3 可评分事件上进行时间验证。Q4 历史回放按归档中的实际收益和 surprise 标签评分

模型评测采用官方 $\Delta R^2$ 口径，详见 [实验结果](results.md) 与 [研究方法](research.md)
