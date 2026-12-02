# Optiver-Explaining-Markets-2026Q4

面向 [Explaining Markets 2026 Q4](https://explainingmarkets.ai/) 的财报事件预测项目，使用财报事实、事前市场预期和期权统计，预测个股下一交易日异常收益在同期事件中的百分位

##### 目录

| 路径 | 内容 |
| --- | --- |
| `src/explaining_markets/` | 材料解析、模型推理、评分与实时提交 |
| `experiments/` | 文本模型、LLM 回放、策略比较与运行验证 |
| `assets/` | 词模型与情绪回归参数 |
| `outputs/results/` | 实验汇总指标 |
| `scripts/`、`tests/` | 运行工具与测试 |
| `docs/` | 技术方案、模型卡、实验记录与运行说明 |

##### 实验方案与结果

以财报 surprise 的回归作为评分基准，使用 $\Delta R^2$ 衡量加入模型预测后的解释力。文本路线使用 TF-IDF 与 Ridge 回归，并比较加入 FinBERT 或 CardiffNLP 情绪特征后的表现。先用 2025Q4 和 2026Q1 训练，在 2026Q2 选定配置，随后用截至 Q2 的样本重新拟合并在 Q3 验证。LLM 路线由 DeepSeek V4-Pro 比较披露事实与事前预期，在 Q4 财报事件上做历史回放

| 实验 | 可评分事件 | $\Delta R^2$ |
| --- | ---: | ---: |
| Q3 · TF-IDF + Ridge | 2,275 | 0.02661 |
| Q3 · TF-IDF + FinBERT + Ridge | 2,275 | 0.06130 |
| Q3 · TF-IDF + CardiffNLP + Ridge | 2,275 | 0.07219 |
| Q4 · TF-IDF + CardiffNLP + Ridge 回放 | 79 | 0.01709 |
| Q4 · DeepSeek V4-Pro 回放 | 123 | 0.03686 |

[研究方法](docs/research.md) · [实验结果](docs/results.md) · [运行说明](docs/workflow.md) · [模型卡](docs/model-card.md)
