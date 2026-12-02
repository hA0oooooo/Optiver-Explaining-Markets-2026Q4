##### 研究问题

给定财报披露事件及当时可获得的信息，预测焦点资产下一交易日的市场调整后累计异常收益在评分期事件中的百分位。0 表示最低端、0.5 表示中位数、1 表示最高端

[官方规则](https://explainingmarkets.ai/contest-rules) 规定了事件的 `knowledge_cutoff`，官方为该事件提供的材料可按规则使用。实际收益、财报 surprise 与其他事后信息仅用于构造历史训练标签和评分

##### 大模型策略

`src/explaining_markets/predict.py` 将官方财报前研究 preview 作为市场预期，再比较财报事实中的收入、EPS、业务指标和指引，识别相对预期的新增信息。期权隐含波动及绝对移动幅度作为不确定性背景，skew 作为定价不对称性信息

模型返回结构化 JSON 中的唯一预测百分位。DeepSeek Pro 历史实验采用 max 推理，后续全量回放使用 SSE 流式传输和服务商的输出容量上限。实时配置另设推理总时限，推理失败可回退至词模型

##### 词模型

`experiments/text/lexical_research.py` 提取财报事实的 unigram、bigram TF-IDF 特征，使用 Ridge 回归。词表最多 60,000 维，`min_df=3`，启用 sublinear TF。训练比较直接预测收益排名和预测收益排名对财报 surprise 回归后的残差两种目标，正则系数为 1、10、100

2025Q4、2026Q1 用于初始训练，2026Q2 用于选择超参数，然后以截至 Q2 的 6,152 个可评分事件重新拟合选定的收益排名残差模型（alpha=100）。训练标签的残差化使模型聚焦财报 surprise 以外的解释信息，预测时仅依赖文本

##### 情绪特征模型

固定 FinBERT 或 CardiffNLP 编码器，对每条财报事实提取正向、中性、负向情绪概率，长文本按 token 分段并加权汇总。以事件为单位汇总三类概率的均值、最大值和分类占比，得到九维特征

比较情绪特征单独使用及与 TF-IDF 拼接的六组 Ridge 配置（alpha=1、10、100），使用 Q2 选择配置。CardiffNLP 选定词与情绪联合、alpha=10，以相同的历史训练总体重新拟合，并在 Q3 做时间验证

`assets/cardiff-ridge-v1.json.gz` 保存固定词特征与情绪回归参数，`src/explaining_markets/sentiment.py` 提供独立推理。编码器未微调，需从固定的公开模型版本获取权重

##### 评分

令 $y_i$ 为实际异常收益的百分位秩，$s_i$ 为财报 surprise 的百分位秩，$p_i$ 为参赛预测。官方以线性回归比较两种模型

$$
\begin{aligned}
y_i &= \alpha_0+\beta_0 s_i+\epsilon_i \\
y_i &= \alpha+\beta_1 p_i+\beta_2 s_i+\epsilon_i
\end{aligned}
$$

$$
\Delta R^2=R^2_{\text{surprise+prediction}}-R^2_{\text{surprise}}
$$

比赛共同评分样本中的缺失有效预测按该条目已有有效预测的均值填补。历史回测使用相同评分口径，并记录原始事件数、可评分事件数和覆盖率

##### 来源与许可

- [Explaining Markets Modal Starter](https://github.com/explaining-markets/starter-modal) 提供基础 webhook 与部署接口
- [Explaining Markets 官方评分源码](https://github.com/explaining-markets/examples/blob/501bd3182cd42cf61a727e05bd4b3089b8d1338d/src/examples/scoring.py)，冻结 commit `501bd3182cd42cf61a727e05bd4b3089b8d1338d`，MIT 许可及版权声明保留在 `src/explaining_markets/scoring.py`
- [CardiffNLP Twitter-roBERTa-base Sentiment (2022)](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest/tree/3216a57f2a0d9c45a2e6c20157c20c49fb4bf9c7)，CC BY 4.0，原作者 Daniel Loureiro、Francesco Barbieri、Leonardo Neves、Luis Espinosa Anke、Jose Camacho-Collados，[TimeLMs](https://aclanthology.org/2022.acl-demo.25/)。权重格式转换保持参数一致，另行训练收益残差回归
- [ProsusAI/finbert](https://huggingface.co/ProsusAI/finbert/tree/5fcfed04a2ca89adf4170ec0a4715103ed7745db)，历史非商业研究候选，模型权重的使用条件需按[模型卡许可](https://huggingface.co/ProsusAI/finbert/blob/0bc2ac10dda6929bcb1f77ccc43c7c5c424f031/README.md)执行

仓库代码沿用 MIT 许可，见 [LICENSE](../LICENSE)。第三方权重及数据遵循原始来源的适用条款，原始模型权重、官方归档数据和逐事件结果通过各自来源获取，保存在本地 Git 忽略目录
