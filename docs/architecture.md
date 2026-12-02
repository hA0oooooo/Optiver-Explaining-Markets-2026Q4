##### 架构

```mermaid
flowchart LR
    A[官方事件 webhook] --> B[验签与去重]
    B --> C[异步获取官方材料]
    C --> D{预测器}
    D --> E[DeepSeek / OpenAI]
    D --> F[TF-IDF + Ridge]
    E -->|错误或预算不足| F
    E --> G[范围校验]
    F --> G
    G --> H[提交预测百分位]
    H --> I[保存回执与评分证据]
```

- `src/explaining_markets/modal_app.py` 接收已签名 webhook，按 Webhook-Id 去重，快速确认后启动后台预测
- `src/explaining_markets/predict.py` 解析财报事实、可选财报前 preview 和期权统计，输出每个资产的预测百分位
- `src/explaining_markets/client.py` 向比赛 API 提交预测
- `src/explaining_markets/spending.py` 记录模型请求前的费用预留与实际用量结算，候选超限或推理失败时由词模型回退
- `src/explaining_markets/evidence.py` 保存预测、模型使用情况与官方接收回执

`EM_PREDICTOR=lexical` 使用打包的词模型，`EM_PREDICTOR=llm` 使用已配置的模型 API。DeepSeek 支持思考模式及流式 JSON 输出，每资产一次模型调用，关闭自动重试

CardiffNLP 联合回归是独立候选模型，由 `src/explaining_markets/sentiment.py` 加载固定编码器及回归参数，可在 CPU 上运行

应用在 `POST /` 与 `POST /competition/webhook` 接收签名事件，按 Standard Webhooks 校验原始请求字节。比赛默认提交窗口为 webhook 确认后五分钟，正式策略需要为材料获取、推理及回传留出时间。普通 TEST 使用 0.5 中性输出，属于非计分链路验证
