##### 环境

在仓库根目录使用 uv，`pyproject.toml` 声明依赖与测试配置，`uv.lock` 固定依赖版本

```sh
make setup
make check
```

##### 本地词模型推理

```sh
uv run --locked python - <<'PY'
from explaining_markets.lexical import load_model, predict_text

model = load_model('assets/lexical-v1.json.gz')
print(predict_text(model, 'Revenue exceeded expectations and guidance was raised.'))
PY
```

##### 历史数据与词模型训练

在根目录 `.env` 填写 `EM_API_KEY` 后获取赛事历史数据。提交时保留凭据字段的空值

```sh
make research-data
make research-lexical-prepare
make research-lexical
```

##### CardiffNLP 推理

使用 Python 3.12 的依赖环境获取固定版本的编码器并转换为 safetensors

```sh
make research-twitter-download
make research-twitter-convert
UV_PROJECT_ENVIRONMENT=.venv/sentiment uv run --locked --python 3.12 --with 'torch==2.9.0' --with 'transformers==4.57.1' python - <<'PY'
from explaining_markets.sentiment import SentimentPredictor

model = SentimentPredictor(
    'outputs/models/twitter-roberta-sentiment-2022',
    'assets/cardiff-ridge-v1.json.gz',
    device='cpu', threads=2,
)
bundle = {'items': [{'id': 'earnings-call-facts', 'content': ['Revenue increased and the company raised guidance.']}]}
print(model.predict(bundle))
PY
```

候选训练入口为 `experiments/text/twitter_sentiment_research.py` 和 `experiments/text/finbert_research.py`，训练设置见[研究方法](research.md)

##### 实时预测

按[官方文档](https://explainingmarkets.ai/docs)设置参赛条目，在 `.env` 填写赛事 API 和 webhook 签名凭据。`EM_PREDICTOR=lexical` 使用词模型，`EM_PREDICTOR=llm` 使用已配置的模型 API

```sh
make deploy
make health
make smoke
```

`make health` 查询赛事接口状态，`make smoke` 触发官方合成 TEST。实时入口及预算处理见[部署架构](architecture.md)
