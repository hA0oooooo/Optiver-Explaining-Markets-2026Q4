PY = uv run --locked python

.PHONY: setup check deploy health smoke model-smoke logs research-data research-prepare research research-report research-effort research-confirm-prepare research-confirm research-cloud-prepare research-cloud-pilot research-cloud

setup:
	uv sync --locked

check:
	uv run --locked pytest -q

deploy:
	uv run --locked modal deploy -m explaining_markets.modal_app

health:
	$(PY) scripts/check_pipeline.py

smoke:
	$(PY) scripts/check_pipeline.py --send-test

model-smoke:
	$(PY) scripts/check_model.py

logs:
	uv run --locked modal app logs explaining-markets-starter

research-data:
	$(PY) -m experiments.research download

research-prepare:
	$(PY) -m experiments.research prepare

research:
	$(PY) -u -m experiments.research cycle

research-report:
	$(PY) -m experiments.research report

research-effort:
	$(PY) -u -m experiments.research effort-study

research-confirm-prepare:
	$(PY) -m experiments.research confirm-prepare

research-confirm:
	$(PY) -u -m experiments.research confirm --max-calls 400 --max-usd 6 --workers 8

research-cloud-prepare:
	$(PY) -m experiments.llm.cloud_research prepare

research-cloud-pilot:
	$(PY) -u -m experiments.llm.cloud_research pilot

research-cloud:
	$(PY) -u -m experiments.llm.cloud_research run

research-lexical-prepare:
	$(PY) -m experiments.text.lexical_research prepare

research-lexical:
	$(PY) -m experiments.text.lexical_research run

research-lexical-refresh-prepare:
	$(PY) -m experiments.text.lexical_research refresh-prepare

research-lexical-refresh:
	$(PY) -m experiments.text.lexical_research refresh

lexical-smoke:
	$(PY) scripts/check_model.py --predictor lexical

budget-smoke:
	$(PY) scripts/check_model.py --predictor budget

evidence-smoke:
	$(PY) scripts/check_model.py --predictor evidence

collect-evidence:
	$(PY) scripts/collect_evidence.py

capture-candidate-shadow:
	HF_HUB_DISABLE_PROGRESS_BARS=1 TRANSFORMERS_VERBOSITY=error TOKENIZERS_PARALLELISM=false UV_PROJECT_ENVIRONMENT=.venv/sentiment uv run --locked --no-dev --python 3.12 --with 'torch==2.9.0' --with 'transformers==4.57.1' python scripts/capture_candidate_shadow.py

research-prospective-snapshot:
	$(PY) -m experiments.evaluation.prospective_eval snapshot

research-prospective-eval:
	$(PY) -m experiments.evaluation.prospective_eval run

research-distill-prepare:
	$(PY) -m experiments.text.distill_research prepare

research-distill:
	$(PY) -u -m experiments.text.distill_research run

research-history-prepare:
	$(PY) -m experiments.text.history_research prepare

research-history:
	$(PY) -u -m experiments.text.history_research run

research-character-prepare:
	$(PY) -m experiments.text.character_research prepare

research-character:
	$(PY) -u -m experiments.text.character_research run

research-guidance-prepare:
	$(PY) -m experiments.text.guidance_research prepare

research-guidance:
	$(PY) -u -m experiments.text.guidance_research run

EMBEDDING_RUN = HF_HUB_DISABLE_PROGRESS_BARS=1 TRANSFORMERS_VERBOSITY=error TOKENIZERS_PARALLELISM=false UV_PROJECT_ENVIRONMENT=.venv/embedding uv run --locked --python 3.12 --with 'torch==2.9.0' --with 'transformers==4.57.1'

research-embedding-download:
	HF_HUB_DISABLE_PROGRESS_BARS=1 uv run --locked --with 'huggingface-hub==0.36.0' python -u -m experiments.text.embedding_research download

research-embedding-prepare:
	$(EMBEDDING_RUN) python -m experiments.text.embedding_research prepare

research-embedding-encode:
	$(EMBEDDING_RUN) python -u -m experiments.text.embedding_research encode

research-embedding:
	$(EMBEDDING_RUN) python -u -m experiments.text.embedding_research run

research-finbert-download:
	HF_HUB_DISABLE_PROGRESS_BARS=1 uv run --locked --with 'huggingface-hub==0.36.0' python -u -m experiments.text.finbert_research download

research-finbert-convert:
	$(EMBEDDING_RUN) python -u -m experiments.text.finbert_research convert

research-finbert-probe:
	$(EMBEDDING_RUN) python -u -m experiments.text.finbert_research probe

research-finbert-prepare:
	$(EMBEDDING_RUN) python -m experiments.text.finbert_research prepare

research-finbert-encode:
	$(EMBEDDING_RUN) python -u -m experiments.text.finbert_research encode

research-finbert:
	$(EMBEDDING_RUN) python -u -m experiments.text.finbert_research run

research-finbert-forward-prepare:
	$(EMBEDDING_RUN) python -m experiments.evaluation.finbert_forward prepare

research-finbert-forward:
	$(EMBEDDING_RUN) python -u -m experiments.evaluation.finbert_forward run

research-twitter-download:
	HF_HUB_DISABLE_PROGRESS_BARS=1 uv run --locked --with 'huggingface-hub==0.36.0' python -u -m experiments.text.twitter_sentiment_research download

research-twitter-convert:
	$(EMBEDDING_RUN) python -u -m experiments.text.twitter_sentiment_research convert

research-twitter-probe:
	$(EMBEDDING_RUN) python -u -m experiments.text.twitter_sentiment_research probe

research-twitter-prepare:
	$(EMBEDDING_RUN) python -m experiments.text.twitter_sentiment_research prepare

research-twitter-encode:
	$(EMBEDDING_RUN) python -u -m experiments.text.twitter_sentiment_research encode

research-twitter:
	$(EMBEDDING_RUN) python -u -m experiments.text.twitter_sentiment_research run

research-twitter-forward-prepare:
	$(EMBEDDING_RUN) python -m experiments.evaluation.twitter_forward prepare

research-twitter-forward:
	$(EMBEDDING_RUN) python -u -m experiments.evaluation.twitter_forward run

research-twitter-runtime-prepare:
	$(EMBEDDING_RUN) python -u -m experiments.runtime.runtime_research prepare

research-twitter-runtime:
	HF_HUB_DISABLE_PROGRESS_BARS=1 TRANSFORMERS_VERBOSITY=error TOKENIZERS_PARALLELISM=false UV_PROJECT_ENVIRONMENT=.venv/sentiment uv run --locked --no-dev --python 3.12 --with 'torch==2.9.0' --with 'transformers==4.57.1' python -u -m experiments.runtime.runtime_research profile

research-twitter-cloud-prepare:
	$(PY) -m experiments.runtime.runtime_cloud prepare

research-twitter-cloud:
	uv run --locked modal run --detach -m experiments.runtime.runtime_cloud

research-twitter-cloud-collect:
	$(PY) -m experiments.runtime.runtime_cloud collect

research-context-prepare:
	$(EMBEDDING_RUN) python -m experiments.text.latent_sentiment_research prepare

research-context-encode:
	$(EMBEDDING_RUN) python -u -m experiments.text.latent_sentiment_research encode

research-context:
	$(EMBEDDING_RUN) python -u -m experiments.text.latent_sentiment_research run

research-twitter-q4-prepare:
	$(EMBEDDING_RUN) python -m experiments.evaluation.target_quarter_audit prepare

research-twitter-q4:
	$(EMBEDDING_RUN) python -u -m experiments.evaluation.target_quarter_audit run

research-policy-compare-prepare:
	$(PY) -m experiments.evaluation.policy_comparison prepare

research-policy-compare:
	$(PY) -m experiments.evaluation.policy_comparison run

research-q4-prepare:
	$(PY) -m experiments.evaluation.q4_audit prepare

research-q4-audit:
	$(PY) -m experiments.evaluation.q4_audit run

research-contest-prepare:
	$(PY) -m experiments.evaluation.q4_audit contest-prepare

research-contest-audit:
	$(PY) -m experiments.evaluation.q4_audit contest-run

.PHONY: research-lexical-prepare research-lexical lexical-smoke research-distill-prepare research-distill research-history-prepare research-history
.PHONY: research-q4-prepare research-q4-audit research-contest-prepare research-contest-audit
.PHONY: research-lexical-refresh-prepare research-lexical-refresh
.PHONY: budget-smoke
.PHONY: evidence-smoke collect-evidence
.PHONY: capture-candidate-shadow
.PHONY: research-prospective-snapshot research-prospective-eval
.PHONY: research-character-prepare research-character
.PHONY: research-guidance-prepare research-guidance
.PHONY: research-embedding-download research-embedding-prepare research-embedding-encode research-embedding
.PHONY: research-finbert-download research-finbert-convert research-finbert-probe research-finbert-prepare research-finbert-encode research-finbert
.PHONY: research-finbert-forward-prepare research-finbert-forward
.PHONY: research-twitter-download research-twitter-convert research-twitter-probe research-twitter-prepare research-twitter-encode research-twitter
.PHONY: research-twitter-forward-prepare research-twitter-forward
.PHONY: research-twitter-runtime-prepare research-twitter-runtime
.PHONY: research-twitter-cloud-prepare research-twitter-cloud research-twitter-cloud-collect
.PHONY: research-context-prepare research-context-encode research-context
.PHONY: research-twitter-q4-prepare research-twitter-q4
.PHONY: research-policy-compare-prepare research-policy-compare
