PYTHON ?= .venv/bin/python
DATASET ?= data/raw/your-dataset.csv  # replace with your licensed CSV

.PHONY: install lint format typecheck test security train evaluate serve
install:
	$(PYTHON) -m pip install --require-hashes --no-deps --no-build-isolation -r build-requirements.txt
	$(PYTHON) -m pip install --require-hashes --no-deps -r requirements.lock
	$(PYTHON) -m pip install --no-deps --no-build-isolation -e .
	pre-commit install
lint:
	ruff check .
format:
	ruff format .
typecheck:
	mypy src
test:
	pytest -q
security:
	bandit -q -r src
	pip-audit --requirement requirements.lock
	pip-audit --requirement requirements-prod.lock
train:
	phishing-url-detector train --dataset "$(DATASET)"
evaluate:
	phishing-url-detector evaluate
serve:
	$(PYTHON) -m uvicorn --factory phishing_url_detector.api:create_app --host 127.0.0.1 --port 8000
