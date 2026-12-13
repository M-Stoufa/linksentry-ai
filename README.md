# LinkSentry AI

[![CI](https://github.com/M-Stoufa/linksentry-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/M-Stoufa/linksentry-ai/actions/workflows/ci.yml)
![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB?style=flat-square&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-07405E?style=flat-square&logo=sqlite&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-2f6f4e?style=flat-square)

**A local-first phishing URL detector with a machine-learning classifier, a web dashboard, SQLite history, and LLM-assisted explanations.**

LinkSentry AI estimates whether a URL string resembles known phishing URLs. It analyzes the URL text only: it never opens, fetches, resolves, or executes the submitted link. The classifier is the decision source. An optional LLM explains the result in plain language and never changes the prediction, score, or risk band.

<p align="center">
  <img src="docs/screenshots/01-home.png" alt="LinkSentry AI home page: analyze a URL" width="900">
</p>

## What it does

1. Accepts one URL as text.
2. Extracts lexical features — no network requests.
3. Classifies the URL with a model trained by this project.
4. Maps the score to a cautious band: **Likely legitimate**, **Suspicious**, or **Likely phishing**.
5. Optionally asks an LLM to explain the structured result using features only — never the full URL, path, or query.
6. Stores scans, predictions, explanations, and model metadata in local SQLite.
7. Shows history, dashboard, model-performance, and methodology pages.

## Features

- **URL-only analysis** — the destination is never opened or fetched.
- **Machine-learning classifier** — Logistic Regression or Random Forest artifacts produced by the project pipeline.
- **Cautious display bands** — a narrow "Suspicious" transition window around the binary threshold.
- **LLM explanations with a privacy boundary** — structured features, verdict, score, band, model version, and at most the registrable domain.
- **Redacted history** — query values are stored as `REDACTED`; keys are preserved.
- **Local-first** — binds to `127.0.0.1` by default and uses a local SQLite database.
- **FastAPI + Jinja2 UI** — server-rendered pages with no frontend build step.
- **Tested** — unit, integration, and security tests; hashed lockfiles.

## Screenshots

| Analysis result | Dashboard |
|:---:|:---:|
| <img src="docs/screenshots/07-result-phishing.png" alt="Phishing analysis result with model score and mock AI explanation" width="440"> | <img src="docs/screenshots/04-dashboard.png" alt="Dashboard with model status, recent activity, and system status" width="440"> |

| History | Mobile layout |
|:---:|:---:|
| <img src="docs/screenshots/03-history.png" alt="Prediction history with redacted URLs" width="440"> | <img src="docs/screenshots/mobile/01-home.png" alt="LinkSentry AI on a mobile viewport" width="180"> |

The screenshots use synthetic example URLs and a mock LLM provider. They are UI captures, not evidence of real-world accuracy.

## Quick start

### Requirements

- Python **3.13.5** (the project targets CPython 3.13)
- [uv](https://docs.astral.sh/uv/) for environment and dependency management
- A compatible model artifact, or a labelled CSV dataset you are licensed to use

### 1. Clone and install

```bash
git clone https://github.com/M-Stoufa/linksentry-ai.git
cd linksentry-ai

uv venv --python 3.13.5 .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
uv pip install -e ".[dev]"
```

<details>
<summary>Reproducible install from the hashed lockfiles</summary>

```bash
uv pip install --require-hashes --no-deps -r build-requirements.txt
uv pip install --require-hashes --no-deps -r requirements.lock
uv pip install --no-deps --no-build-isolation -e .
```

</details>

### 2. Configure

```bash
cp .env.example .env             # Windows PowerShell: Copy-Item .env.example .env
```

Open `.env` and set your own values. Do not commit `.env`.

- `MODEL_PATH` — path to a compatible model artifact.
- `DATABASE_PATH` — local SQLite file (default `models/predictions.db`).
- `API_KEY` — optional in development; set a value ≥ 24 characters if you enable an API key requirement.
- `LLM_PROVIDER` — `none` (default), `mock`, or `gemini`.
- `GEMINI_API_KEY` — only when `LLM_PROVIDER=gemini`; keep it in `.env` and never commit it.

### 3. Train or supply a model

The trained model artifact and raw datasets are **not** included in this repository. The default `models/model.joblib` will not exist in a fresh clone.

To train a model from a dataset you are licensed to use, provide a CSV with `URL` and `label` columns. Use the audited source mapping:

- `1 = legitimate`
- `0 = phishing`

The trainer converts this to the project's internal convention (`1 = phishing`). Do not use the internal convention in the CSV.

```bash
mkdir -p data/raw models
.venv/bin/phishing-url-detector train \
  --dataset data/raw/your-authorized-dataset.csv \
  --model models/local-model.json
```

The trainer may choose JSON Logistic Regression or joblib Random Forest and adjust the output suffix. Set `MODEL_PATH` to the exact path it prints. The resulting artifact is local and git-ignored.

If you already have a compatible artifact, put it under `models/` and point `MODEL_PATH` at it. Do not commit it.

### 4. Run

The application requires a model artifact (see **Step 3**). Without one, predictions are unavailable but the UI and health endpoints will still respond.

```bash
make serve
# or
.venv/bin/python -m uvicorn --factory phishing_url_detector.api:create_app \
  --host 127.0.0.1 --port 8000
```

The server prints the address it binds to (default `http://127.0.0.1:8000`). Open that URL in your browser.

> **Note:** On Windows, use `.venv\Scripts\python` instead of `.venv/bin/python`. The `make serve` target is a convenience wrapper; the direct uvicorn command works everywhere.

### 5. Test

```bash
.venv/bin/pytest -q
.venv/bin/ruff check .
.venv/bin/ruff format --check .
.venv/bin/mypy src
.venv/bin/bandit -q -r src
```

CI runs the same suite with the hashed lockfiles.

## How it works

```text
URL string
   │
   ▼
lexical feature extraction  (no network I/O)
   │
   ▼
ML classifier  →  score  →  cautious band
   │
   ├── SQLite history (redacted URL)
   │
   └── optional LLM explanation
         (structured features only; never the full URL)
```

The classifier is the decision source. The LLM is an explanation layer: it receives the verdict, score, band, model version, extracted features, and at most the registrable domain. It never receives the full URL, path, or query, and it cannot override the prediction.

## Configuration

| Variable | Default | Notes |
|---|---|---|
| `MODEL_PATH` | `models/model.joblib` | Compatible artifact produced by the training command |
| `DATABASE_PATH` | `models/predictions.db` | Local SQLite database; git-ignored |
| `API_KEY` | empty | Optional in development; set a value ≥ 24 characters if you require an API key |
| `LLM_PROVIDER` | `none` | `none`, `mock`, or `gemini` |
| `GEMINI_API_KEY` | empty | Server-side only; never commit |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Confirm the current model in Google AI Studio |
| `LLM_TIMEOUT_SECONDS` | `10` | Per-request explanation timeout |
| `LLM_MAX_CONCURRENT` | `2` | Concurrent explanation bound |
| `MAX_BATCH_SIZE` | `100` | Upper bound for batch requests |
| `MAX_REQUEST_BYTES` | `1048576` | Request body limit |
| `MAX_CONCURRENT_INFERENCE` | `4` | Inference concurrency bound |
| `INFERENCE_TIMEOUT_SECONDS` | `2.0` | Per-prediction timeout |

Settings are read from environment variables or a local `.env` file. `.env` is git-ignored; `.env.example` contains placeholders only.

## Model and data

- The public code includes the training, evaluation, feature, and serving pipeline.
- The trained artifact and raw datasets are intentionally excluded from Git.
- The reported v6 model was trained on the project's v5 URL-only dataset. The public UCI PhiUSIIL Phishing URL dataset was used for label-mapping audit, not as the v5 training source.
- Reproducing the exact reported model requires the original authorized v5 training snapshot and pipeline inputs. Those are not distributed here.
- Dataset metrics are not real-world performance. The Performance page shows held-out and sanity-set measurements with caveats; treat them as project evidence, not a guarantee.

## Project structure

```text
src/phishing_url_detector/   features, model artifact, API, database, LLM adapter
src/phishing_url_detector/templates/   Jinja2 UI
tests/                       unit, integration, and security tests
configs/                     training configuration and constraints
scripts/                     dataset and evaluation helpers
data/raw, data/processed/    local datasets (git-ignored except .gitkeep)
models/                      local model artifacts and SQLite (git-ignored except .gitkeep)
docs/                        UI screenshots and measurement JSON
```

## Documentation

Internal planning notes, architecture decision records, and the operations runbook
are kept outside this public repository.

## What I learned

- **Separating decision from explanation.** The classifier makes the call and the LLM
  only phrases it. Keeping that boundary strict made the system easier to test, audit
  and defend — and kept a generative model out of the security decision.
- **Privacy is an architecture choice, not a setting.** Never fetching the URL, and
  storing every query value as `REDACTED`, shaped the feature set, the database schema
  and the LLM contract from the first commit.
- **Caveats belong in the product.** Score bands, the methodology page and the
  performance page carry their own limitations, so a result reads as evidence rather
  than a guarantee.
- **Reproducibility is infrastructure.** Hash-pinned lockfiles and a CI suite that
  mirrors the local commands kept a fast-moving ML project installable months later.

## Ideas for improvement

- Calibrate the scores (Platt or isotonic) and publish calibration curves with
  confidence intervals, not just a single threshold.
- Add per-feature attributions (SHAP) next to the LLM explanation, so the numeric
  reasoning is visible without asking a model to narrate it.
- Offer optional DNS/TLS metadata behind an explicit opt-in — still without fetching
  the page body.
- Ship a container image with a small licensed demo dataset for a one-command review.

## Limitations and responsible use

- **Lexical features only.** LinkSentry cannot inspect page content, JavaScript, redirects, certificates, or live reputation. A legitimate-looking URL can still be malicious.
- **No URL fetching.** This is a privacy and safety property, not a complete security analysis.
- **Scores are not calibrated probabilities.** The model score is a decision signal, not a real-world probability.
- **Dataset metrics are not real-world accuracy.** The sanity set and held-out test partition are project measurements with known limitations.
- **The LLM is explanatory.** It can be wrong or generic; it does not change the classifier's decision.
- **Educational use.** This is a decision-support project, not a security product and not a guarantee that a URL is safe. Do not use it as the only check before visiting a link.

## Attribution

- **Code foundation:** [Arjunren/PhishingURLDetector](https://github.com/Arjunren/PhishingURLDetector), MIT, commit `d7ebacc`. The original `LICENSE` is preserved at the repository root.
- **Skills:** [anthropics/skills](https://github.com/anthropics/skills), commit `e4bb5d9`, Apache-2.0. The `frontend-design` and `webapp-testing` skills under `.opencode/skills/` keep their upstream `LICENSE.txt`.
- **Audit dataset:** PhiUSIIL Phishing URL (Website), UCI Machine Learning Repository ID 967, CC BY 4.0 — Prasad & Chandra (2024), https://doi.org/10.1016/j.cose.2023.103545. Used only for label-mapping audit; it is not the source of the reported training results.
- **Training data (not distributed):** Tranco top-1M (mixed provider licences), OpenPhish (research use, attribution required), PhishTank (community feed terms), and MitchellKrogza Phishing.Database (MIT).
- **Optional LLM:** Google Gemini API free tier, used only to phrase explanations from structured features; it never receives the full URL.

## License

MIT. See [`LICENSE`](LICENSE).
