# LinkSentry AI

University project: a web application that estimates whether a URL string resembles known phishing URLs, using our own trained classifier, and explains the result with a generative-AI component.

**Status:** Phase 8 is complete. The HP app and local daily SQLite backups are deployed and verified; production uses `LLM_PROVIDER=none`. The owner now wants a simple browser URL for others, without Tailscale client setup or off-site encrypted backups. The no-domain demo option is a Cloudflare Quick Tunnel with email OTP allowlisting; it is not configured, and its random URL rotates when the process stops or the HP reboots. Keep unrestricted public access disabled because the UI exposes shared history. The next step is the sanitized public GitHub release. See `docs/04-progress-report.md`, `docs/06-runbook.md` §12.8, and `docs/11-public-release-checklist.md`.

## What it does

1. Accept one URL as text and extract lexical features only (never fetch it).
2. Classify it with a model trained by this project on dataset v5 (URL-only records; UCI is audited for mapping, not used as the training source).
3. Map the score to a cautious band (Likely legitimate / Suspicious / Likely phishing).
4. Ask an LLM to explain the structured result using features only — never the full URL.
5. Persist scans, predictions, explanations, and model metadata in SQLite.
6. Show history, dashboard, model-performance, and methodology pages.

The classifier is the decision source. The LLM explains; it never overrides. Dataset scores are not real-world performance.

## Stack

Python 3.13.5 · FastAPI + Jinja2 · scikit-learn · pandas/NumPy · SQLite + aiosqlite · google-genai · pytest · uvicorn + systemd + Nginx on the HP.

## Setup (MSI / WSL2)

```bash
~/.local/bin/uv venv --seed --python 3.13.5 .venv
.venv/bin/pip install --require-hashes --no-deps --no-build-isolation -r build-requirements.txt
.venv/bin/pip install --require-hashes --no-deps -r requirements.lock
.venv/bin/pip install --no-deps --no-build-isolation -e .
.venv/bin/pip check
.venv/bin/pytest -q
```

### Model and dataset needed to run

The model artifact and raw URL datasets are intentionally excluded from Git. A
fresh clone therefore needs a compatible model before the web app can start.
The reported v6 metrics describe the project's v5 training dataset; they do not
apply to a model retrained on different data.

To train a local model from a dataset you are licensed to use, provide a CSV
with `URL` and `label` columns. Labels must follow the audited UCI convention:
`1 = legitimate`, `0 = phishing`. The trainer converts this to the project's
internal mapping and writes the selected artifact under `models/`:

```bash
mkdir -p data/raw models
.venv/bin/phishing-url-detector train \
  --dataset data/raw/your-authorized-dataset.csv \
  --model models/local-model.json
```

Use the artifact path printed by the training command when starting the app:

```bash
MODEL_PATH=models/local-model.json make serve
```

The trainer may choose JSON Logistic Regression or joblib Random Forest and
adjust the output suffix accordingly; set `MODEL_PATH` to the exact path it
prints. The audited UCI PhiUSIIL CSV is documented in `docs/01-data-audit.md`,
but UCI was not the source of the reported v6 training results. Reproducing
those exact results requires the original authorized v5 training snapshot and
pipeline inputs, which are not distributed in this repository.

Run the service (the app is created by a uvicorn factory, so no model is loaded at
import time):

```bash
make serve
# or
.venv/bin/python -m uvicorn --factory phishing_url_detector.api:create_app --host 127.0.0.1 --port 8000
```

Dependencies are pinned in `requirements.lock` (versions + hashes). Regenerate only
with a documented reason, keeping the pins in `configs/constraints.txt` so the
trained artifact's scikit-learn version does not drift:

```bash
~/.local/bin/uv pip compile pyproject.toml --extra dev --python-version 3.13 \
  --generate-hashes -c configs/constraints.txt -o requirements.lock
```

## Configuration

Settings are read from environment variables or `.env` (git-ignored). Start from
`.env.example`. Important values:

| Variable | Default | Notes |
|---|---|---|
| `MODEL_PATH` | `models/model.joblib` | RF v6 artifact (zlib-3 compressed); v5 is `models/model_v5.joblib` |
| `DATABASE_PATH` | `models/predictions.db` | Local SQLite file |
| `API_KEY` | empty | Required to be at least 24 characters when `APP_ENV=production` |
| `LLM_PROVIDER` | `none` | `none`, `mock`, or `gemini` |
| `GEMINI_API_KEY` | empty | Server-side only; never commit |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Confirm the current free-tier model in AI Studio |
| `LLM_TIMEOUT_SECONDS` | `10` | Per-request explanation timeout |
| `LLM_MAX_CONCURRENT` | `2` | Concurrent explanation bound |

The LLM receives structured features, verdict, score, band, model version, and at
most the registrable domain — never the full URL, path, or query. See
`docs/03-llm-integration.md`.

## Documents

- `LINKSENTRY_AI_PROJECT_PLAN.md` — reviewed specification and decisions.
- `docs/00-baseline-report.md` — Phase 1 evidence and open blockers.
- `docs/01-data-audit.md` — UCI dataset audit.
- `docs/02-model-baseline.md` — baseline model and gate evidence.
- `docs/03-llm-integration.md` — LLM boundary, configuration, and verification.
- `docs/04-progress-report.md` — full project progress report and remaining work.
- `docs/05-architecture.md` — components, request flows, trust boundaries, deployment topology.
- `docs/06-runbook.md` — start/stop, health checks, backup/restore, rollback, provider operations.
- `docs/07-demo-script.md` — repeatable demo sequence with honest failure fallbacks.
- `docs/09-presentation-package.md` — attribution, evaluation, screenshots, demo sequence, limitations.
- `docs/10-build-report.md` — chronological account of design, data, model, application, security, and deployment work.
- `docs/11-public-release-checklist.md` — sanitized-source scope and the remaining release/access/backup gates.
- `presentation/LinkSentry_AI_Build_Report_DRAFT.pptx` — editable 15-slide project presentation draft with reviewed desktop/mobile captures; owner review remains before final presentation use.
- `docs/adr/` — architecture decision records (D1–D6, dataset redesign, v6, trend chart).
- `THIRD_PARTY.md` — attribution and licences.

## Attribution

The initial code foundation is [Arjunren/PhishingURLDetector](https://github.com/Arjunren/PhishingURLDetector) (MIT, commit `d7ebacc`). Our changes are documented as the project develops. Dataset: PhiUSIIL Phishing URL (Website), UCI ML Repository ID 967, CC BY 4.0 — Prasad & Chandra (2024).

This is an educational decision-support tool, not a security product and not a guarantee that a URL is safe.
