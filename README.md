# AI Dataset Negotiator

AI Dataset Negotiator searches public dataset repositories for machine-learning projects, enriches provider records with official metadata, excludes records that fail strict verification, and ranks the remaining datasets with a transparent weighted score. It does not create sample records or inspect dataset contents during recommendations.

## Architecture

```text
React + TypeScript + Vite + responsive dashboard styling
         │ HTTP / JSON
FastAPI routes and Pydantic models
         ├── Hugging Face Hub + datasets-server metadata
         ├── Kaggle official API (backend credentials)
         ├── OpenML v1 JSON API (descriptions, features, qualities, tasks)
         └── UCI current API (dataset detail and variable metadata)
         ├── eligibility validation → diagnostics for rejected records
         ├── verified-result cache (five-minute process-local TTL)
         └── SQLite search history
```

## Providers

- **Hugging Face**: uses the Hub dataset API and datasets-server `info`, `size`, and `splits` endpoints. Card and viewer metadata are used only when present.
- **Kaggle**: calls the official dataset list/detail APIs with HTTP Basic authentication on the backend. Configure `KAGGLE_USERNAME` and `KAGGLE_KEY`; without them, Kaggle reports `credentials required` and other sources continue.
- **OpenML**: uses the v1 JSON dataset list, detail, feature, quality, and task endpoints. Features, target and dimensions are derived from those responses.
- **UCI**: uses the current `/api/datasets/list` and `/api/dataset` endpoints and variable roles from the detail response.

Provider errors are isolated. Search status distinguishes a successful API request from missing credentials or an unavailable provider. The status endpoint describes configuration only; it does not claim that a provider is reachable before a search.

## Metadata eligibility

Only records verified with a non-empty dataset name and description, a provider-hosted HTTPS page, a license, format, positive row count, feature names whose count agrees with the schema, target information (or an explicit provider-verified unsupervised task), and task/category metadata can reach recommendation or comparison responses. Provider adapters enrich records before validation. Rejection reasons and counts are written to backend logs, not exposed as recommendation cards. Missing optional fields such as byte size or direct download are omitted from comparison cells rather than replaced with invented values.

## Recommendation score

Each factor is scored from 0 to 100 and multiplied independently. The six weighted contributions sum to the final score:

| Factor | Weight |
| --- | ---: |
| Task relevance | 25% |
| Semantic similarity | 20% |
| Feature compatibility | 20% |
| Metadata quality | 15% |
| Domain relevance | 10% |
| Dataset usability and availability | 10% |

Semantic similarity attempts to use `sentence-transformers/all-MiniLM-L6-v2` when the `sentence-transformers` package and model are available locally. When it cannot load or infer, a deterministic word-and-bigram Jaccard fallback is used and the fallback is logged. Feature compatibility is the fraction of explicitly requested feature names found in the verified feature schema; without an explicit requested list, it reflects verified schema size. Usability considers reported format, official direct-download support, configured Kaggle access, and reported large size. All six raw factor values and weighted contributions are returned by the API and displayed in the dashboard.

## API

Run the API locally and open `/docs` for the generated OpenAPI schema.

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/health` | Health check |
| GET | `/api/providers/status` | Provider configuration and credential status |
| POST | `/api/task/understand` | Extract task, domain, and requested features |
| POST | `/api/datasets/search` | Search and score verified provider records |
| POST | `/api/datasets/recommend` | Alias for dataset search |
| GET | `/api/datasets/{dataset_id}` | Retrieve a provider record if it passes eligibility |
| POST | `/api/datasets/compare` | Validate and compare one to five eligible records |
| GET/POST | `/api/datasets/{dataset_id}/download` | Stream a supported official download |
| GET | `/api/search/history` | Read recent local search history |

Downloads are HTTPS-only, host-allowlisted, redirect-limited, timeout-bounded, and capped at 100 MiB by default. Set `MAX_DOWNLOAD_BYTES` to configure the cap. Kaggle authentication stays server-side. If a provider does not expose a direct file URL, the frontend links to the official dataset page. A size-limit or provider error is returned as an API error.

## Setup

Requirements: Python 3.11+ and Node.js 20+.

```sh
python -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt
cp .env.example .env
npm ci
```

Set Kaggle credentials in `.env` only if Kaggle search/download is needed. `.env` is ignored by Git. `FRONTEND_ORIGIN` restricts CORS, `VITE_API_URL` sets the frontend's API origin, and `SEARCH_HISTORY_DB` sets the SQLite history database path.

Start the backend from the repository root:

```sh
uvicorn app.main:app --app-dir backend --reload --port 8000
```

In another terminal:

```sh
npm run dev
```

## Tests and builds

```sh
pytest -q backend/tests
npm run typecheck
npm run build
```

Provider tests use mocked responses. Live provider connectivity could not be verified in the current development environment when DNS lookup failed; this README does not claim those live requests succeeded.

## Common issues

- **Kaggle reports credentials required**: add valid `KAGGLE_USERNAME` and `KAGGLE_KEY` values to the backend `.env`, then restart the backend.
- **No recommendations**: strict metadata checks deliberately reject incomplete records. Try another repository or a broader description; rejected metadata is recorded in backend logs.
- **Provider unavailable**: check DNS/network connectivity, then rerun the search. Other provider results are still returned.
- **CORS error**: set `FRONTEND_ORIGIN` to the exact Vite origin and restart FastAPI.
- **Download rejected**: only official allowlisted HTTPS provider hosts, supported redirect hosts, and files within the configured cap are accepted.
- **Slow first semantic score**: if a local sentence-transformers model is not installed/cached, the service uses its lexical fallback instead.
- **Styling stack**: the existing dashboard uses responsive project CSS rather than Tailwind utility classes.

## Screenshots

No product screenshots are committed yet.
