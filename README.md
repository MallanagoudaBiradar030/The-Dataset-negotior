# AI Dataset Negotiator

Find, score, and compare machine-learning datasets using a natural-language description of your project. The application searches exactly three public repositories: Hugging Face, OpenML, and the UCI Machine Learning Repository. Provider failures are isolated so one unavailable API does not stop the other searches.

## Project layout

```text
backend/app/
  api/routes.py
  models/schemas.py
  providers/{huggingface,openml,uci}.py
  services/{compatibility,comparison,dataset_search,download,filtering,
            quality_analysis,recommendation,task_understanding}.py
  main.py
backend/tests/
src/{App.tsx,main.tsx,style.css,types.ts}
```

## Install

Use Python 3.11+ and Node.js 20+.

```sh
python -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt
cp .env.example .env
npm ci
```

All three repository searches use public APIs and do not require Kaggle credentials or API keys. `FRONTEND_ORIGIN` controls the permitted browser origin. `VITE_API_URL` sets the frontend API origin; the default is `http://localhost:8765`.

## Run

From the repository root, start the backend:

```sh
uvicorn app.main:app --app-dir backend --reload --port 8765
```

In a second terminal:

```sh
npm run dev
```

Open the Vite URL shown in the terminal (normally `http://localhost:5173`). The API documentation is at `http://localhost:8765/docs`.

## Providers

- **Hugging Face:** public dataset catalogue and available dataset-card metadata. Feature, target, license, and row details are populated only when exposed by the card metadata.
- **OpenML:** dataset descriptions, feature metadata, target metadata, and dataset qualities.
- **UCI:** dataset descriptions, variables, task information, license, and instance counts where supplied by UCI.

The application does not invent missing repository metadata. Dataset cards show fields only when a provider supplies them. Metadata completeness is a weighted scoring factor rather than a reason to discard every partially documented result. Dataset contents are not downloaded or inspected during recommendations.

## Recommendation scoring

Scores are calculated out of 100 from:
- Task relevance: 30%
- Semantic similarity: 25%
- Feature compatibility: 20%
- Domain relevance: 15%
- Metadata completeness: 10%

Each factor is normalized to 0–100 and its weighted contribution is shown in the UI. Compatibility and metadata quality are displayed separately from the overall score.

## API

- `GET /api/health`
- `POST /api/task/understand`
- `POST /api/datasets/search` and `POST /api/datasets/recommend`
- `POST /api/datasets/compare`
- `GET /api/datasets/{dataset_id}`
- `GET /api/datasets/{dataset_id}/download`
- `POST /api/datasets/{dataset_id}/download`

## Checks

```sh
pytest -q backend/tests
npm run typecheck
npm run build
```
