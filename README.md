# Backend API

FastAPI inference API for the supplied six-model bundle.

## Run locally

```bash
python -m venv .venv
# Activate the environment, then:
pip install -r requirements.txt
uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

## Endpoints

- `GET /health`
- `GET /stocks`
- `GET /model-info`
- `GET /history?ticker=RELIANCE.NS&limit=180`
- `POST /predict`

The model bundle and metadata are loaded from `models/` and `config/`. The 66 market/technical features are calculated from daily Yahoo Finance history beginning in 2015; all nine index features are joined by trading date. Industry dummies and exact per-estimator input order are reconstructed from the saved metadata.

## Production

Deploy this folder as the root of a private Render Web Service. Keep `models/model_bundle.joblib` private. Set `CORS_ORIGINS` to the exact GitHub Pages site origin.

See the project root `README.md` for the full setup instructions.
