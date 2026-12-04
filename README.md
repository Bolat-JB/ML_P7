# Adult Census Income Batch Prediction Pipeline (Docker Compose + PostgreSQL)

Automated batch prediction pipeline for **Practical Task 7**, built on top of the trained **Adult Census Income** `scikit-learn` pipeline from Practice 6.

Running `docker compose up -d --build` automatically starts PostgreSQL, creates the `input_data` and `predictions` tables if they do not exist, populates `input_data` if it is empty, executes an initial batch prediction immediately, and schedules recurring batch predictions every 5 minutes.

## Project Structure

```text
ML_P7/
├── docker-compose.yml       # PostgreSQL + Batch Predictor service definitions
├── Dockerfile               # Python 3.12 container for the batch pipeline
├── requirements.txt         # Pinned ML dependencies + SQLAlchemy, psycopg, APScheduler
├── .env.example             # Optional environment variable overrides
├── model.joblib             # Pre-trained sklearn pipeline (reused from Practice 6)
├── train.py                 # Model training script (auto-runs if model.joblib is missing)
├── data/
│   └── seed_input.csv       # Sample Adult Census records for automatic DB seeding
├── src/
│   ├── config.py            # Environment-driven configuration
│   ├── db.py                # DB readiness wait, table creation, and auto-seeding
│   ├── batch_predict.py     # Connects to DB, reads input_data, predicts, writes predictions
│   └── scheduler.py         # APScheduler runner executing batch predictions periodically
└── README.md
```

## Database Schema

Tables are created automatically via `CREATE TABLE IF NOT EXISTS`:

1. **`input_data`**
   - `id` (`SERIAL PRIMARY KEY`)
   - 12 Adult Census features (`age`, `workclass`, `education`, `marital_status`, `occupation`, `relationship`, `race`, `sex`, `capital_gain`, `capital_loss`, `hours_per_week`, `native_country`)

2. **`predictions`**
   - `id` (`INTEGER PRIMARY KEY REFERENCES input_data(id) ON DELETE CASCADE`)
   - `prediction` (`INTEGER`: `0` for `<=50K`, `1` for `>50K`)
   - `income_class` (`TEXT`: `'<=50K'` or `'>50K'`)
   - `probability_over_50k` (`DOUBLE PRECISION`)
   - `prediction_timestamp` (`TIMESTAMPTZ`)

## Quick Start with Docker Compose

From inside `ML_P7/`:

```bash
docker compose up -d --build
```

Check pipeline logs:

```bash
docker compose logs -f batch-predictor
```

Stop containers (append `-v` to wipe the Postgres volume and test fresh auto-seeding):

```bash
docker compose down
```

## Verification Queries

Inspect the generated tables and predictions directly in PostgreSQL:

```bash
docker compose exec postgres psql -U mluser -d batch_ml -c "SELECT COUNT(*) AS input_count FROM input_data;"
docker compose exec postgres psql -U mluser -d batch_ml -c "SELECT COUNT(*) AS prediction_count, MAX(prediction_timestamp) AS last_run FROM predictions;"
docker compose exec postgres psql -U mluser -d batch_ml -c "SELECT i.id, i.age, i.education, i.occupation, p.prediction, p.income_class, p.probability_over_50k, p.prediction_timestamp FROM input_data i JOIN predictions p ON p.id = i.id ORDER BY i.id LIMIT 10;"
```

Test adding a new row to `input_data` (the next scheduled run—or a manual one-off run—will predict it automatically):

```bash
docker compose exec postgres psql -U mluser -d batch_ml -c "INSERT INTO input_data (age, workclass, education, marital_status, occupation, relationship, race, sex, capital_gain, capital_loss, hours_per_week, native_country) VALUES (39, 'Private', 'Bachelors', 'Married-civ-spouse', 'Exec-managerial', 'Husband', 'White', 'Male', 5178, 0, 45, 'United-States');"
docker compose exec batch-predictor python -m src.batch_predict
```

## Configuration

All settings have working defaults in `docker-compose.yml` (no `.env` file required):

| Variable | Default | Description |
| --- | --- | --- |
| `POSTGRES_USER` | `mluser` | PostgreSQL username |
| `POSTGRES_PASSWORD` | `mlpassword` | PostgreSQL password |
| `POSTGRES_DB` | `batch_ml` | PostgreSQL database name |
| `POSTGRES_PORT` | `5432` | Exposed host PostgreSQL port |
| `SCHEDULE_INTERVAL_MINUTES` | `5` | Interval between scheduled batch prediction runs |
| `BATCH_MODE` | `upsert` | `upsert` refreshes all rows every run; `incremental` predicts only unpredicted rows |
| `SEED_ROWS` | `200` | Number of rows loaded automatically if `input_data` is empty |
| `LOG_LEVEL` | `INFO` | Python logging level |
