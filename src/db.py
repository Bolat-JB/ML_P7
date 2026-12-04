import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import Engine, create_engine, text
from sqlalchemy.exc import OperationalError

from src.config import settings
from train import CATEGORICAL_FEATURES, FEATURE_COLUMNS, NUMERIC_FEATURES, load_data

logger = logging.getLogger(__name__)

CREATE_INPUT_DATA_TABLE_SQL = text(
    """
    CREATE TABLE IF NOT EXISTS input_data (
        id SERIAL PRIMARY KEY,
        age INTEGER NOT NULL,
        workclass TEXT,
        education TEXT NOT NULL,
        marital_status TEXT NOT NULL,
        occupation TEXT,
        relationship TEXT NOT NULL,
        race TEXT NOT NULL,
        sex TEXT NOT NULL,
        capital_gain INTEGER NOT NULL DEFAULT 0,
        capital_loss INTEGER NOT NULL DEFAULT 0,
        hours_per_week INTEGER NOT NULL,
        native_country TEXT
    );
    """
)

CREATE_PREDICTIONS_TABLE_SQL = text(
    """
    CREATE TABLE IF NOT EXISTS predictions (
        id INTEGER PRIMARY KEY REFERENCES input_data(id) ON DELETE CASCADE,
        prediction INTEGER NOT NULL,
        income_class TEXT NOT NULL,
        probability_over_50k DOUBLE PRECISION NOT NULL,
        prediction_timestamp TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
    );
    """
)


def _normalize_database_url(database_url: str) -> str:
    """Ensure bare postgresql:// URLs explicitly use the installed psycopg driver."""
    if database_url.startswith("postgres://"):
        return "postgresql+psycopg://" + database_url[len("postgres://") :]
    if database_url.startswith("postgresql://"):
        return "postgresql+psycopg://" + database_url[len("postgresql://") :]
    return database_url


def get_engine(database_url: str | None = None) -> Engine:
    """Create a SQLAlchemy engine with connection liveness checks."""
    resolved_url = _normalize_database_url(database_url or settings.database_url)
    return create_engine(resolved_url, pool_pre_ping=True)


def wait_for_db(
    engine: Engine, max_retries: int = 30, delay_seconds: float = 2.0
) -> None:
    """Wait until the PostgreSQL server accepts connections."""
    for attempt in range(1, max_retries + 1):
        try:
            with engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            return
        except OperationalError as exc:
            if attempt == max_retries:
                raise RuntimeError(
                    f"Database did not become ready after {max_retries} attempts."
                ) from exc
            logger.info(
                "Waiting for database (%d/%d): %s", attempt, max_retries, exc
            )
            time.sleep(delay_seconds)


def create_tables(engine: Engine) -> None:
    """Create required pipeline tables if they do not exist."""
    with engine.begin() as conn:
        conn.execute(CREATE_INPUT_DATA_TABLE_SQL)
        conn.execute(CREATE_PREDICTIONS_TABLE_SQL)
    logger.info("Verified database tables 'input_data' and 'predictions'.")


def _prepare_seed_dataframe(seed_path: Path, seed_rows: int) -> pd.DataFrame:
    """Load initial input records from local CSV or fall back to OpenML."""
    if seed_path.exists():
        logger.info("Loading seed dataset from %s", seed_path)
        df = pd.read_csv(seed_path, keep_default_na=True)
        df.columns = df.columns.str.replace("-", "_", regex=False)
        df = df[FEATURE_COLUMNS].copy()
    else:
        logger.info(
            "Seed CSV not found at %s; fetching Adult dataset from OpenML.",
            seed_path,
        )
        df, _ = load_data()
        df = df[FEATURE_COLUMNS].copy()

    if seed_rows > 0:
        df = df.head(seed_rows).copy()

    for col in NUMERIC_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)

    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].astype("object").replace({"?": np.nan, "": np.nan})
        df[col] = df[col].where(pd.notna(df[col]), None)

    return df


def seed_input_data_if_empty(
    engine: Engine,
    seed_path: Path | None = None,
    seed_rows: int | None = None,
) -> int:
    """Populate input_data automatically when the table has no rows."""
    target_path = seed_path or settings.seed_data_path
    target_rows = settings.seed_rows if seed_rows is None else seed_rows

    with engine.connect() as conn:
        existing_count = conn.execute(
            text("SELECT COUNT(*) FROM input_data")
        ).scalar_one()

    if existing_count > 0:
        logger.info(
            "Table 'input_data' already has %d rows; skipping seed.",
            existing_count,
        )
        return 0

    seed_df = _prepare_seed_dataframe(target_path, target_rows)
    if seed_df.empty:
        logger.warning("Seed dataset is empty; no rows inserted into 'input_data'.")
        return 0

    seed_df.to_sql(
        "input_data",
        con=engine,
        if_exists="append",
        index=False,
        method="multi",
        chunksize=500,
    )
    inserted = len(seed_df)
    logger.info("Automatically seeded %d rows into 'input_data'.", inserted)
    return inserted


def init_database(engine: Engine | None = None) -> Engine:
    """Ensure DB connectivity, schema creation, and initial data seeding."""
    db_engine = engine or get_engine()
    wait_for_db(db_engine)
    create_tables(db_engine)
    seed_input_data_if_empty(db_engine)
    return db_engine
