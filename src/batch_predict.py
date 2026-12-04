import logging
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sqlalchemy import Engine, text

from src.config import settings
from src.db import get_engine, init_database
from train import CATEGORICAL_FEATURES, FEATURE_COLUMNS, NUMERIC_FEATURES, ensure_model

logger = logging.getLogger(__name__)

FEATURE_SELECT_SQL = ", ".join(FEATURE_COLUMNS)

UPSERT_PREDICTION_SQL = text(
    """
    INSERT INTO predictions (
        id,
        prediction,
        income_class,
        probability_over_50k,
        prediction_timestamp
    )
    VALUES (
        :id,
        :prediction,
        :income_class,
        :probability_over_50k,
        :prediction_timestamp
    )
    ON CONFLICT (id) DO UPDATE SET
        prediction = EXCLUDED.prediction,
        income_class = EXCLUDED.income_class,
        probability_over_50k = EXCLUDED.probability_over_50k,
        prediction_timestamp = EXCLUDED.prediction_timestamp;
    """
)


def load_trained_model(model_path: Path | None = None):
    """Load the serialized scikit-learn pipeline, training it if absent."""
    resolved_path = ensure_model(model_path or settings.model_path)
    return joblib.load(resolved_path)


def fetch_input_data(engine: Engine, mode: str) -> pd.DataFrame:
    """Read input rows from PostgreSQL according to the selected batch mode."""
    if mode == "upsert":
        query = f"SELECT id, {FEATURE_SELECT_SQL} FROM input_data ORDER BY id;"
    elif mode == "incremental":
        aliased_cols = ", ".join(f"i.{col}" for col in FEATURE_COLUMNS)
        query = (
            f"SELECT i.id, {aliased_cols} "
            "FROM input_data i "
            "LEFT JOIN predictions p ON p.id = i.id "
            "WHERE p.id IS NULL "
            "ORDER BY i.id;"
        )
    else:
        raise ValueError(
            f"Unsupported BATCH_MODE='{mode}'. Expected 'upsert' or 'incremental'."
        )

    with engine.connect() as conn:
        return pd.read_sql_query(text(query), conn)


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize input feature DataFrame to match training pipeline expectations."""
    features = df[FEATURE_COLUMNS].copy()
    for col in NUMERIC_FEATURES:
        features[col] = pd.to_numeric(features[col], errors="coerce")
    for col in CATEGORICAL_FEATURES:
        features[col] = features[col].astype("object").replace({"?": np.nan, "": np.nan})
        features[col] = features[col].where(pd.notna(features[col]), np.nan)
    return features


def write_predictions(
    engine: Engine,
    ids: list[int],
    preds: np.ndarray,
    probs: np.ndarray,
    prediction_timestamp: datetime,
) -> int:
    """Persist batch predictions back into the predictions table."""
    records = [
        {
            "id": int(row_id),
            "prediction": int(pred),
            "income_class": ">50K" if int(pred) == 1 else "<=50K",
            "probability_over_50k": round(float(prob), 4),
            "prediction_timestamp": prediction_timestamp,
        }
        for row_id, pred, prob in zip(ids, preds, probs)
    ]

    with engine.begin() as conn:
        conn.execute(UPSERT_PREDICTION_SQL, records)
    return len(records)


def run_batch_prediction(
    ensure_setup: bool = True, mode: str | None = None
) -> int:
    """Execute one full batch prediction run from DB input to DB predictions."""
    start = time.perf_counter()
    active_mode = (mode or settings.batch_mode).strip().lower()

    engine = get_engine()
    if ensure_setup:
        init_database(engine)

    input_df = fetch_input_data(engine, active_mode)
    if input_df.empty:
        logger.info(
            "Batch run (%s mode): 0 rows pending prediction.", active_mode
        )
        return 0

    model = load_trained_model()
    features_df = prepare_features(input_df)
    preds = model.predict(features_df)
    probs = model.predict_proba(features_df)[:, 1]

    prediction_timestamp = datetime.now(timezone.utc)
    written = write_predictions(
        engine=engine,
        ids=input_df["id"].tolist(),
        preds=preds,
        probs=probs,
        prediction_timestamp=prediction_timestamp,
    )

    over_50k = int(np.sum(preds == 1))
    under_or_eq_50k = written - over_50k
    elapsed = time.perf_counter() - start
    logger.info(
        "Batch run (%s mode) completed in %.2fs: processed=%d (>50K=%d, <=50K=%d) at %s",
        active_mode,
        elapsed,
        written,
        over_50k,
        under_or_eq_50k,
        prediction_timestamp.isoformat(),
    )
    return written


def configure_logging() -> None:
    logging.basicConfig(
        level=getattr(logging, settings.log_level, logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


if __name__ == "__main__":
    configure_logging()
    run_batch_prediction()
