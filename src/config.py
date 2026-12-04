import os
from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    """Runtime settings loaded from environment variables with safe defaults."""

    database_url: str = os.getenv(
        "DATABASE_URL",
        "postgresql://mluser:mlpassword@localhost:5432/batch_ml",
    )
    model_path: Path = Path(os.getenv("MODEL_PATH", str(BASE_DIR / "model.joblib")))
    seed_data_path: Path = Path(
        os.getenv("SEED_DATA_PATH", str(BASE_DIR / "data" / "seed_input.csv"))
    )
    seed_rows: int = int(os.getenv("SEED_ROWS", "200"))
    schedule_interval_minutes: float = float(
        os.getenv("SCHEDULE_INTERVAL_MINUTES", "5")
    )
    batch_mode: str = os.getenv("BATCH_MODE", "upsert").strip().lower()
    log_level: str = os.getenv("LOG_LEVEL", "INFO").strip().upper()


settings = Settings()
