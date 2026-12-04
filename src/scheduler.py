import logging
import signal
from datetime import datetime, timezone

from apscheduler.events import EVENT_JOB_ERROR
from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.interval import IntervalTrigger

from src.batch_predict import configure_logging, run_batch_prediction
from src.config import settings
from src.db import init_database
from train import ensure_model

logger = logging.getLogger(__name__)


def _handle_job_error(event) -> None:
    logger.error(
        "Scheduled batch prediction job failed: %s",
        event.exception,
        exc_info=event.traceback,
    )


def main() -> None:
    configure_logging()
    logger.info(
        "Starting Batch Prediction Scheduler (interval=%s min, mode=%s)",
        settings.schedule_interval_minutes,
        settings.batch_mode,
    )

    # Ensure database schema, initial seed records, and trained model exist at startup.
    init_database()
    ensure_model(settings.model_path)

    scheduler = BlockingScheduler(timezone="UTC")
    scheduler.add_listener(_handle_job_error, EVENT_JOB_ERROR)

    scheduler.add_job(
        func=run_batch_prediction,
        trigger=IntervalTrigger(minutes=settings.schedule_interval_minutes),
        id="adult_income_batch_prediction",
        name="Adult Census Income Batch Prediction",
        next_run_time=datetime.now(timezone.utc),
        max_instances=1,
        coalesce=True,
    )

    def _shutdown(signum, _frame) -> None:
        logger.info("Received signal %s; shutting down scheduler.", signum)
        scheduler.shutdown(wait=False)

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        logger.info("Scheduler stopped.")


if __name__ == "__main__":
    main()
