from pathlib import Path

MONITORING_DIR = Path(__file__).resolve().parent
LOG_DIR = MONITORING_DIR / "logs"
METRICS_FILE = LOG_DIR / "training_metrics.csv"

LOG_DIR.mkdir(parents=True, exist_ok=True)
