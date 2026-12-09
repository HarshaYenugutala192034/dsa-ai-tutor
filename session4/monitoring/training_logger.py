import csv
from datetime import datetime

from monitoring_config import METRICS_FILE

def log_metrics(epoch, train_loss, validation_loss=None, learning_rate=None):
    METRICS_FILE.parent.mkdir(parents=True, exist_ok=True)

    file_exists = METRICS_FILE.exists()

    with METRICS_FILE.open("a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        if not file_exists:
            writer.writerow([
                "timestamp",
                "epoch",
                "train_loss",
                "validation_loss",
                "learning_rate",
            ])

        writer.writerow([
            datetime.now().isoformat(timespec="seconds"),
            epoch,
            train_loss,
            validation_loss,
            learning_rate,
        ])

    print(f"Training metrics saved: {METRICS_FILE}")
