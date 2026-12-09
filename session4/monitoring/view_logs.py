import csv

from monitoring_config import METRICS_FILE

def show_metrics():
    if not METRICS_FILE.exists():
        print("No training metrics found yet.")
        print(f"Expected file: {METRICS_FILE}")
        return

    with METRICS_FILE.open("r", newline="", encoding="utf-8") as file:
        rows = list(csv.reader(file))

    for row in rows:
        print(" | ".join(row))

if __name__ == "__main__":
    show_metrics()
