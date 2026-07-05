import json
import csv
from datetime import datetime
from pathlib import Path


class TrainingLogger:
    def __init__(self, log_dir: str, experiment_name: str):
        self.log_dir = Path(log_dir) / experiment_name
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.experiment_name = experiment_name
        self.start_time = datetime.now().isoformat()

    def log_config(self, config: dict):
        with open(self.log_dir / "config.json", "w") as f:
            json.dump(config, f, indent=2, ensure_ascii=False)

    def log_epoch(self, model_name: str, epoch: int, total_epochs: int,
                  train_loss: float, val_loss: float):
        csv_path = self.log_dir / f"{model_name}_training.csv"
        write_header = not csv_path.exists()

        with open(csv_path, "a", newline="") as f:
            writer = csv.writer(f)
            if write_header:
                writer.writerow(["epoch", "train_loss", "val_loss"])
            writer.writerow([epoch + 1, f"{train_loss:.6f}", f"{val_loss:.6f}"])

        print(f"  Epoch [{epoch + 1}/{total_epochs}] "
              f"train_loss: {train_loss:.4f}, val_loss: {val_loss:.4f}")

    def log_metrics(self, model_name: str, metrics: dict):
        metrics_path = self.log_dir / f"{model_name}_metrics.json"
        metrics["timestamp"] = datetime.now().isoformat()
        with open(metrics_path, "w") as f:
            json.dump(metrics, f, indent=2)
        print(f"  Метрики сохранены: {metrics_path}")

    def log_comparison(self, all_metrics: dict):
        csv_path = self.log_dir / "comparison.csv"
        if not all_metrics:
            return

        fieldnames = ["model"] + list(next(iter(all_metrics.values())).keys())
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for model_name, metrics in all_metrics.items():
                row = {"model": model_name, **metrics}
                writer.writerow(row)
        print(f"  Сравнительная таблица: {csv_path}")
