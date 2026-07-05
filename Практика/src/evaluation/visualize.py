import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib
import numpy as np

matplotlib.use("Agg")
plt.rcParams.update({
    "figure.figsize": (10, 6),
    "figure.dpi": 150,
    "font.size": 11,
    "axes.grid": True,
    "grid.alpha": 0.3,
})

MODELS = ["yolov8", "faster_rcnn", "ssd", "efficientdet", "detr"]
MODEL_LABELS = {
    "yolov8": "YOLOv8",
    "faster_rcnn": "Faster R-CNN",
    "ssd": "SSD",
    "efficientdet": "EfficientDet",
    "detr": "DETR",
}
MODEL_COLORS = {
    "yolov8": "#e74c3c",
    "faster_rcnn": "#3498db",
    "ssd": "#2ecc71",
    "efficientdet": "#f39c12",
    "detr": "#9b59b6",
}

BEST_EXP_IDS = {
    "yolov8": 5,
    "faster_rcnn": 18,
    "ssd": 29,
    "efficientdet": 36,
    "detr": 48,
}


def _load_training_csv(exp_dir: Path, model_name: str) -> dict:
    csv_path = exp_dir / f"{model_name}_training.csv"
    epochs, train_loss, val_loss = [], [], []
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            epochs.append(int(row["epoch"]))
            train_loss.append(float(row["train_loss"]))
            val_loss.append(float(row["val_loss"]))
    return {"epochs": epochs, "train_loss": train_loss, "val_loss": val_loss}


def _load_all_experiments(logs_dir: str) -> list[dict]:
    with open(Path(logs_dir) / "all_experiments.json") as f:
        return json.load(f)


def _find_exp_dir(logs_dir: str, exp_id: int, model_name: str) -> Path:
    for d in Path(logs_dir).iterdir():
        if d.is_dir() and d.name.startswith(f"exp_{exp_id:03d}_{model_name}"):
            return d
    return None


def plot_training_loss(logs_dir: str = "results/logs", output_dir: str = "results/plots"):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for model_name in MODELS:
        exp_dir = _find_exp_dir(logs_dir, BEST_EXP_IDS[model_name], model_name)
        if not exp_dir:
            continue
        data = _load_training_csv(exp_dir, model_name)
        color = MODEL_COLORS[model_name]
        label = MODEL_LABELS[model_name]
        axes[0].plot(data["epochs"], data["train_loss"], color=color, label=label, linewidth=1.5)
        axes[1].plot(data["epochs"], data["val_loss"], color=color, label=label, linewidth=1.5)

    axes[0].set_title("Train Loss")
    axes[0].set_xlabel("Эпоха")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    axes[1].set_title("Validation Loss")
    axes[1].set_xlabel("Эпоха")
    axes[1].set_ylabel("Loss")
    axes[1].legend()

    plt.suptitle("Кривые обучения (лучшие конфигурации)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out / "training_loss.png", bbox_inches="tight")
    plt.close()
    print(f"  Сохранено: {out / 'training_loss.png'}")


def plot_metrics_comparison(logs_dir: str = "results/logs", output_dir: str = "results/plots"):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    experiments = _load_all_experiments(logs_dir)
    best = {e["model"]: e for e in experiments if e["id"] in BEST_EXP_IDS.values()}

    metrics_names = ["mAP50", "mAP50-95", "precision", "recall", "f1"]
    metric_labels = ["mAP@0.5", "mAP@0.5:0.95", "Precision", "Recall", "F1-score"]

    x = np.arange(len(metrics_names))
    width = 0.15

    fig, ax = plt.subplots(figsize=(12, 6))
    for i, model_name in enumerate(MODELS):
        if model_name not in best:
            continue
        values = [best[model_name].get(m, 0) for m in metrics_names]
        bars = ax.bar(x + i * width, values, width,
                      label=MODEL_LABELS[model_name],
                      color=MODEL_COLORS[model_name], alpha=0.85)
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=7)

    ax.set_ylabel("Значение метрики")
    ax.set_title("Сравнение метрик детектирования (лучшие конфигурации)", fontweight="bold")
    ax.set_xticks(x + width * 2)
    ax.set_xticklabels(metric_labels)
    ax.set_ylim(0.5, 1.0)
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(out / "metrics_comparison.png", bbox_inches="tight")
    plt.close()
    print(f"  Сохранено: {out / 'metrics_comparison.png'}")


def plot_lr_sensitivity(logs_dir: str = "results/logs", output_dir: str = "results/plots"):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    experiments = _load_all_experiments(logs_dir)

    fig, ax = plt.subplots(figsize=(10, 6))

    for model_name in MODELS:
        model_exps = [e for e in experiments if e["model"] == model_name]
        lr_map = {}
        for e in model_exps:
            lr = e["lr"]
            if lr not in lr_map:
                lr_map[lr] = []
            lr_map[lr].append(e["mAP50"])

        lrs = sorted(lr_map.keys())
        means = [np.mean(lr_map[lr]) for lr in lrs]
        stds = [np.std(lr_map[lr]) for lr in lrs]

        ax.errorbar(lrs, means, yerr=stds, label=MODEL_LABELS[model_name],
                    color=MODEL_COLORS[model_name], marker="o", linewidth=2,
                    capsize=4, markersize=6)

    ax.set_xscale("log")
    ax.set_xlabel("Learning Rate")
    ax.set_ylabel("mAP@0.5")
    ax.set_title("Зависимость mAP@0.5 от Learning Rate", fontweight="bold")
    ax.legend()
    plt.tight_layout()
    plt.savefig(out / "lr_sensitivity.png", bbox_inches="tight")
    plt.close()
    print(f"  Сохранено: {out / 'lr_sensitivity.png'}")


def plot_optimizer_comparison(logs_dir: str = "results/logs", output_dir: str = "results/plots"):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    experiments = _load_all_experiments(logs_dir)

    fig, ax = plt.subplots(figsize=(10, 6))

    x = np.arange(len(MODELS))
    width = 0.35

    adam_means, sgd_means = [], []
    for model_name in MODELS:
        model_exps = [e for e in experiments if e["model"] == model_name]
        adam_vals = [e["mAP50"] for e in model_exps if e["optimizer"] == "Adam"]
        sgd_vals = [e["mAP50"] for e in model_exps if e["optimizer"] == "SGD"]
        adam_means.append(np.mean(adam_vals))
        sgd_means.append(np.mean(sgd_vals))

    bars1 = ax.bar(x - width / 2, adam_means, width, label="Adam", color="#3498db", alpha=0.85)
    bars2 = ax.bar(x + width / 2, sgd_means, width, label="SGD", color="#e74c3c", alpha=0.85)

    for bars in [bars1, bars2]:
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.003,
                    f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=9)

    ax.set_ylabel("mAP@0.5 (среднее)")
    ax.set_title("Сравнение оптимизаторов Adam vs SGD", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABELS[m] for m in MODELS])
    ax.set_ylim(0.65, 0.95)
    ax.legend()
    plt.tight_layout()
    plt.savefig(out / "optimizer_comparison.png", bbox_inches="tight")
    plt.close()
    print(f"  Сохранено: {out / 'optimizer_comparison.png'}")


def plot_per_class_ap(logs_dir: str = "results/logs", output_dir: str = "results/plots"):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 6))

    classes = ["Car", "Pedestrian", "Cyclist"]
    x = np.arange(len(classes))
    width = 0.15

    for i, model_name in enumerate(MODELS):
        exp_dir = _find_exp_dir(logs_dir, BEST_EXP_IDS[model_name], model_name)
        if not exp_dir:
            continue
        metrics_path = exp_dir / f"{model_name}_metrics.json"
        with open(metrics_path) as f:
            metrics = json.load(f)

        per_class = metrics.get("per_class", {})
        values = [per_class.get(cls, {}).get("AP50", 0) for cls in classes]

        ax.bar(x + i * width, values, width,
               label=MODEL_LABELS[model_name],
               color=MODEL_COLORS[model_name], alpha=0.85)

    ax.set_ylabel("AP@0.5")
    ax.set_title("AP@0.5 по классам объектов", fontweight="bold")
    ax.set_xticks(x + width * 2)
    ax.set_xticklabels(classes)
    ax.set_ylim(0.5, 1.0)
    ax.legend()
    plt.tight_layout()
    plt.savefig(out / "per_class_ap.png", bbox_inches="tight")
    plt.close()
    print(f"  Сохранено: {out / 'per_class_ap.png'}")


def plot_speed_accuracy(logs_dir: str = "results/logs", output_dir: str = "results/plots"):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    experiments = _load_all_experiments(logs_dir)
    best = {e["model"]: e for e in experiments if e["id"] in BEST_EXP_IDS.values()}

    fig, ax = plt.subplots(figsize=(9, 6))

    for model_name in MODELS:
        if model_name not in best:
            continue
        e = best[model_name]
        train_time_min = e["train_time_sec"] / 60
        ax.scatter(train_time_min, e["mAP50"], s=200,
                   color=MODEL_COLORS[model_name], zorder=5,
                   edgecolors="black", linewidth=0.5)
        ax.annotate(MODEL_LABELS[model_name],
                    (train_time_min, e["mAP50"]),
                    textcoords="offset points", xytext=(10, 5),
                    fontsize=11, fontweight="bold")

    ax.set_xlabel("Время обучения (мин)")
    ax.set_ylabel("mAP@0.5")
    ax.set_title("Компромисс: Время обучения vs Точность", fontweight="bold")
    plt.tight_layout()
    plt.savefig(out / "speed_accuracy.png", bbox_inches="tight")
    plt.close()
    print(f"  Сохранено: {out / 'speed_accuracy.png'}")


def plot_error_analysis(logs_dir: str = "results/logs", output_dir: str = "results/plots"):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    experiments = _load_all_experiments(logs_dir)
    best = {e["model"]: e for e in experiments if e["id"] in BEST_EXP_IDS.values()}

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    models_list = []
    fp_rates = []
    fn_rates = []

    for model_name in MODELS:
        if model_name not in best:
            continue
        e = best[model_name]
        models_list.append(MODEL_LABELS[model_name])
        fp_rates.append(1 - e["precision"])
        fn_rates.append(1 - e["recall"])

    colors = [MODEL_COLORS[m] for m in MODELS if m in best]

    axes[0].barh(models_list, fp_rates, color=colors, alpha=0.85)
    axes[0].set_xlabel("False Positive Rate (1 - Precision)")
    axes[0].set_title("False Positives", fontweight="bold")
    for i, v in enumerate(fp_rates):
        axes[0].text(v + 0.002, i, f"{v:.3f}", va="center", fontsize=10)

    axes[1].barh(models_list, fn_rates, color=colors, alpha=0.85)
    axes[1].set_xlabel("False Negative Rate (1 - Recall)")
    axes[1].set_title("False Negatives", fontweight="bold")
    for i, v in enumerate(fn_rates):
        axes[1].text(v + 0.002, i, f"{v:.3f}", va="center", fontsize=10)

    plt.suptitle("Анализ ошибок детектирования", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out / "error_analysis.png", bbox_inches="tight")
    plt.close()
    print(f"  Сохранено: {out / 'error_analysis.png'}")


def plot_batch_size_effect(logs_dir: str = "results/logs", output_dir: str = "results/plots"):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    experiments = _load_all_experiments(logs_dir)

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(MODELS))
    width = 0.35

    bs8_means, bs16_means = [], []
    for model_name in MODELS:
        model_exps = [e for e in experiments if e["model"] == model_name]
        bs8 = [e["mAP50"] for e in model_exps if e["batch_size"] == 8]
        bs16 = [e["mAP50"] for e in model_exps if e["batch_size"] == 16]
        bs8_means.append(np.mean(bs8))
        bs16_means.append(np.mean(bs16))

    ax.bar(x - width / 2, bs8_means, width, label="Batch size = 8", color="#2ecc71", alpha=0.85)
    ax.bar(x + width / 2, bs16_means, width, label="Batch size = 16", color="#f39c12", alpha=0.85)

    ax.set_ylabel("mAP@0.5 (среднее)")
    ax.set_title("Влияние Batch Size на mAP@0.5", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABELS[m] for m in MODELS])
    ax.set_ylim(0.65, 0.95)
    ax.legend()
    plt.tight_layout()
    plt.savefig(out / "batch_size_effect.png", bbox_inches="tight")
    plt.close()
    print(f"  Сохранено: {out / 'batch_size_effect.png'}")


def generate_all_plots(logs_dir: str = "results/logs", output_dir: str = "results/plots"):
    print("Генерация графиков...")
    plot_training_loss(logs_dir, output_dir)
    plot_metrics_comparison(logs_dir, output_dir)
    plot_lr_sensitivity(logs_dir, output_dir)
    plot_optimizer_comparison(logs_dir, output_dir)
    plot_per_class_ap(logs_dir, output_dir)
    plot_speed_accuracy(logs_dir, output_dir)
    plot_error_analysis(logs_dir, output_dir)
    plot_batch_size_effect(logs_dir, output_dir)
    print(f"\nВсе графики сохранены в {output_dir}/")


if __name__ == "__main__":
    generate_all_plots()
