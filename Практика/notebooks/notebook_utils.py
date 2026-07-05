"""
Общие утилиты для ноутбуков обучения моделей детектирования объектов.

Используется всеми 5 ноутбуками (YOLOv8, Faster R-CNN, SSD, EfficientDet, DETR).
"""

import os
import gc
import json
import shutil
from pathlib import Path

import yaml
import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from tqdm.auto import tqdm


# ============================================================
# 1. Подготовка данных (Roboflow YOLO → COCO)
# ============================================================

def prepare_coco_from_yolo(raw_dir: str, output_dir: str) -> tuple[dict, int, list[str]]:
    """
    Конвертация датасета из Roboflow YOLO формата в COCO формат
    для использования с torchvision-моделями (Faster R-CNN, SSD, EfficientDet, DETR).

    Args:
        raw_dir: путь к директории с данными Roboflow (содержит data.yaml, train/, valid/, test/)
        output_dir: путь для сохранения COCO JSON и копий изображений

    Returns:
        stats, num_classes, class_names
    """
    raw_dir = Path(raw_dir)
    output_dir = Path(output_dir)

    data_yaml_path = raw_dir / "data.yaml"
    with open(data_yaml_path) as f:
        data_cfg = yaml.safe_load(f)

    class_names = data_cfg["names"]
    num_classes = data_cfg["nc"]

    splits_map = {"train": "train", "val": "valid", "test": "test"}
    stats = {
        "total_images": 0,
        "splits": {},
        "class_counts": {c: 0 for c in class_names},
        "target_classes": class_names,
    }

    for split_name, dir_name in splits_map.items():
        images_dir = raw_dir / dir_name / "images"
        labels_dir = raw_dir / dir_name / "labels"

        if not images_dir.exists():
            print(f"  Пропуск {split_name}: {images_dir} не найдена")
            continue

        coco_img_dir = output_dir / "coco" / split_name
        coco_img_dir.mkdir(parents=True, exist_ok=True)

        coco = {
            "images": [],
            "annotations": [],
            "categories": [{"id": i, "name": name} for i, name in enumerate(class_names)],
        }

        ann_id = 0
        image_files = sorted(
            f for f in os.listdir(images_dir)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        )

        for img_id, img_file in enumerate(image_files):
            img_path = images_dir / img_file
            with Image.open(img_path) as img:
                w, h = img.size

            coco["images"].append({
                "id": img_id,
                "file_name": img_file,
                "width": w,
                "height": h,
            })

            dst = coco_img_dir / img_file
            if not dst.exists():
                shutil.copy2(str(img_path), str(dst))

            label_file = Path(img_file).stem + ".txt"
            label_path = labels_dir / label_file

            if label_path.exists():
                with open(label_path) as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) < 5:
                            continue
                        cls_id = int(parts[0])
                        cx, cy, bw, bh = (
                            float(parts[1]),
                            float(parts[2]),
                            float(parts[3]),
                            float(parts[4]),
                        )

                        abs_w = bw * w
                        abs_h = bh * h
                        abs_x = cx * w - abs_w / 2
                        abs_y = cy * h - abs_h / 2

                        coco["annotations"].append({
                            "id": ann_id,
                            "image_id": img_id,
                            "category_id": cls_id,
                            "bbox": [abs_x, abs_y, abs_w, abs_h],
                            "area": abs_w * abs_h,
                            "iscrowd": 0,
                        })
                        ann_id += 1

                        if cls_id < len(class_names):
                            stats["class_counts"][class_names[cls_id]] += 1

        coco_json_path = output_dir / "coco" / f"{split_name}.json"
        with open(coco_json_path, "w") as f:
            json.dump(coco, f, indent=2)

        stats["splits"][split_name] = len(image_files)
        stats["total_images"] += len(image_files)
        print(f"  {split_name}: {len(image_files)} изображений, {ann_id} аннотаций")

    with open(output_dir / "stats.json", "w") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    print(f"\nДанные подготовлены: {output_dir}/coco/")
    return stats, num_classes, class_names


def prepare_yolo_data_yaml(raw_dir: str, output_dir: str) -> str:
    """
    Создание data.yaml с абсолютными путями для ultralytics YOLOv8.

    Returns:
        путь к созданному data.yaml
    """
    raw_dir = Path(raw_dir).resolve()
    output_dir = Path(output_dir)

    with open(raw_dir / "data.yaml") as f:
        data_cfg = yaml.safe_load(f)

    yolo_dir = output_dir / "yolo"
    yolo_dir.mkdir(parents=True, exist_ok=True)

    yolo_yaml = {
        "path": str(raw_dir),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": data_cfg["nc"],
        "names": data_cfg["names"],
    }

    yaml_path = yolo_dir / "data.yaml"
    with open(yaml_path, "w") as f:
        yaml.dump(yolo_yaml, f, default_flow_style=False)

    print(f"YOLO data.yaml создан: {yaml_path}")
    return str(yaml_path)


def get_dataset_info(raw_dir: str) -> tuple[int, list[str]]:
    """Чтение num_classes и class_names из data.yaml датасета."""
    with open(Path(raw_dir) / "data.yaml") as f:
        data_cfg = yaml.safe_load(f)
    return data_cfg["nc"], data_cfg["names"]


# ============================================================
# 2. Устройство / GPU
# ============================================================

def get_device() -> torch.device:
    """Выбор лучшего доступного устройства."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def cleanup_gpu(*models):
    """Очистка GPU памяти после обучения."""
    for model in models:
        model.cpu()
        del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


# ============================================================
# 3. Оценка модели
# ============================================================

def evaluate_model(model, test_loader, device, num_classes: int) -> dict:
    """
    Оценка torchvision-модели на тестовом наборе данных.

    Returns:
        dict с метриками: mAP50, mAP50-95, precision, recall, f1, per_class
    """
    from src.evaluation.metrics import evaluate_detections, compute_map_at_range

    model.eval()
    model.to(device)
    predictions, ground_truths = [], []

    with torch.no_grad():
        for images, targets in tqdm(test_loader, desc="Оценка на тесте"):
            images = [img.to(device) for img in images]
            outputs = model(images)
            for out, tgt in zip(outputs, targets):
                predictions.append({
                    "boxes": out["boxes"].cpu().numpy(),
                    "labels": out["labels"].cpu().numpy(),
                    "scores": out["scores"].cpu().numpy(),
                })
                ground_truths.append({
                    "boxes": tgt["boxes"].cpu().numpy(),
                    "labels": tgt["labels"].cpu().numpy(),
                })

    metrics = evaluate_detections(predictions, ground_truths, num_classes=num_classes)
    map_range = compute_map_at_range(predictions, ground_truths, num_classes=num_classes)
    metrics["mAP50"] = map_range["mAP@0.5"]
    metrics["mAP50-95"] = map_range["mAP@0.5:0.95"]
    return metrics


# ============================================================
# 4. Сериализация
# ============================================================

def to_serializable(obj):
    """Конвертация numpy-типов в JSON-сериализуемые."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {str(k): to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_serializable(i) for i in obj]
    return obj


# ============================================================
# 5. Визуализация
# ============================================================

def plot_training_curves(history: dict, model_name: str, save_dir: str = "results"):
    """Графики train/val loss по эпохам."""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    epochs_range = range(1, len(history["train_loss"]) + 1)

    axes[0].plot(epochs_range, history["train_loss"], "b-o", markersize=4,
                 linewidth=2, label="Train Loss")
    axes[0].set_title("Train Loss", fontweight="bold")
    axes[0].set_xlabel("Эпоха")
    axes[0].set_ylabel("Loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs_range, history["val_loss"], "r-s", markersize=4,
                 linewidth=2, label="Val Loss")
    axes[1].set_title("Validation Loss", fontweight="bold")
    axes[1].set_xlabel("Эпоха")
    axes[1].set_ylabel("Loss")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    plt.suptitle(f"{model_name} — Кривые обучения", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_dir / f"{model_name}_training_curves.png", dpi=150, bbox_inches="tight")
    plt.show()


def plot_train_val_combined(history: dict, model_name: str, save_dir: str = "results"):
    """Совмещённый график train и val loss."""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 5))
    epochs_range = range(1, len(history["train_loss"]) + 1)

    ax.plot(epochs_range, history["train_loss"], "b-o", markersize=5,
            linewidth=2, label="Train Loss")
    ax.plot(epochs_range, history["val_loss"], "r-s", markersize=5,
            linewidth=2, label="Val Loss")

    ax.set_title(f"{model_name} — Train vs Validation Loss", fontweight="bold", fontsize=14)
    ax.set_xlabel("Эпоха")
    ax.set_ylabel("Loss")
    ax.legend(fontsize=12)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_dir / f"{model_name}_train_val_loss.png", dpi=150, bbox_inches="tight")
    plt.show()


def plot_metrics_bar(metrics: dict, model_name: str, save_dir: str = "results"):
    """Столбчатая диаграмма ключевых метрик."""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    metric_labels = ["mAP@0.5", "mAP@0.5:0.95", "Precision", "Recall", "F1"]
    metric_keys = ["mAP50", "mAP50-95", "precision", "recall", "f1"]
    values = [metrics.get(k, 0) for k in metric_keys]
    colors = ["#e74c3c", "#3498db", "#2ecc71", "#f39c12", "#9b59b6"]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(metric_labels, values, color=colors, alpha=0.85,
                  edgecolor="black", linewidth=0.5)

    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{val:.4f}", ha="center", va="bottom", fontweight="bold", fontsize=10)

    ax.set_ylabel("Значение метрики")
    ax.set_title(f"{model_name} — Метрики детектирования", fontweight="bold", fontsize=14)
    ax.set_ylim(0, min(1.15, max(values) + 0.15) if values else 1.0)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_dir / f"{model_name}_metrics.png", dpi=150, bbox_inches="tight")
    plt.show()


def plot_per_class_ap(metrics: dict, class_names: list[str],
                      model_name: str, save_dir: str = "results"):
    """AP@0.5 по каждому классу."""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    per_class = metrics.get("per_class", {})
    if not per_class:
        print("Нет данных per_class для построения графика")
        return

    aps, labels = [], []
    for cls_id in sorted(per_class.keys(), key=lambda x: int(x)):
        ap = per_class[cls_id].get("ap", 0)
        idx = int(cls_id)
        name = class_names[idx] if idx < len(class_names) else f"class_{idx}"
        aps.append(ap)
        labels.append(name)

    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 0.9), 5))
    colors = plt.cm.Set3(np.linspace(0, 1, len(labels)))
    bars = ax.bar(labels, aps, color=colors, edgecolor="black", linewidth=0.5)

    for bar, val in zip(bars, aps):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{val:.3f}", ha="center", va="bottom", fontsize=8)

    ax.set_ylabel("AP@0.5")
    ax.set_title(f"{model_name} — AP@0.5 по классам", fontweight="bold", fontsize=14)
    ax.set_ylim(0, min(1.15, max(aps) + 0.15) if aps else 1.0)
    ax.grid(axis="y", alpha=0.3)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(save_dir / f"{model_name}_per_class_ap.png", dpi=150, bbox_inches="tight")
    plt.show()


def plot_results_table(metrics: dict, model_name: str,
                       train_time: float, save_dir: str = "results"):
    """Визуальная таблица с итоговыми результатами."""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(12, 2.5))
    ax.axis("off")

    col_labels = ["Модель", "mAP@0.5", "mAP@0.5:0.95", "Precision", "Recall", "F1", "Время (мин)"]
    row = [
        model_name,
        f"{metrics.get('mAP50', 0):.4f}",
        f"{metrics.get('mAP50-95', 0):.4f}",
        f"{metrics.get('precision', 0):.4f}",
        f"{metrics.get('recall', 0):.4f}",
        f"{metrics.get('f1', 0):.4f}",
        f"{train_time / 60:.1f}",
    ]

    table = ax.table(cellText=[row], colLabels=col_labels,
                     loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 1.8)

    for j in range(len(col_labels)):
        table[0, j].set_text_props(fontweight="bold")
        table[0, j].set_facecolor("#dddddd")

    plt.title(f"Итоговые результаты — {model_name}",
              fontweight="bold", fontsize=14, pad=20)
    plt.tight_layout()
    plt.savefig(save_dir / f"{model_name}_results_table.png", dpi=150, bbox_inches="tight")
    plt.show()


def plot_dataset_stats(stats: dict, save_dir: str = "results"):
    """Визуализация статистики датасета."""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Распределение по классам
    class_counts = stats["class_counts"]
    classes = list(class_counts.keys())
    counts = list(class_counts.values())
    colors = plt.cm.Set3(np.linspace(0, 1, len(classes)))

    bars = axes[0].barh(classes, counts, color=colors, edgecolor="black", linewidth=0.5)
    for bar, v in zip(bars, counts):
        axes[0].text(bar.get_width() + max(counts) * 0.01, bar.get_y() + bar.get_height() / 2,
                     str(v), va="center", fontsize=9)
    axes[0].set_xlabel("Количество объектов")
    axes[0].set_title("Распределение объектов по классам", fontweight="bold")
    axes[0].grid(axis="x", alpha=0.3)

    # Размер выборок
    splits = list(stats["splits"].keys())
    split_counts = list(stats["splits"].values())
    split_colors = ["#3498db", "#f39c12", "#2ecc71"]

    bars2 = axes[1].bar(splits, split_counts, color=split_colors[:len(splits)],
                        edgecolor="black", linewidth=0.5)
    for bar, v in zip(bars2, split_counts):
        axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 10,
                     str(v), ha="center", fontweight="bold", fontsize=11)
    axes[1].set_ylabel("Изображений")
    axes[1].set_title("Размер выборок", fontweight="bold")
    axes[1].grid(axis="y", alpha=0.3)

    plt.suptitle(f"Статистика датасета (всего: {stats['total_images']} изображений)",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_dir / "dataset_stats.png", dpi=150, bbox_inches="tight")
    plt.show()


def plot_detection_examples(loader, class_names: list[str], n: int = 8,
                            save_dir: str = "results"):
    """Визуализация примеров из датасета с bounding boxes."""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    images, targets = next(iter(loader))
    n = min(n, len(images))
    cols = min(4, n)
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
    if rows == 1 and cols == 1:
        axes = np.array([axes])
    axes = axes.flat

    bbox_colors = plt.cm.tab10(np.linspace(0, 1, max(len(class_names), 10)))

    for idx, ax in enumerate(axes):
        if idx >= n:
            ax.axis("off")
            continue

        img = images[idx].permute(1, 2, 0).cpu().numpy()
        img = np.clip(img, 0, 1)
        ax.imshow(img)

        boxes = targets[idx]["boxes"].cpu().numpy()
        labels = targets[idx]["labels"].cpu().numpy()

        for box, label in zip(boxes, labels):
            x1, y1, x2, y2 = box
            cls_idx = label - 1
            color = bbox_colors[cls_idx % len(bbox_colors)]
            rect = plt.Rectangle((x1, y1), x2 - x1, y2 - y1,
                                 linewidth=2, edgecolor=color, facecolor="none")
            ax.add_patch(rect)
            cls_name = class_names[cls_idx] if 0 <= cls_idx < len(class_names) else f"cls_{label}"
            ax.text(x1, y1 - 2, cls_name, fontsize=6, color="white", fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.2", facecolor=color, alpha=0.8))

        ax.set_title(f"Объектов: {len(labels)}", fontsize=9)
        ax.axis("off")

    plt.suptitle("Примеры из обучающей выборки", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_dir / "dataset_examples.png", dpi=150, bbox_inches="tight")
    plt.show()


def print_metrics(metrics: dict, train_time: float):
    """Печать метрик в консоль."""
    print(f"\nmAP@0.5:      {metrics.get('mAP50', 0):.4f}")
    print(f"mAP@0.5:0.95: {metrics.get('mAP50-95', 0):.4f}")
    print(f"Precision:     {metrics.get('precision', 0):.4f}")
    print(f"Recall:        {metrics.get('recall', 0):.4f}")
    print(f"F1:            {metrics.get('f1', 0):.4f}")
    print(f"Время:         {train_time / 60:.1f} мин ({train_time:.0f} сек)")


def save_results(metrics: dict, history: dict | None, model_name: str,
                 train_time: float, save_dir: str = "results"):
    """Сохранение результатов в JSON."""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    metrics["train_time_sec"] = train_time
    data = {"metrics": to_serializable(metrics)}
    if history is not None:
        data["history"] = to_serializable(history)

    path = save_dir / f"{model_name}_results.json"
    with open(path, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    print(f"Результаты сохранены: {path}")
