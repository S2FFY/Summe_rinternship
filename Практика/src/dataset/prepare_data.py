import os
import shutil
import random
import json
from pathlib import Path

import yaml

KITTI_CLASSES = ["Car", "Van", "Truck", "Pedestrian", "Person_sitting",
                 "Cyclist", "Tram", "Misc", "DontCare"]


def parse_kitti_label(label_path: str, target_classes: list[str]) -> list[dict]:
    objects = []
    with open(label_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 15:
                continue

            class_name = parts[0]
            if class_name not in target_classes:
                continue

            truncated = float(parts[1])
            occluded = int(parts[2])
            x1 = float(parts[4])
            y1 = float(parts[5])
            x2 = float(parts[6])
            y2 = float(parts[7])

            if x2 <= x1 or y2 <= y1:
                continue

            objects.append({
                "class_name": class_name,
                "class_id": target_classes.index(class_name),
                "bbox": [x1, y1, x2, y2],
                "truncated": truncated,
                "occluded": occluded,
            })

    return objects


def convert_to_yolo_format(objects: list[dict], img_width: int, img_height: int) -> list[str]:
    lines = []
    for obj in objects:
        x1, y1, x2, y2 = obj["bbox"]
        cx = (x1 + x2) / 2.0 / img_width
        cy = (y1 + y2) / 2.0 / img_height
        w = (x2 - x1) / img_width
        h = (y2 - y1) / img_height
        cx = max(0.0, min(1.0, cx))
        cy = max(0.0, min(1.0, cy))
        w = max(0.0, min(1.0, w))
        h = max(0.0, min(1.0, h))
        lines.append(f"{obj['class_id']} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    return lines


def convert_to_coco_format(
    annotations: dict[str, list[dict]],
    image_sizes: dict[str, tuple[int, int]],
    target_classes: list[str],
) -> dict:
    coco = {
        "images": [],
        "annotations": [],
        "categories": [
            {"id": i, "name": name} for i, name in enumerate(target_classes)
        ],
    }

    ann_id = 0
    for img_id, (img_name, objects) in enumerate(annotations.items()):
        w, h = image_sizes[img_name]
        coco["images"].append({
            "id": img_id,
            "file_name": img_name,
            "width": w,
            "height": h,
        })

        for obj in objects:
            x1, y1, x2, y2 = obj["bbox"]
            bbox_w = x2 - x1
            bbox_h = y2 - y1
            coco["annotations"].append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": obj["class_id"],
                "bbox": [x1, y1, bbox_w, bbox_h],  # COCO format: x, y, w, h
                "area": bbox_w * bbox_h,
                "iscrowd": 0,
            })
            ann_id += 1

    return coco


def split_dataset(
    image_names: list[str],
    ratios: dict[str, float],
    seed: int = 42,
) -> dict[str, list[str]]:
    random.seed(seed)
    names = sorted(image_names)
    random.shuffle(names)

    n = len(names)
    n_train = int(n * ratios["train"])
    n_val = int(n * ratios["val"])

    return {
        "train": names[:n_train],
        "val": names[n_train:n_train + n_val],
        "test": names[n_train + n_val:],
    }


def get_image_size(image_path: str) -> tuple[int, int]:
    from PIL import Image
    with Image.open(image_path) as img:
        return img.size  # (width, height)


def prepare_kitti_data(config_path: str = "configs/config.local.yaml"):
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    raw_dir = Path(config["data"]["raw_dir"])
    processed_dir = Path(config["data"]["processed_dir"])
    target_classes = config["data"]["classes"]
    split_ratios = config["data"]["split_ratios"]
    seed = config["data"]["random_seed"]

    images_dir = raw_dir / "training" / "image_2"
    labels_dir = raw_dir / "training" / "label_2"

    if not images_dir.exists():
        print(f"Директория с изображениями не найдена: {images_dir}")
        print("Скачайте KITTI Object Detection dataset и поместите в data/raw/kitti/")
        print("Структура должна быть:")
        print("  data/raw/kitti/training/image_2/*.png")
        print("  data/raw/kitti/training/label_2/*.txt")
        return

    image_files = sorted([f for f in os.listdir(images_dir) if f.endswith(".png")])
    print(f"Найдено изображений: {len(image_files)}")

    all_annotations = {}
    image_sizes = {}
    stats = {cls: 0 for cls in target_classes}
    skipped = 0

    for img_file in image_files:
        label_file = img_file.replace(".png", ".txt")
        label_path = labels_dir / label_file

        if not label_path.exists():
            skipped += 1
            continue

        objects = parse_kitti_label(str(label_path), target_classes)
        img_size = get_image_size(str(images_dir / img_file))
        image_sizes[img_file] = img_size

        if objects:
            all_annotations[img_file] = objects
            for obj in objects:
                stats[obj["class_name"]] += 1

    print(f"\nИзображений с целевыми объектами: {len(all_annotations)}")
    print(f"Пропущено (нет аннотаций): {skipped}")
    print("\nРаспределение объектов по классам:")
    for cls, count in stats.items():
        print(f"  {cls}: {count}")

    splits = split_dataset(list(all_annotations.keys()), split_ratios, seed)
    print(f"\nРазделение датасета:")
    for split_name, split_images in splits.items():
        print(f"  {split_name}: {len(split_images)} изображений")

    for split_name, split_images in splits.items():
        yolo_img_dir = processed_dir / "yolo" / split_name / "images"
        yolo_lbl_dir = processed_dir / "yolo" / split_name / "labels"
        yolo_img_dir.mkdir(parents=True, exist_ok=True)
        yolo_lbl_dir.mkdir(parents=True, exist_ok=True)

        coco_img_dir = processed_dir / "coco" / split_name
        coco_img_dir.mkdir(parents=True, exist_ok=True)

        split_annotations = {}

        for img_file in split_images:
            objects = all_annotations[img_file]
            w, h = image_sizes[img_file]

            src_path = images_dir / img_file
            shutil.copy2(str(src_path), str(yolo_img_dir / img_file))
            shutil.copy2(str(src_path), str(coco_img_dir / img_file))

            yolo_lines = convert_to_yolo_format(objects, w, h)
            label_file = img_file.replace(".png", ".txt")
            with open(yolo_lbl_dir / label_file, "w") as f:
                f.write("\n".join(yolo_lines))

            split_annotations[img_file] = objects

        coco_data = convert_to_coco_format(split_annotations, image_sizes, target_classes)
        coco_json_path = processed_dir / "coco" / f"{split_name}.json"
        with open(coco_json_path, "w") as f:
            json.dump(coco_data, f, indent=2)

    yolo_yaml = {
        "path": str(processed_dir / "yolo"),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "nc": len(target_classes),
        "names": target_classes,
    }
    with open(processed_dir / "yolo" / "data.yaml", "w") as f:
        yaml.dump(yolo_yaml, f, default_flow_style=False)

    stats_data = {
        "total_images": len(all_annotations),
        "splits": {k: len(v) for k, v in splits.items()},
        "class_counts": stats,
        "target_classes": target_classes,
    }
    with open(processed_dir / "stats.json", "w") as f:
        json.dump(stats_data, f, indent=2, ensure_ascii=False)

    print(f"\nДанные сохранены в {processed_dir}/")
    print(f"  YOLO формат: {processed_dir}/yolo/")
    print(f"  COCO формат: {processed_dir}/coco/")
    print(f"  Статистика: {processed_dir}/stats.json")


if __name__ == "__main__":
    prepare_kitti_data()
