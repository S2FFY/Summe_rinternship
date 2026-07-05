import json
import os

import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.tv_tensors as tv_tensors

from .augmentations import get_train_transforms, get_val_transforms


class KITTIDataset(Dataset):
    def __init__(self, coco_json: str, images_dir: str, transforms=None):
        with open(coco_json, "r") as f:
            coco = json.load(f)

        self.images_dir = images_dir
        self.transforms = transforms

        self.images = {img["id"]: img for img in coco["images"]}
        self.image_ids = [img["id"] for img in coco["images"]]
        self.categories = {cat["id"]: cat["name"] for cat in coco["categories"]}
        self.num_classes = len(self.categories)

        self.img_annotations = {img_id: [] for img_id in self.image_ids}
        for ann in coco["annotations"]:
            self.img_annotations[ann["image_id"]].append(ann)

    def __len__(self) -> int:
        return len(self.image_ids)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, dict]:
        img_id = self.image_ids[idx]
        img_info = self.images[img_id]
        anns = self.img_annotations[img_id]

        img_path = os.path.join(self.images_dir, img_info["file_name"])
        image = Image.open(img_path).convert("RGB")

        boxes = []
        labels = []
        for ann in anns:
            x, y, w, h = ann["bbox"]
            boxes.append([x, y, x + w, y + h])
            labels.append(ann["category_id"] + 1)

        if boxes:
            boxes_tensor = tv_tensors.BoundingBoxes(
                boxes,
                format=tv_tensors.BoundingBoxFormat.XYXY,
                canvas_size=(img_info["height"], img_info["width"]),
            )
        else:
            boxes_tensor = tv_tensors.BoundingBoxes(
                torch.zeros((0, 4)),
                format=tv_tensors.BoundingBoxFormat.XYXY,
                canvas_size=(img_info["height"], img_info["width"]),
            )

        labels_tensor = torch.as_tensor(labels, dtype=torch.int64)

        target = {
            "boxes": boxes_tensor,
            "labels": labels_tensor,
            "image_id": torch.tensor(img_id),
        }

        if self.transforms is not None:
            image, target = self.transforms(image, target)

        return image, target


def collate_fn(batch):
    return tuple(zip(*batch))


def create_dataloaders(
    processed_dir: str,
    input_size: tuple[int, int] = (640, 640),
    batch_size: int = 16,
    num_workers: int = 4,
    pin_memory: bool = True,
    model_name: str | None = None,
    config: dict | None = None,
) -> dict[str, DataLoader]:
    effective_input_size = input_size

    if model_name and config and "models" in config and model_name in config["models"]:
        model_cfg = config["models"][model_name]
        if "input_size" in model_cfg:
            effective_input_size = tuple(model_cfg["input_size"])

    train_transforms = get_train_transforms(input_size=effective_input_size)
    val_transforms = get_val_transforms(input_size=effective_input_size)

    loaders = {}
    for split, transforms in [("train", train_transforms),
                               ("val", val_transforms),
                               ("test", val_transforms)]:
        coco_json = os.path.join(processed_dir, "coco", f"{split}.json")
        images_dir = os.path.join(processed_dir, "coco", split)

        if not os.path.exists(coco_json):
            print(f"Пропуск {split}: файл {coco_json} не найден")
            continue

        dataset = KITTIDataset(coco_json, images_dir, transforms=transforms)
        loaders[split] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            pin_memory=pin_memory,
            collate_fn=collate_fn,
            drop_last=(split == "train"),
        )
        print(f"DataLoader '{split}': {len(dataset)} изображений, "
              f"batch_size={batch_size}, input_size={effective_input_size}")

    return loaders
