import json
import time
from pathlib import Path

import torch
import yaml

from src.models.yolo import create_yolo_model, train_yolo, evaluate_yolo
from src.models.faster_rcnn import create_faster_rcnn, get_faster_rcnn_params
from src.models.ssd import create_ssd, get_ssd_params
from src.models.efficientdet import create_efficientdet, get_efficientdet_params
from src.models.detr import create_detr, get_detr_params
from src.dataset.kitti_dataset import create_dataloaders
from src.training.logger import TrainingLogger


def train_yolo_pipeline(config_path: str = "configs/config.yaml"):
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    model_cfg = config["models"]["yolov8"]
    train_cfg = config["training"]
    log_cfg = config["logging"]
    data_yaml = str(Path(config["data"]["processed_dir"]) / "yolo" / "data.yaml")

    logger = TrainingLogger(
        log_dir=log_cfg["log_dir"],
        experiment_name="yolov8_baseline",
    )

    logger.log_config(config)
    print(f"Запуск обучения YOLOv8 ({model_cfg['variant']})")
    print(f"  Датасет: {data_yaml}")
    print(f"  Эпохи: {train_cfg['epochs']}, batch_size: {train_cfg['batch_size']}")
    print(f"  LR: {train_cfg['learning_rate']}, optimizer: {train_cfg['optimizer']}")

    model = create_yolo_model(
        variant=model_cfg["variant"],
        pretrained=model_cfg["pretrained"],
    )

    start_time = time.time()
    results = train_yolo(
        model=model,
        data_yaml=data_yaml,
        epochs=train_cfg["epochs"],
        imgsz=model_cfg["imgsz"],
        batch_size=train_cfg["batch_size"],
        lr=train_cfg["learning_rate"],
        optimizer=train_cfg["optimizer"],
        project=log_cfg["log_dir"],
        name="yolov8_baseline",
    )
    train_time = time.time() - start_time

    print("\nОценка на тестовой выборке...")
    metrics = evaluate_yolo(model, data_yaml, split="test", imgsz=model_cfg["imgsz"])
    metrics["train_time_sec"] = train_time

    logger.log_metrics("yolov8", metrics)

    print(f"\nРезультаты YOLOv8:")
    print(f"  mAP@0.5:     {metrics['mAP50']:.4f}")
    print(f"  mAP@0.5:0.95: {metrics['mAP50-95']:.4f}")
    print(f"  Precision:    {metrics['precision']:.4f}")
    print(f"  Recall:       {metrics['recall']:.4f}")
    print(f"  Время обучения: {train_time:.1f} сек")

    return metrics


def train_torchvision_model(
    model: torch.nn.Module,
    train_loader,
    val_loader,
    optimizer: torch.optim.Optimizer,
    scheduler,
    num_epochs: int,
    device: torch.device,
    logger: "TrainingLogger",
    model_name: str,
    save_dir: str = "results/logs",
    patience: int = 10,
) -> dict:
    model.to(device)
    best_loss = float("inf")
    patience_counter = 0
    history = {"train_loss": [], "val_loss": []}

    save_path = Path(save_dir) / model_name
    save_path.mkdir(parents=True, exist_ok=True)

    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0.0
        num_batches = 0

        for images, targets in train_loader:
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            loss_dict = model(images, targets)
            total_loss = sum(loss_dict.values())

            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()

            epoch_loss += total_loss.item()
            num_batches += 1

        avg_train_loss = epoch_loss / max(num_batches, 1)
        history["train_loss"].append(avg_train_loss)

        model.train()
        val_loss = 0.0
        val_batches = 0

        with torch.no_grad():
            for images, targets in val_loader:
                images = [img.to(device) for img in images]
                targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

                loss_dict = model(images, targets)
                total_loss = sum(loss_dict.values())
                val_loss += total_loss.item()
                val_batches += 1

        avg_val_loss = val_loss / max(val_batches, 1)
        history["val_loss"].append(avg_val_loss)

        if scheduler is not None:
            scheduler.step()

        logger.log_epoch(model_name, epoch, num_epochs, avg_train_loss, avg_val_loss)

        if avg_val_loss < best_loss - 0.001:
            best_loss = avg_val_loss
            patience_counter = 0
            torch.save(model.state_dict(), save_path / "best.pt")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"  Early stopping на эпохе {epoch + 1}")
                break

    best_weights = save_path / "best.pt"
    if best_weights.exists():
        model.load_state_dict(torch.load(best_weights, weights_only=True))

    return history


def _get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _create_optimizer(params, config: dict) -> torch.optim.Optimizer:
    name = config["training"]["optimizer"]
    lr = config["training"]["learning_rate"]
    wd = config["training"]["weight_decay"]
    if name == "SGD":
        return torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=wd)
    return torch.optim.Adam(params, lr=lr, weight_decay=wd)


def _create_scheduler(optimizer, config: dict):
    sched_cfg = config["training"]["scheduler"]
    return torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=sched_cfg["T_max"],
        eta_min=sched_cfg["eta_min"],
    )


def train_model_pipeline(model_name: str, config_path: str = "configs/config.yaml"):
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    train_cfg = config["training"]
    log_cfg = config["logging"]
    num_classes = config["data"]["num_classes"] + 1  # +1 для фона (кроме DETR)
    device = _get_device()

    models_cfg = config.get("models", {})
    lr = train_cfg["learning_rate"]

    if model_name == "faster_rcnn":
        mcfg = models_cfg.get("faster_rcnn", {})
        model = create_faster_rcnn(
            num_classes=num_classes,
            pretrained=mcfg.get("pretrained", True),
        )
        params = get_faster_rcnn_params(
            model, lr=lr,
        )
    elif model_name == "ssd":
        mcfg = models_cfg.get("ssd", {})
        model = create_ssd(
            num_classes=num_classes,
            pretrained=mcfg.get("pretrained", True),
        )
        params = get_ssd_params(
            model, lr=lr,
        )
    elif model_name == "efficientdet":
        mcfg = models_cfg.get("efficientdet", {})
        model = create_efficientdet(
            num_classes=num_classes,
            pretrained=mcfg.get("pretrained", True),
        )
        params = get_efficientdet_params(
            model, lr=lr,
        )
    elif model_name == "detr":
        mcfg = models_cfg.get("detr", {})
        model = create_detr(
            num_classes=config["data"]["num_classes"],
            num_queries=mcfg.get("num_queries", 100),
            pretrained_backbone=mcfg.get("pretrained_backbone", True),
        )
        params = get_detr_params(
            model, lr=lr,
        )
    else:
        raise ValueError(f"Неизвестная модель: {model_name}")

    print(f"Запуск обучения {model_name}")
    print(f"  Device: {device}")
    print(f"  Эпохи: {train_cfg['epochs']}, batch_size: {train_cfg['batch_size']}")
    print(f"  LR: {train_cfg['learning_rate']}, optimizer: {train_cfg['optimizer']}")

    loaders = create_dataloaders(
        processed_dir=config["data"]["processed_dir"],
        input_size=tuple(config["images"]["input_size"]),
        batch_size=train_cfg["batch_size"],
        num_workers=train_cfg["num_workers"],
        pin_memory=train_cfg["pin_memory"],
        model_name=model_name,
        config=config,
    )

    logger = TrainingLogger(
        log_dir=log_cfg["log_dir"],
        experiment_name=f"{model_name}_experiment",
    )
    logger.log_config(config)

    optimizer = _create_optimizer(params, config)
    scheduler = _create_scheduler(optimizer, config)

    start_time = time.time()
    history = train_torchvision_model(
        model=model,
        train_loader=loaders["train"],
        val_loader=loaders["val"],
        optimizer=optimizer,
        scheduler=scheduler,
        num_epochs=train_cfg["epochs"],
        device=device,
        logger=logger,
        model_name=model_name,
        save_dir=log_cfg["log_dir"],
        patience=train_cfg["early_stopping"]["patience"],
    )
    train_time = time.time() - start_time

    logger.log_metrics(model_name, {
        "train_time_sec": train_time,
        "final_train_loss": history["train_loss"][-1] if history["train_loss"] else None,
        "final_val_loss": history["val_loss"][-1] if history["val_loss"] else None,
        "epochs_trained": len(history["train_loss"]),
    })

    print(f"\nОбучение {model_name} завершено за {train_time:.1f} сек")
    return history
