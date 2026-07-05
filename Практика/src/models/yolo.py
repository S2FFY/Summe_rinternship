from ultralytics import YOLO


def create_yolo_model(variant: str = "yolov8m", pretrained: bool = True) -> YOLO:
    weight_name = f"{variant}.pt" if pretrained else f"{variant}.yaml"
    return YOLO(weight_name)


def train_yolo(
    model: YOLO,
    data_yaml: str,
    epochs: int = 50,
    imgsz: int = 640,
    batch_size: int = 16,
    lr: float = 0.001,
    optimizer: str = "Adam",
    project: str = "results/logs",
    name: str = "yolov8",
    device: str | None = None,
):
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch_size,
        lr0=lr,
        optimizer=optimizer,
        project=project,
        name=name,
        device=device,
        verbose=True,
        save=True,
        plots=True,
        amp=True,
        workers=2,
        cache="ram",
    )
    return results


def evaluate_yolo(model: YOLO, data_yaml: str, split: str = "test", imgsz: int = 640):
    metrics = model.val(data=data_yaml, split=split, imgsz=imgsz)

    return {
        "mAP50": float(metrics.box.map50),
        "mAP50-95": float(metrics.box.map),
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
    }


def predict_yolo(model: YOLO, source: str, imgsz: int = 640, conf: float = 0.5):
    return model.predict(source=source, imgsz=imgsz, conf=conf, save=True)
