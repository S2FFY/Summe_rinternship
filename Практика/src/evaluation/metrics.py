import numpy as np


def compute_iou(box1: np.ndarray, box2: np.ndarray) -> float:
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - intersection

    return intersection / union if union > 0 else 0.0


def compute_iou_matrix(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    x1 = np.maximum(boxes1[:, 0:1], boxes2[:, 0].T)
    y1 = np.maximum(boxes1[:, 1:2], boxes2[:, 1].T)
    x2 = np.minimum(boxes1[:, 2:3], boxes2[:, 2].T)
    y2 = np.minimum(boxes1[:, 3:4], boxes2[:, 3].T)

    intersection = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
    area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])
    union = area1[:, None] + area2[None, :] - intersection
    return np.where(union > 0, intersection / union, 0.0)


def compute_ap(recalls: np.ndarray, precisions: np.ndarray) -> float:
    recall_levels = np.linspace(0, 1, 101)
    interpolated = np.zeros_like(recall_levels)

    for i, r in enumerate(recall_levels):
        mask = recalls >= r
        if mask.any():
            interpolated[i] = precisions[mask].max()

    return float(interpolated.mean())


def evaluate_detections(
    predictions: list[dict],
    ground_truths: list[dict],
    iou_threshold: float = 0.5,
    num_classes: int = 3,
) -> dict:
    class_preds = {c: [] for c in range(num_classes)}
    class_gt_count = {c: 0 for c in range(num_classes)}

    for img_idx, (pred, gt) in enumerate(zip(predictions, ground_truths)):
        gt_boxes = np.array(gt["boxes"]) if len(gt["boxes"]) > 0 else np.zeros((0, 4))
        gt_labels = np.array(gt["labels"]) if len(gt["labels"]) > 0 else np.zeros(0, dtype=int)
        pred_boxes = np.array(pred["boxes"]) if len(pred["boxes"]) > 0 else np.zeros((0, 4))
        pred_labels = np.array(pred["labels"]) if len(pred["labels"]) > 0 else np.zeros(0, dtype=int)
        pred_scores = np.array(pred["scores"]) if len(pred["scores"]) > 0 else np.zeros(0)

        for c in range(num_classes):
            gt_mask = gt_labels == c
            class_gt_count[c] += gt_mask.sum()

            pred_mask = pred_labels == c
            if not pred_mask.any():
                continue

            c_boxes = pred_boxes[pred_mask]
            c_scores = pred_scores[pred_mask]
            c_gt_boxes = gt_boxes[gt_mask]

            for box, score in zip(c_boxes, c_scores):
                class_preds[c].append({
                    "box": box,
                    "score": score,
                    "img_idx": img_idx,
                    "gt_boxes": c_gt_boxes,
                })

    results = {}
    aps = []

    for c in range(num_classes):
        preds = class_preds[c]
        n_gt = class_gt_count[c]

        if n_gt == 0:
            results[c] = {"ap": 0.0, "precision": 0.0, "recall": 0.0}
            continue

        preds.sort(key=lambda x: x["score"], reverse=True)

        tp = np.zeros(len(preds))
        fp = np.zeros(len(preds))
        matched_gt = {}

        for i, pred in enumerate(preds):
            gt_boxes = pred["gt_boxes"]
            img_idx = pred["img_idx"]

            if img_idx not in matched_gt:
                matched_gt[img_idx] = set()

            if len(gt_boxes) == 0:
                fp[i] = 1
                continue

            ious = np.array([compute_iou(pred["box"], gb) for gb in gt_boxes])
            best_idx = ious.argmax()
            best_iou = ious[best_idx]

            if best_iou >= iou_threshold and best_idx not in matched_gt[img_idx]:
                tp[i] = 1
                matched_gt[img_idx].add(best_idx)
            else:
                fp[i] = 1

        cum_tp = np.cumsum(tp)
        cum_fp = np.cumsum(fp)
        recalls = cum_tp / n_gt
        precisions = cum_tp / (cum_tp + cum_fp)

        ap = compute_ap(recalls, precisions)
        aps.append(ap)

        final_precision = float(precisions[-1]) if len(precisions) > 0 else 0.0
        final_recall = float(recalls[-1]) if len(recalls) > 0 else 0.0

        results[c] = {
            "ap": ap,
            "precision": final_precision,
            "recall": final_recall,
        }

    mean_ap = float(np.mean(aps)) if aps else 0.0
    mean_precision = float(np.mean([r["precision"] for r in results.values()]))
    mean_recall = float(np.mean([r["recall"] for r in results.values()]))
    f1 = 2 * mean_precision * mean_recall / (mean_precision + mean_recall) if (mean_precision + mean_recall) > 0 else 0.0

    return {
        "per_class": results,
        "mAP": mean_ap,
        "precision": mean_precision,
        "recall": mean_recall,
        "f1": f1,
    }


def compute_map_at_range(
    predictions: list[dict],
    ground_truths: list[dict],
    iou_start: float = 0.5,
    iou_end: float = 0.95,
    iou_step: float = 0.05,
    num_classes: int = 3,
) -> dict:
    thresholds = np.arange(iou_start, iou_end + iou_step / 2, iou_step)
    maps_per_threshold = {}

    for t in thresholds:
        result = evaluate_detections(predictions, ground_truths, iou_threshold=t, num_classes=num_classes)
        maps_per_threshold[f"mAP@{t:.2f}"] = result["mAP"]

    map_50 = maps_per_threshold.get("mAP@0.50", 0.0)
    map_50_95 = float(np.mean(list(maps_per_threshold.values())))

    return {
        "mAP@0.5": map_50,
        "mAP@0.5:0.95": map_50_95,
        "per_threshold": maps_per_threshold,
    }
