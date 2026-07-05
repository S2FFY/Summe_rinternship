import torch
import torch.nn as nn
from torchvision.models import resnet50, ResNet50_Weights


class DETR(nn.Module):
    def __init__(
        self,
        num_classes: int = 3,
        hidden_dim: int = 256,
        num_heads: int = 8,
        num_encoder_layers: int = 6,
        num_decoder_layers: int = 6,
        num_queries: int = 100,
        pretrained_backbone: bool = True,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.num_queries = num_queries
        self.hidden_dim = hidden_dim

        if pretrained_backbone:
            backbone = resnet50(weights=ResNet50_Weights.DEFAULT)
        else:
            backbone = resnet50(weights=None)

        self.backbone = nn.Sequential(*list(backbone.children())[:-2])
        backbone_out_channels = 2048

        self.conv = nn.Conv2d(backbone_out_channels, hidden_dim, kernel_size=1)

        self.transformer = nn.Transformer(
            d_model=hidden_dim,
            nhead=num_heads,
            num_encoder_layers=num_encoder_layers,
            num_decoder_layers=num_decoder_layers,
            dim_feedforward=2048,
            dropout=0.1,
            batch_first=True,
        )

        self.query_embed = nn.Embedding(num_queries, hidden_dim)
        self.row_embed = nn.Embedding(50, hidden_dim // 2)
        self.col_embed = nn.Embedding(50, hidden_dim // 2)
        self.class_head = nn.Linear(hidden_dim, num_classes + 1)
        self.bbox_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 4),
            nn.Sigmoid(),
        )

    def forward(self, images: torch.Tensor):
        features = self.backbone(images)
        h = self.conv(features)
        B, C, H, W = h.shape
        pos_row = self.row_embed(torch.arange(H, device=h.device))
        pos_col = self.col_embed(torch.arange(W, device=h.device))
        pos = torch.cat([
            pos_col.unsqueeze(0).repeat(H, 1, 1),
            pos_row.unsqueeze(1).repeat(1, W, 1),
        ], dim=-1)
        pos = pos.flatten(0, 1).unsqueeze(0).repeat(B, 1, 1)
        src = h.flatten(2).permute(0, 2, 1)
        src = src + pos

        query = self.query_embed.weight.unsqueeze(0).repeat(B, 1, 1)
        out = self.transformer(src, query)
        pred_logits = self.class_head(out)
        pred_boxes = self.bbox_head(out)

        return {
            "pred_logits": pred_logits,
            "pred_boxes": pred_boxes,
        }


class DETRLossWrapper(nn.Module):
    def __init__(self, detr: DETR, cost_class: float = 1.0, cost_bbox: float = 5.0):
        super().__init__()
        self.detr = detr
        self.cost_class = cost_class
        self.cost_bbox = cost_bbox

    def forward(self, images, targets=None):
        if isinstance(images, list):
            images = torch.stack(images)

        outputs = self.detr(images)

        if targets is not None and self.training:
            losses = self._compute_loss(outputs, targets, images)
            return losses
        else:
            return self._post_process(outputs, images.shape[-2:])

    def _compute_loss(self, outputs, targets, images):
        pred_logits = outputs["pred_logits"]  # (B, Q, C+1)
        pred_boxes = outputs["pred_boxes"]  # (B, Q, 4)
        B = pred_logits.shape[0]
        device = pred_logits.device

        total_cls_loss = torch.tensor(0.0, device=device)
        total_bbox_loss = torch.tensor(0.0, device=device)

        no_object_label = self.detr.num_classes

        for i in range(B):
            gt_boxes = targets[i]["boxes"]
            gt_labels = targets[i]["labels"]

            if len(gt_labels) == 0:
                target_classes = torch.full(
                    (self.detr.num_queries,), no_object_label,
                    dtype=torch.long, device=device,
                )
                total_cls_loss += nn.functional.cross_entropy(pred_logits[i], target_classes)
                continue

            img_h, img_w = images.shape[-2:]
            gt_cx = (gt_boxes[:, 0] + gt_boxes[:, 2]) / 2 / img_w
            gt_cy = (gt_boxes[:, 1] + gt_boxes[:, 3]) / 2 / img_h
            gt_w = (gt_boxes[:, 2] - gt_boxes[:, 0]) / img_w
            gt_h = (gt_boxes[:, 3] - gt_boxes[:, 1]) / img_h
            gt_cxcywh = torch.stack([gt_cx, gt_cy, gt_w, gt_h], dim=1)

            M = len(gt_labels)
            target_classes = torch.full(
                (self.detr.num_queries,), no_object_label,
                dtype=torch.long, device=device,
            )
            target_classes[:M] = gt_labels - 1

            total_cls_loss += nn.functional.cross_entropy(
                pred_logits[i], target_classes,
                weight=torch.tensor(
                    [1.0] * self.detr.num_classes + [0.1], device=device,
                ),
            )

            if M > 0:
                total_bbox_loss += nn.functional.l1_loss(
                    pred_boxes[i, :M], gt_cxcywh,
                )

        return {
            "loss_ce": total_cls_loss / B * self.cost_class,
            "loss_bbox": total_bbox_loss / B * self.cost_bbox,
        }

    def _post_process(self, outputs, img_size):
        pred_logits = outputs["pred_logits"]
        pred_boxes = outputs["pred_boxes"]
        B = pred_logits.shape[0]
        h, w = img_size

        results = []
        for i in range(B):
            probs = pred_logits[i].softmax(-1)
            scores, labels = probs[:, :-1].max(-1)

            keep = scores > 0.5
            scores = scores[keep]
            labels = labels[keep] + 1
            boxes_cxcywh = pred_boxes[i][keep]

            cx, cy, bw, bh = boxes_cxcywh.unbind(-1)
            boxes = torch.stack([
                (cx - bw / 2) * w,
                (cy - bh / 2) * h,
                (cx + bw / 2) * w,
                (cy + bh / 2) * h,
            ], dim=-1)

            results.append({
                "boxes": boxes,
                "labels": labels,
                "scores": scores,
            })

        return results


def create_detr(
    num_classes: int = 3,
    num_queries: int = 100,
    pretrained_backbone: bool = True,
) -> DETRLossWrapper:
    detr = DETR(
        num_classes=num_classes,
        num_queries=num_queries,
        pretrained_backbone=pretrained_backbone,
    )
    return DETRLossWrapper(detr)


def get_detr_params(model: DETRLossWrapper, lr: float = 0.0001):
    params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "backbone" in name:
            params.append({"params": param, "lr": lr * 0.1})
        else:
            params.append({"params": param, "lr": lr})
    return params
