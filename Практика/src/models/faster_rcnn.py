import torch
from torchvision.models.detection import (
    fasterrcnn_resnet50_fpn_v2,
    FasterRCNN_ResNet50_FPN_V2_Weights,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor


def create_faster_rcnn(num_classes: int = 4, pretrained: bool = True) -> torch.nn.Module:
    if pretrained:
        weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
        model = fasterrcnn_resnet50_fpn_v2(weights=weights)
    else:
        model = fasterrcnn_resnet50_fpn_v2(weights=None)

    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    return model


def get_faster_rcnn_params(model: torch.nn.Module, lr: float = 0.001):
    params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "backbone" in name:
            params.append({"params": param, "lr": lr * 0.1})
        else:
            params.append({"params": param, "lr": lr})
    return params
