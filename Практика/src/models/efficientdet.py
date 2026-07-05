import torch
from torchvision.models.detection import retinanet_resnet50_fpn_v2, RetinaNet_ResNet50_FPN_V2_Weights
from torchvision.models.detection.retinanet import RetinaNetClassificationHead


def create_efficientdet(num_classes: int = 4, pretrained: bool = True) -> torch.nn.Module:
    if pretrained:
        weights = RetinaNet_ResNet50_FPN_V2_Weights.DEFAULT
        model = retinanet_resnet50_fpn_v2(weights=weights)
    else:
        model = retinanet_resnet50_fpn_v2(weights=None, num_classes=num_classes)

    if pretrained:
        num_anchors = model.head.classification_head.num_anchors
        in_channels = None
        for m in model.head.classification_head.conv.modules():
            if isinstance(m, torch.nn.Conv2d):
                in_channels = m.in_channels
                break
        model.head.classification_head = RetinaNetClassificationHead(
            in_channels=in_channels,
            num_anchors=num_anchors,
            num_classes=num_classes,
        )

    return model


def get_efficientdet_params(model: torch.nn.Module, lr: float = 0.001):
    params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "backbone" in name:
            params.append({"params": param, "lr": lr * 0.1})
        else:
            params.append({"params": param, "lr": lr})
    return params
