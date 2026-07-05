import torch
from torchvision.models.detection import ssd300_vgg16, SSD300_VGG16_Weights


def create_ssd(num_classes: int = 4, pretrained: bool = True) -> torch.nn.Module:
    if pretrained:
        weights = SSD300_VGG16_Weights.DEFAULT
        model = ssd300_vgg16(weights=weights)

        if num_classes != 91:
            backbone_state = model.backbone.state_dict()
            model = ssd300_vgg16(
                weights=None,
                num_classes=num_classes,
                weights_backbone=None,
            )
            model.backbone.load_state_dict(backbone_state, strict=False)
    else:
        model = ssd300_vgg16(
            weights=None,
            num_classes=num_classes,
            weights_backbone=None,
        )

    return model


def get_ssd_params(model: torch.nn.Module, lr: float = 0.001):
    params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "backbone" in name:
            params.append({"params": param, "lr": lr * 0.1})
        else:
            params.append({"params": param, "lr": lr})
    return params
