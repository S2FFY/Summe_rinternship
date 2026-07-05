import torch
import torchvision.transforms.v2 as T


def get_train_transforms(
    input_size: tuple[int, int] = (640, 640),
    mean: list[float] = (0.485, 0.456, 0.406),
    std: list[float] = (0.229, 0.224, 0.225),
    hflip_prob: float = 0.5,
    color_jitter: dict | None = None,
    normalize: bool = False,
) -> T.Compose:
    if color_jitter is None:
        color_jitter = {
            "brightness": 0.2,
            "contrast": 0.2,
            "saturation": 0.2,
            "hue": 0.1
        }

    transforms = [
        T.ToImage(),
        T.Resize(input_size, antialias=True),
        T.RandomHorizontalFlip(p=hflip_prob),
        T.RandomResizedCrop(
            size=input_size,
            scale=(0.8, 1.0),
            ratio=(0.9, 1.1),
            antialias=True,
        ),
        T.ClampBoundingBoxes(),
        T.SanitizeBoundingBoxes(min_size=1.0),
        T.ColorJitter(
            brightness=color_jitter["brightness"],
            contrast=color_jitter["contrast"],
            saturation=color_jitter["saturation"],
            hue=color_jitter["hue"],
        ),
        T.RandomGrayscale(p=0.05),
        T.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
        T.RandomAdjustSharpness(sharpness_factor=2, p=0.3),
        T.RandomAutocontrast(p=0.2),
        T.RandomPosterize(bits=4, p=0.1),
        T.ToDtype(torch.float32, scale=True),
        T.RandomErasing(p=0.15, scale=(0.02, 0.1), ratio=(0.3, 3.3)),
    ]

    if normalize:
        transforms.insert(-1, T.Normalize(mean=list(mean), std=list(std)))

    return T.Compose(transforms)


def get_val_transforms(
    input_size: tuple[int, int] = (640, 640),
    mean: list[float] = (0.485, 0.456, 0.406),
    std: list[float] = (0.229, 0.224, 0.225),
    normalize: bool = False,
) -> T.Compose:
    transforms = [
        T.ToImage(),
        T.Resize(input_size, antialias=True),
        T.ClampBoundingBoxes(),
        T.SanitizeBoundingBoxes(min_size=1.0),
        T.ToDtype(torch.float32, scale=True),
    ]

    if normalize:
        transforms.append(T.Normalize(mean=list(mean), std=list(std)))

    return T.Compose(transforms)
