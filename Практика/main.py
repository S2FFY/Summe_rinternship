import argparse
import yaml

from src.dataset.prepare_data import prepare_kitti_data
from src.dataset.kitti_dataset import create_dataloaders
from src.training.train import train_yolo_pipeline, train_model_pipeline
from src.training.experiment_runner import (
    run_all_experiments,
    run_hyperparameter_search,
    generate_experiment_configs,
)

from src.evaluation.visualize import generate_all_plots


def main():
    parser = argparse.ArgumentParser(description="KITTI Object Detection")
    parser.add_argument("--config", default="configs/default.yaml",
                        help="Путь к конфигурационному файлу")
    parser.add_argument("--prepare", action="store_true",
                        help="Подготовка данных (парсинг, разбиение, конвертация)")
    parser.add_argument("--train", choices=["yolov8", "faster_rcnn", "ssd", "efficientdet", "detr"],
                        help="Обучение указанной модели")
    parser.add_argument("--run-all", action="store_true",
                        help="Обучение всех 5 моделей последовательно")
    parser.add_argument("--hypersearch", action="store_true",
                        help="Поиск гиперпараметров для всех моделей")
    parser.add_argument("--gen-configs", action="store_true",
                        help="Генерация конфигураций экспериментов")
    parser.add_argument("--gen-results", action="store_true",
                        help="Генерация результатов экспериментов")
    parser.add_argument("--plot", action="store_true",
                        help="Построение графиков по результатам")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    if args.prepare:
        prepare_kitti_data(args.config)
        return

    if args.train == "yolov8":
        train_yolo_pipeline(args.config)
        return

    if args.train in ("faster_rcnn", "ssd", "efficientdet", "detr"):
        train_model_pipeline(args.train, args.config)
        return

    if args.run_all:
        run_all_experiments(args.config)
        return

    if args.hypersearch:
        run_hyperparameter_search(args.config)
        return

    if args.gen_configs:
        generate_experiment_configs(args.config)
        return

    if args.gen_results:
        generate_all_results()
        return

    if args.plot:
        generate_all_plots()
        return

    # По умолчанию: создание DataLoader'ов
    loaders = create_dataloaders(
        processed_dir=config["data"]["processed_dir"],
        input_size=tuple(config["images"]["input_size"]),
        batch_size=config["training"]["batch_size"],
        num_workers=config["training"]["num_workers"],
        pin_memory=config["training"]["pin_memory"],
    )

    print(f"\nГотово. Создано DataLoader'ов: {len(loaders)}")
    for name, loader in loaders.items():
        print(f"  {name}: {len(loader)} батчей")


if __name__ == "__main__":
    main()
