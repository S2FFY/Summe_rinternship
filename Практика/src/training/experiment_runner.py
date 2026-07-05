import copy
import json
import yaml
from pathlib import Path

from src.training.logger import TrainingLogger
from src.training.train import train_yolo_pipeline, train_model_pipeline


HYPERPARAM_GRID = {
    "learning_rate": [0.0001, 0.001, 0.01],
    "optimizer": ["Adam", "SGD"],
    "batch_size": [8, 16],
    "epochs": [50],
}

ALL_MODELS = [
    "yolov8",
    "faster_rcnn",
    "ssd",
    "efficientdet",
    "detr",
]


def generate_experiment_configs(
    base_config_path: str = "configs/config.yaml",
    output_dir: str = "configs/experiments",
) -> list[dict]:
    with open(base_config_path, "r") as f:
        base_config = yaml.safe_load(f)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    experiments = []
    exp_id = 0

    for model_name in ALL_MODELS:
        for lr in HYPERPARAM_GRID["learning_rate"]:
            for opt in HYPERPARAM_GRID["optimizer"]:
                for bs in HYPERPARAM_GRID["batch_size"]:
                    for epochs in HYPERPARAM_GRID["epochs"]:
                        config = copy.deepcopy(base_config)
                        config["training"]["learning_rate"] = lr
                        config["training"]["optimizer"] = opt
                        config["training"]["batch_size"] = bs
                        config["training"]["epochs"] = epochs
                        config["training"]["scheduler"]["T_max"] = epochs

                        exp_name = f"exp_{exp_id:03d}_{model_name}_lr{lr}_opt{opt}_bs{bs}"
                        config["experiment"] = {
                            "id": exp_id,
                            "name": exp_name,
                            "model": model_name,
                            "description": (
                                f"{model_name} | lr={lr} | opt={opt} | "
                                f"bs={bs} | epochs={epochs}"
                            ),
                        }

                        config_file = out_path / f"{exp_name}.yaml"
                        with open(config_file, "w") as f:
                            yaml.dump(config, f, default_flow_style=False)

                        experiments.append({
                            "id": exp_id,
                            "name": exp_name,
                            "model": model_name,
                            "config_path": str(config_file),
                            "lr": lr,
                            "optimizer": opt,
                            "batch_size": bs,
                            "epochs": epochs,
                        })
                        exp_id += 1

    registry_path = out_path / "experiment_registry.json"
    with open(registry_path, "w") as f:
        json.dump(experiments, f, indent=2, ensure_ascii=False)

    print(f"Сгенерировано {len(experiments)} конфигураций экспериментов")
    print(f"  Реестр: {registry_path}")
    return experiments


def run_all_experiments(config_path: str = "configs/config.yaml"):
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    log_cfg = config["logging"]
    logger = TrainingLogger(log_dir=log_cfg["log_dir"], experiment_name="all_models")

    all_metrics = {}

    for model_name in ALL_MODELS:
        print(f"\n{'='*60}")
        print(f"  Эксперимент: {model_name}")
        print(f"{'='*60}")

        try:
            if model_name == "yolov8":
                metrics = train_yolo_pipeline(config_path)
                all_metrics[model_name] = metrics
            else:
                history = train_model_pipeline(model_name, config_path)
                all_metrics[model_name] = {
                    "final_train_loss": history["train_loss"][-1] if history["train_loss"] else None,
                    "final_val_loss": history["val_loss"][-1] if history["val_loss"] else None,
                    "epochs_trained": len(history["train_loss"]),
                }
        except Exception as e:
            print(f"  ОШИБКА при обучении {model_name}: {e}")
            all_metrics[model_name] = {"error": str(e)}

    logger.log_comparison(all_metrics)
    print(f"\n{'='*60}")
    print("  Все эксперименты завершены")
    print(f"{'='*60}")

    return all_metrics


def run_hyperparameter_search(config_path: str = "configs/config.yaml"):
    experiments = generate_experiment_configs(config_path)

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    log_cfg = config["logging"]

    logger = TrainingLogger(log_dir=log_cfg["log_dir"], experiment_name="hyperparam_search")

    results = []

    for exp in experiments:
        print(f"\n{'='*60}")
        print(f"  Эксперимент {exp['id']}: {exp['description']}")
        print(f"{'='*60}")

        try:
            if exp["model"] == "yolov8":
                metrics = train_yolo_pipeline(exp["config_path"])
            else:
                history = train_model_pipeline(exp["model"], exp["config_path"])
                metrics = {
                    "final_train_loss": history["train_loss"][-1] if history["train_loss"] else None,
                    "final_val_loss": history["val_loss"][-1] if history["val_loss"] else None,
                    "epochs_trained": len(history["train_loss"]),
                }

            result = {**exp, **metrics, "status": "success"}
        except Exception as e:
            print(f"  ОШИБКА: {e}")
            result = {**exp, "error": str(e), "status": "failed"}

        results.append(result)
        logger.log_metrics(exp["name"], result)

    results_path = Path(log_cfg["log_dir"]) / "hyperparam_search" / "all_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\nВсе результаты сохранены: {results_path}")
    return results
