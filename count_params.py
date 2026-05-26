import argparse
import warnings

import lightning.pytorch as pl

from config import config
from evaluation.archetype_eval import MODEL_CHOICES, ARCHETYPE_CHOICES, _build_model

warnings.filterwarnings("ignore")


def _count_parameters(model: pl.LightningModule) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_model_parameters(model_name: str, archetype: str) -> None:
    print(f"\n--- {model_name.upper()} ({archetype}) ---")
    model_config = getattr(config, model_name, None)

    if not model_config:
        print(f"Error: Could not find configuration for model '{model_name}'.")
        return

    if not model_config.sweep:
        print("No parameter sweeps configured.")
        return

    for target_params, hyperparams in model_config.sweep.items():
        try:
            task_type = "classification"

            model = _build_model(
                model_name=model_name,
                task_type=task_type,
                target_params=target_params,
                archetype=archetype,
            )

            actual_params = _count_parameters(model)

            hp_str = ", ".join(f"{k}={v}" for k, v in hyperparams.__dict__.items())

            print(
                f"Target: {target_params:<7} | Actual: {actual_params:<7} | Config: {hp_str}"
            )
        except Exception as e:
            print(f"Target: {target_params:<7} | Error: {e}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calculate and print the number of trainable parameters for model configurations.",
    )
    parser.add_argument(
        "--model",
        choices=MODEL_CHOICES,
        default="all",
        help="Choose a single model or 'all'.",
    )
    parser.add_argument(
        "--archetype",
        choices=ARCHETYPE_CHOICES,
        default="all",
        help="Choose a single archetype or 'all'.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    models = (
        [m for m in MODEL_CHOICES if m != "all"]
        if args.model == "all"
        else [args.model]
    )

    archetypes = (
        [a for a in ARCHETYPE_CHOICES if a != "all"]
        if args.archetype == "all"
        else [args.archetype]
    )

    for model_name in models:
        for archetype in archetypes:
            count_model_parameters(model_name, archetype)

    print("\nNote: Parameter counts are calculated dynamically using PyTorch.")


if __name__ == "__main__":
    main()
