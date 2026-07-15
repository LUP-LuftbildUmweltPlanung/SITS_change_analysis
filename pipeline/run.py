from __future__ import annotations

import argparse
import json
import time

from force.force_harmonic_utils import force_harmonic
from utils.harmonic_utils import harmonic

from pipeline.config import build_compute_args, load_pipeline_config


def format_time(seconds: float) -> str:
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    remaining_seconds = int(seconds % 60)
    return f"{hours}h {minutes}m {remaining_seconds}s"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run SITS change analysis from a YAML/JSON config."
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Path to the pipeline config file (.yml, .yaml, or .json).",
    )
    parser.add_argument(
        "--print-config",
        action="store_true",
        help="Print the loaded compute arguments before execution.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_pipeline_config(args.config)
    params, advanced_params = build_compute_args(config)

    if args.print_config:
        printable = {
            "config_path": config["_meta"]["config_path"],
            "params": params,
            "advanced_params": advanced_params,
        }
        print(json.dumps(printable, indent=2))

    start_force = time.time()
    force_harmonic(**params, **advanced_params)
    force_duration = time.time() - start_force
    print(f"force_harmonic executed in: {format_time(force_duration)}")

    start_harmonic = time.time()
    harmonic(**params, **advanced_params)
    harmonic_duration = time.time() - start_harmonic
    print(f"harmonic executed in: {format_time(harmonic_duration)}")

    total_duration = force_duration + harmonic_duration
    print(f"Total execution time: {format_time(total_duration)}")
    print(json.dumps({"project_name": params["project_name"]}, indent=2))


if __name__ == "__main__":
    main()
