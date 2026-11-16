from __future__ import annotations

import json
from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError:  # pragma: no cover - handled at runtime
    yaml = None


REQUIRED_SECTIONS = (
    "job",
    "inputs",
    "timeseries",
    "analysis",
    "runtime",
    "filtering",
    "performance",
)


class ConfigError(ValueError):
    """Raised when the pipeline configuration is missing required content."""


def _read_config_file(config_path: Path) -> dict[str, Any]:
    suffix = config_path.suffix.lower()

    if suffix == ".json":
        return json.loads(config_path.read_text(encoding="utf-8"))

    if suffix in {".yml", ".yaml"}:
        if yaml is None:
            raise ConfigError(
                "PyYAML is required to load YAML configs. "
                "Install dependencies from requirements.txt first."
            )
        data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        return data or {}

    raise ConfigError(
        f"Unsupported config format for {config_path}. Use .yml, .yaml, or .json."
    )


def load_pipeline_config(config_path: str | Path) -> dict[str, Any]:
    path = Path(config_path).expanduser().resolve()
    if not path.exists():
        raise ConfigError(f"Config file does not exist: {path}")

    config = _read_config_file(path)
    if not isinstance(config, dict):
        raise ConfigError("Top-level config must be a mapping/object.")

    missing_sections = [section for section in REQUIRED_SECTIONS if section not in config]
    if missing_sections:
        raise ConfigError(
            "Missing required config sections: " + ", ".join(missing_sections)
        )

    config["_meta"] = {
        "config_path": str(path),
    }
    return config


def build_compute_args(config: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    job = config["job"]
    inputs = config["inputs"]
    timeseries = config["timeseries"]
    analysis = config["analysis"]
    runtime = config["runtime"]
    filtering = config["filtering"]
    performance = config["performance"]

    params = {
        "project_name": job["project_name"],
        "aoi": inputs["aoi"],
        "points_path": inputs.get("points_path"),
        "TSS_Sensors": timeseries["tss_sensors"],
        "TSS_DATE_RANGE": timeseries["tss_date_range"],
        "TSI_Sensors": timeseries["tsi_sensors"],
        "TSI_DATE_RANGE": timeseries["tsi_date_range"],
        "prc_change": analysis["prc_change"],
        "deviation": analysis["deviation"],
        "metrics": analysis["metrics"],
        "trend_whole": analysis["trend_whole"],
        "firstdate_whole": analysis["firstdate_whole"],
        "vit_whole": analysis["vit_whole"],
        "vit_period": analysis["vit_period"],
        "mosaic": analysis["mosaic"],
        "times_std": analysis["times_std"],
        "start_date": analysis["start_date"],
        "end_date": analysis["end_date"],
        "period_length": analysis["period_length"],
        "skip_months": analysis.get("skip_months", []),
    }

    advanced_params = {
        "process_folder": runtime["process_folder"],
        "force_dir": runtime["force_dir"],
        "force_ard_dir": runtime.get("force_ard_dir"),
        "force_mount_read_only": runtime.get("force_mount_read_only", False),
        "tsi_lst": runtime.get("tsi_lst"),
        "tss_lst": runtime.get("tss_lst"),
        "TSS_ABOVE_NOISE": filtering["tss_above_noise"],
        "TSS_BELOW_NOISE": filtering["tss_below_noise"],
        "Model": filtering["model"],
        "TSI_ABOVE_NOISE": filtering["tsi_above_noise"],
        "TSI_BELOW_NOISE": filtering["tsi_below_noise"],
        "hold": filtering["hold"],
        "TSS_NTHREAD_READ": performance["tss_nthread_read"],
        "TSS_NTHREAD_COMPUTE": performance["tss_nthread_compute"],
        "TSS_NTHREAD_WRITE": performance["tss_nthread_write"],
        "TSS_BLOCK_SIZE": performance["tss_block_size"],
        "TSI_NTHREAD_READ": performance["tsi_nthread_read"],
        "TSI_NTHREAD_COMPUTE": performance["tsi_nthread_compute"],
        "TSI_NTHREAD_WRITE": performance["tsi_nthread_write"],
        "TSI_BLOCK_SIZE": performance["tsi_block_size"],
    }

    return params, advanced_params
