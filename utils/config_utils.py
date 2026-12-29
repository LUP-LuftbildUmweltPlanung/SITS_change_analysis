import os
import json
import uuid
import copy
import shutil
import hashlib
import subprocess
from datetime import datetime, timezone
import yaml

from utils.forest_mask import require_forest_mask_config, forest_mask_hash

# Abschnitte, die Flächen bestimmen (config_id) bzw. Merkmale berechnen (features_id)
ID_SECTIONS = ("detection", "footprint")
CONFIG_SECTIONS = ("detection", "footprint", "features", "labels", "paths")
# diese Abschnitte müssen in einem vorhandenen Ausgabeordner identisch sein (labels/paths ändern keine Ergebnisse)
RESULT_SECTIONS = ("detection", "footprint", "features")
FIXED = {"confirm_n": 3, "reset_n": 3, "step_days": 10}  # im Code fest verdrahtet, siehe load_config


def _canonical(obj):
    """Normalisiert für das Hashing: Daten -> ISO-String, ganzzahlige Floats -> int, Schlüssel sortiert (Listenreihenfolge bleibt)."""
    if isinstance(obj, dict):
        return {str(k): _canonical(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
    if isinstance(obj, (list, tuple)):
        return [_canonical(v) for v in obj]
    if hasattr(obj, "isoformat"):
        return obj.isoformat()
    if isinstance(obj, float) and obj.is_integer():
        return int(obj)
    return obj


def _hash(config, sections):
    content = {s: _canonical(config.get(s)) for s in sections}
    if "footprint" in sections and config.get("derived"):
        content["derived"] = _canonical(config["derived"])   # SHA-256 der Waldmaske (load_config)
    text = json.dumps(content, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def config_id(config):
    """Erste 12 Hex-Zeichen von SHA-256 über die kanonisierten Abschnitte detection und footprint."""
    return _hash(config, ID_SECTIONS)


def features_id(config):
    """Erste 12 Hex-Zeichen von SHA-256 über den kanonisierten Abschnitt features."""
    return _hash(config, ("features",))


def state_id(config, model_sha256):
    """
    Erste 12 Hex-Zeichen von SHA-256 über den kanonisierten Abschnitt pixel_state (ohne enabled und model.path, beide ändern keine
    Ergebnisse) plus SHA-256 der Modelldatei. Die Flächen ändern sich durch pixel_state nicht, daher geht der Abschnitt nicht in
    config_id ein; Ausgaben liegen unter {out_root}/{config_id}/state/{state_id}/.
    """
    section = copy.deepcopy(config.get("pixel_state") or {})
    section.pop("enabled", None)
    (section.get("model") or {}).pop("path", None)
    text = json.dumps({"pixel_state": _canonical(section), "model_sha256": model_sha256}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def load_config(path):
    """
    Liest und prüft die YAML-Konfiguration. confirm_n, reset_n und step_days sind im Code fest (3, 3, 10):
    abweichende Werte brechen mit ValueError ab, statt still ignoriert zu werden.
    """
    with open(path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    missing = [s for s in CONFIG_SECTIONS if s not in config]
    if missing:
        raise ValueError(f"{path}: Abschnitte fehlen: {missing}")
    for key, value in FIXED.items():
        if config["detection"].get(key) != value:
            raise ValueError(f"{path}: detection.{key} = {config['detection'].get(key)!r}, im Code fest {value} "
                             f"(get_output_array_full/find_events/force_harmonic) - nicht änderbar.")
    if config["detection"].get("model") != "notrend":
        raise ValueError(f"{path}: detection.model muss 'notrend' sein.")
    if config["footprint"].get("neighborhood") not in (4, 8):
        raise ValueError(f"{path}: footprint.neighborhood muss 4 oder 8 sein.")
    if config["labels"].get("review_scope") not in ("all", "touching_reference"):
        raise ValueError(f"{path}: labels.review_scope muss 'all' oder 'touching_reference' sein.")
    fp = config["footprint"]
    q = fp.get("qualify") or {}
    if q.get("source") != "vit_thresholding" or q.get("scope") != "period_median":
        raise ValueError(f"{path}: footprint.qualify muss source: vit_thresholding und scope: period_median haben.")
    if not isinstance(q.get("max_value"), (int, float)) or isinstance(q.get("max_value"), bool) or not -200 <= q["max_value"] < 0:
        raise ValueError(f"{path}: footprint.qualify.max_value muss eine Zahl in [-200, 0) sein (vit_thresholding, Int16, Clip +-200).")
    ft = config["features"]
    if ft.get("perimeter_mode") != "4edges_incl_holes":
        raise ValueError(f"{path}: features.perimeter_mode = {ft.get('perimeter_mode')!r}, implementiert ist nur '4edges_incl_holes' "
                         f"(Pixelkanten zwischen Fläche und Nicht-Fläche, Löcher eingeschlossen).")
    hw = ft.get("history_windows_months")
    if not isinstance(hw, list) or not hw or any(not isinstance(w, int) or isinstance(w, bool) or w < 1 for w in hw):
        raise ValueError(f"{path}: features.history_windows_months muss eine Liste ganzer Zahlen >= 1 sein.")
    if not isinstance(ft.get("min_scenes_history"), int) or isinstance(ft.get("min_scenes_history"), bool) or ft["min_scenes_history"] < 1:
        raise ValueError(f"{path}: features.min_scenes_history muss eine ganze Zahl >= 1 sein.")
    if fp.get("lifetime_reference") not in ("entry_month", "first_detected"):
        raise ValueError(f"{path}: footprint.lifetime_reference muss 'entry_month' oder 'first_detected' sein.")
    k = q.get("min_consecutive_periods")
    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise ValueError(f"{path}: footprint.qualify.min_consecutive_periods muss eine ganze Zahl >= 1 sein (1 = keine Persistenz).")
    x = q.get("candidate_expiry_months", "fehlt")
    if x is not None and (not isinstance(x, int) or isinstance(x, bool) or x < 1):
        raise ValueError(f"{path}: footprint.qualify.candidate_expiry_months muss eine ganze Zahl >= 1 oder null (aus) sein.")
    ref = fp.get("forest_mask_ref")
    require_forest_mask_config(ref)
    if not isinstance(ref.get("use_in_force"), bool):
        raise ValueError(f"{path}: footprint.forest_mask_ref.use_in_force muss true oder false sein.")
    digest, manifest = forest_mask_hash(ref["path"])
    config["derived"] = {"forest_mask_sha256": digest, "forest_mask_files": [m["path"] for m in manifest] if len(manifest) > 1 else None}
    return _canonical(config)


def detection_params(config):
    """
    Parameter für force_harmonic/harmonic aus der Konfiguration (Konfiguration hat Vorrang vor harmonic_main.py).
    TSS_DATE_RANGE = footprint.start_date bis paths.replay_end, Perioden von start_date (YYYY-MM) bis zum Monat nach replay_end.
    """
    d, fp, paths = config["detection"], config["footprint"], config["paths"]
    start, end = str(fp["start_date"]), str(paths["replay_end"])
    end_month = datetime.strptime(end[:7], "%Y-%m")
    end_exclusive = datetime(end_month.year + (end_month.month == 12), end_month.month % 12 + 1, 1)
    params = {
        "TSS_DATE_RANGE": f"{start} {end}",
        "TSI_DATE_RANGE": f"{d['reference_period'][0]} {d['reference_period'][1]}",
        "prc_change": bool(d["prc_change"]),
        "times_std": d["times_std"],
        "start_date": start[:7],
        "end_date": end_exclusive.strftime("%Y-%m"),
        "period_length": 1,
        "skip_months": [],
        "extra_indices": list(d["extra_indices"]),
        "sigma_min": {k: v for k, v in (d["sigma_min"] or {}).items() if v is not None} or None,
        "min_scenes_current": d["min_scenes_current"],
        # Vorgeschichte-Raster (as-of, hist{W}_*): kommen aus features, damit Config und as-of-Raster zusammenpassen
        "history_windows": tuple(config["features"]["history_windows_months"]),
        "min_scenes_history": config["features"]["min_scenes_history"],
        # Waldmaske im FORCE-Lauf (force_harmonic); harmonic() ignoriert den Eintrag
        "forest_mask_ref": {k: fp["forest_mask_ref"].get(k) for k in ("path", "version", "reference_note", "use_in_force", "strict_coverage")},
    }
    return params, {"Model": d["model"]}


def _git_state(cwd):
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True, text=True, timeout=10)
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=cwd, capture_output=True, text=True, timeout=10)
        if commit.returncode != 0:
            return None
        return {"commit": commit.stdout.strip(), "dirty": bool(dirty.stdout.strip())}
    except (OSError, subprocess.SubprocessError):
        return None


def new_run_id():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:6]


def init_output_dir(config, config_path, input_paths=None, force_params=None, repo_dir="."):
    """
    Legt {out_root}/{config_id}/ an (config.yml = Kopie, provenance.json) und gibt (Ordner, run_id) zurück.
    Existiert der Ordner mit anderem Inhalt von detection/footprint/features, bricht der Lauf mit ValueError ab.
    Ein vorhandener Ordner mit gleicher Konfiguration wird weiterverwendet (Ergebnisse werden von den aufrufenden
    Funktionen nie überschrieben); die Provenance des Laufs steht dann in provenance_{run_id}.json.
    """
    cid = config_id(config)
    root = os.path.join(config["paths"]["out_root"], cid)
    run_id = new_run_id()
    config_copy = os.path.join(root, "config.yml")
    if os.path.exists(root):
        if not os.path.exists(config_copy):
            raise ValueError(f"{root} existiert ohne config.yml - bitte prüfen, nichts wird überschrieben.")
        with open(config_copy, "r", encoding="utf-8") as f:
            old = _canonical(yaml.safe_load(f))
        diff = [s for s in RESULT_SECTIONS if _canonical(old.get(s)) != _canonical(config.get(s))]
        if diff:
            raise ValueError(f"{root} existiert mit anderem Konfigurationsinhalt (Abschnitte: {diff}) - Abbruch, "
                             f"nichts wird überschrieben.")
        provenance_name = f"provenance_{run_id}.json"
    else:
        os.makedirs(root)
        shutil.copyfile(config_path, config_copy)
        provenance_name = "provenance.json"
    provenance = {
        "run_id": run_id,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config_id": cid,
        "features_id": features_id(config),
        "git": _git_state(repo_dir),
        "forest_mask": {**{k: config["footprint"]["forest_mask_ref"].get(k) for k in ("path", "version", "reference_note", "use_in_force")},
                        **(config.get("derived") or {})},
        "input_paths": input_paths or {},
        "force_params": force_params or {},
    }
    with open(os.path.join(root, provenance_name), "w", encoding="utf-8") as f:
        json.dump(provenance, f, indent=2, default=str)
    return root, run_id
