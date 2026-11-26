"""Package the selected model into a self-contained serving bundle.

The bundle (models/serving/) holds the model file, the feature spec and a
metadata.json with the decision threshold and lineage. It is a DVC output, so
CI can `dvc pull export` it from S3 and bake it into the API image.
"""
from __future__ import annotations

import shutil
from datetime import datetime, timezone

from src.common import ROOT, data_version, get_logger, git_commit, load_json, load_params, save_json

log = get_logger("export")
OUT_DIR = ROOT / "models/serving"
MODEL_FILES = {"lightgbm": "model.joblib", "catboost": "model.cbm"}


def main() -> None:
    params = load_params()
    evaluation = load_json(ROOT / "metrics/evaluation.json")
    registry = load_json(ROOT / "reports/registry.json")
    role = evaluation["selected"]
    info = evaluation["models"][role]
    framework = info["framework"]

    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True)
    model_file = MODEL_FILES[framework]
    shutil.copy(ROOT / "models" / role / model_file, OUT_DIR / model_file)
    shutil.copy(ROOT / params["data"]["processed_dir"] / "feature_spec.json", OUT_DIR / "feature_spec.json")

    reg = registry["versions"][role]
    save_json(
        {
            "framework": framework,
            "model_file": model_file,
            "threshold": info["threshold"],
            "registered_model": registry["registered_model"],
            "registered_version": str(reg["version"]),
            "alias": reg["alias"],
            "mlflow_run_id": info["run_id"],
            "data_version": data_version(params["data"]["raw_path"]),
            "git_commit": git_commit(),
            "test_metrics": {k: round(info["test"][k], 4) for k in ("f1", "recall", "precision", "roc_auc", "pr_auc")},
            "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        },
        OUT_DIR / "metadata.json",
    )
    log.info("Exported %s (%s, registry v%s @%s) to %s", role, framework, reg["version"], reg["alias"], OUT_DIR)


if __name__ == "__main__":
    main()
