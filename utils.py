import csv
import json
import random
from datetime import datetime
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
import yaml


def load_config(config_path: str = "config/config.yaml") -> dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def read_impols_csv(filepath: str | Path) -> pd.DataFrame:
    """Legge i CSV del dataset rilevando automaticamente il separatore (\t, ; oppure ,)."""
    with open(filepath, "r", encoding="utf-8") as f:
        header = f.readline()

    for sep in ["\t", ";", ","]:
        if sep in header:
            return pd.read_csv(filepath, sep=sep)
    return pd.read_csv(filepath)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def save_json(data: dict[str, Any], filepath: str | Path) -> None:
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def log_metrics_to_csv(
    experiment_name: str,
    modality: str,
    eval_mode: str,
    fold: str | int,
    metrics: dict[str, float],
    csv_path: str | Path = "results/metrics_summary.csv",
) -> None:
    """Aggiunge una riga con le metriche dell'esperimento in results/metrics_summary.csv."""
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    row = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "experiment": experiment_name,
        "modality": modality,
        "eval_mode": eval_mode,
        "fold": str(fold),
        "st1_f1": round(metrics.get("st1_f1", 0.0), 4),
        "st2_f1": round(metrics.get("st2_f1", 0.0), 4),
        "st3_f1": round(metrics.get("st3_f1", 0.0), 4),
        "macro_f1_avg": round(metrics.get("macro_f1_avg", 0.0), 4),
    }

    file_exists = path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)