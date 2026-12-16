import json
import random
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml


def load_config(config_path: str = "config/config.yaml") -> dict[str, Any]:
    """Carica il file di configurazione YAML del progetto."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def read_impols_csv(filepath: str | Path) -> pd.DataFrame:
    """Legge i CSV del dataset rilevando automaticamente il separatore."""
    with open(filepath, "r", encoding="utf-8") as f:
        header = f.readline()

    for sep in ["\t", ";", ","]:
        if sep in header:
            return pd.read_csv(filepath, sep=sep)
    return pd.read_csv(filepath)


def set_seed(seed: int = 42) -> None:
    """Fissa i seed di Python, NumPy e PyTorch per rendere riproducibili gli esperimenti."""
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
    """Salva un dizionario in formato JSON creando le cartelle se mancanti."""
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def log_metrics_to_csv(
    modello: str,
    famiglia: str,
    fold: str | int,
    metrics: dict[str, float],
    csv_path: str | Path = "results/metrics_summary.csv",
) -> None:
    """Salva o aggiorna una riga di metriche in CSV senza creare duplicati."""
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    row = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "modello": modello,
        "famiglia": famiglia,
        "fold": str(fold),
        "st1_f1": round(metrics.get("st1_f1", 0.0), 4),
        "st2_f1": round(metrics.get("st2_f1", 0.0), 4),
        "st3_f1": round(metrics.get("st3_f1", 0.0), 4),
        "macro_f1_avg": round(metrics.get("macro_f1_avg", 0.0), 4),
    }

    if path.exists():
        df_existing = pd.read_csv(path).rename(
            columns={"experiment": "modello", "modality": "famiglia"}
        )
        # Rimuove l'eventuale riga precedente dello stesso modello/famiglia/fold prima di accodare quella nuova
        mask = (
            (df_existing["modello"] == row["modello"])
            & (df_existing["famiglia"] == row["famiglia"])
            & (df_existing["fold"].astype(str) == row["fold"])
        )
        df_existing = df_existing[~mask]
        df_out = pd.concat([df_existing, pd.DataFrame([row])], ignore_index=True)
    else:
        df_out = pd.DataFrame([row])

    df_out.to_csv(path, index=False)