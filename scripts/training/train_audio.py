import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from data_classes.dataset import load_unified_split
from utils import load_config


FEATURE_SPECS = {
    "logmel_span": ("logmel", ["X_span"]),
    "logmel_full": ("logmel", ["X_full"]),
    "wav2vec2": ("wav2vec2", ["X_last_mean"]),
    "wav2vec2_rich": ("wav2vec2", ["X_last_mean", "X_last_std", "X_mid_mean"]),
    "hubert": ("hubert", ["X_last_mean"]),
    "hubert_rich": ("hubert", ["X_last_mean", "X_last_std", "X_mid_mean"]),
}

ST3_CLASSES = ["IMPconv", "IMPgen", "IMPcvrs"]


def load_audio_matrix(features_dir: Path, feature_key: str, df_ids: pd.Series) -> np.ndarray:
    file_prefix, arrays = FEATURE_SPECS[feature_key]
    npz_path = features_dir / f"{file_prefix}_train.npz"
    if not npz_path.exists():
        raise FileNotFoundError(
            f"File feature audio non trovato: {npz_path}. "
            f"Esegui prima: python -m scripts.preprocessing.extract_audio_features --features {file_prefix} --splits train"
        )

    data = np.load(npz_path, allow_pickle=False)
    npz_ids = [str(x) for x in data["ids"]]
    id_to_idx = {sid: i for i, sid in enumerate(npz_ids)}

    ordered_indices = []
    missing = []
    for sid in df_ids.astype(str):
        if sid not in id_to_idx:
            missing.append(sid)
        else:
            ordered_indices.append(id_to_idx[sid])
    if missing:
        raise KeyError(f"Mancano {len(missing)} ID in {npz_path} (es. {missing[:5]})")

    blocks = [data[arr_name][ordered_indices] for arr_name in arrays]
    X = np.concatenate(blocks, axis=1).astype(np.float32)
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)


def make_classifier(head: str, C: float, seed: int) -> Pipeline:
    if head == "logreg":
        clf = LogisticRegression(
            C=C,
            max_iter=2000,
            random_state=seed,
            class_weight="balanced",
        )
    elif head == "mlp":
        clf = MLPClassifier(
            hidden_layer_sizes=(128,),
            activation="relu",
            alpha=1.0,
            learning_rate_init=1e-3,
            max_iter=300,
            random_state=seed,
        )
    else:
        raise ValueError(f"Head non supportata: {head}")

    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", clf),
    ])


def get_prob_for_class(probs: np.ndarray, classes: np.ndarray, target) -> np.ndarray:
    cls_list = list(classes)
    if target not in cls_list:
        return np.zeros(len(probs), dtype=np.float64)
    return probs[:, cls_list.index(target)]


def update_metrics_summary(metrics_path: Path, exp_name: str, fold_rows: list[dict]) -> None:
    cols = ["timestamp", "experiment", "modality", "fold", "st1_f1", "st2_f1", "st3_f1", "macro_f1_avg"]
    new_df = pd.DataFrame(fold_rows)[cols]

    if metrics_path.exists():
        old_df = pd.read_csv(metrics_path)
        old_df = old_df[old_df["experiment"] != exp_name]
        out_df = pd.concat([old_df, new_df], ignore_index=True)
    else:
        out_df = new_df

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(metrics_path, index=False)


def run_experiment(
    df: pd.DataFrame,
    folds: dict,
    features_dir: Path,
    results_dir: Path,
    feature_key: str,
    head: str,
    C: float,
    seed: int,
) -> None:
    exp_name = f"audio_{feature_key}_{head}"
    X_all = load_audio_matrix(features_dir, feature_key, df["id"])
    print(f"\n================ {exp_name} | X={X_all.shape} ================")

    id_series = df["id"].astype(str)
    oof_records = []
    fold_metrics = []
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    for fold_idx in range(len(folds)):
        fold_key = f"fold_{fold_idx}"
        finfo = folds[fold_key]
        train_ids = set(str(x) for x in finfo["train_ids"])
        val_key = "val_ids" if "val_ids" in finfo else ("valid_ids" if "valid_ids" in finfo else "test_ids")
        val_ids = set(str(x) for x in finfo[val_key])

        tr_mask = id_series.isin(train_ids).values
        va_mask = id_series.isin(val_ids).values

        df_tr = df[tr_mask]
        df_va = df[va_mask]
        X_tr = X_all[tr_mask]
        X_va = X_all[va_mask]

        # --- ST1: tutti gli esempi ---
        y_st1_tr = df_tr["st1_label"].astype(int).values
        y_st1_va = df_va["st1_label"].astype(int).values
        clf_st1 = make_classifier(head, C, seed + fold_idx)
        clf_st1.fit(X_tr, y_st1_tr)
        st1_pred = clf_st1.predict(X_va).astype(int)
        st1_prob_1 = get_prob_for_class(clf_st1.predict_proba(X_va), clf_st1.classes_, 1)
        st1_f1 = f1_score(y_st1_va, st1_pred, average="macro", zero_division=0)

        # --- ST2: solo impliciti (st1_label == 1) ---
        st2_tr_mask = (df_tr["st1_label"].astype(int) == 1).values
        st2_va_mask = (df_va["st1_label"].astype(int) == 1).values
        clf_st2 = make_classifier(head, C, seed + 100 + fold_idx)
        clf_st2.fit(X_tr[st2_tr_mask], df_tr.loc[st2_tr_mask, "st2_label"].astype(str).values)
        st2_pred_all = clf_st2.predict(X_va)
        st2_prob_imp_all = get_prob_for_class(clf_st2.predict_proba(X_va), clf_st2.classes_, "IMP")
        st2_f1 = f1_score(
            df_va.loc[st2_va_mask, "st2_label"].astype(str).values,
            st2_pred_all[st2_va_mask],
            labels=["PPP", "IMP"],
            average="macro",
            zero_division=0,
        )

        # --- ST3: solo implicature (st2_label == "IMP") ---
        st3_tr_mask = (df_tr["st2_label"].astype(str) == "IMP").values
        st3_va_mask = (df_va["st2_label"].astype(str) == "IMP").values
        clf_st3 = make_classifier(head, C, seed + 200 + fold_idx)
        clf_st3.fit(X_tr[st3_tr_mask], df_tr.loc[st3_tr_mask, "st3_label"].astype(str).values)
        st3_pred_all = clf_st3.predict(X_va)
        st3_probs_all = clf_st3.predict_proba(X_va)
        st3_prob_conv = get_prob_for_class(st3_probs_all, clf_st3.classes_, "IMPconv")
        st3_prob_gen = get_prob_for_class(st3_probs_all, clf_st3.classes_, "IMPgen")
        st3_prob_cvrs = get_prob_for_class(st3_probs_all, clf_st3.classes_, "IMPcvrs")
        st3_f1 = f1_score(
            df_va.loc[st3_va_mask, "st3_label"].astype(str).values,
            st3_pred_all[st3_va_mask],
            labels=ST3_CLASSES,
            average="macro",
            zero_division=0,
        )

        avg_f1 = float(np.mean([st1_f1, st2_f1, st3_f1]))
        print(
            f"  Fold {fold_idx} | ST1={st1_f1:.4f} | ST2={st2_f1:.4f} | "
            f"ST3={st3_f1:.4f} | AVG={avg_f1:.4f}"
        )

        fold_metrics.append({
            "timestamp": timestamp,
            "experiment": exp_name,
            "modality": "audio",
            "fold": fold_idx,
            "st1_f1": round(st1_f1, 6),
            "st2_f1": round(st2_f1, 6),
            "st3_f1": round(st3_f1, 6),
            "macro_f1_avg": round(avg_f1, 6),
        })

        for i, (_, row) in enumerate(df_va.iterrows()):
            oof_records.append({
                "id": str(row["id"]),
                "fold": fold_idx,
                "st1_gold": int(row["st1_label"]),
                "st1_pred": int(st1_pred[i]),
                "st1_prob_1": float(st1_prob_1[i]),
                "st2_gold": row["st2_label"],
                "st2_pred": st2_pred_all[i],
                "st2_prob_IMP": float(st2_prob_imp_all[i]),
                "st3_gold": row["st3_label"],
                "st3_pred": st3_pred_all[i],
                "st3_prob_IMPconv": float(st3_prob_conv[i]),
                "st3_prob_IMPgen": float(st3_prob_gen[i]),
                "st3_prob_IMPcvrs": float(st3_prob_cvrs[i]),
            })

    mean_st1 = float(np.mean([r["st1_f1"] for r in fold_metrics]))
    mean_st2 = float(np.mean([r["st2_f1"] for r in fold_metrics]))
    mean_st3 = float(np.mean([r["st3_f1"] for r in fold_metrics]))
    mean_avg = float(np.mean([r["macro_f1_avg"] for r in fold_metrics]))
    print(
        f"  --> MEAN 5-FOLD | ST1={mean_st1:.4f} | ST2={mean_st2:.4f} | "
        f"ST3={mean_st3:.4f} | AVG={mean_avg:.4f}"
    )

    fold_metrics.append({
        "timestamp": timestamp,
        "experiment": exp_name,
        "modality": "audio",
        "fold": "mean_5fold",
        "st1_f1": round(mean_st1, 6),
        "st2_f1": round(mean_st2, 6),
        "st3_f1": round(mean_st3, 6),
        "macro_f1_avg": round(mean_avg, 6),
    })

    pred_dir = results_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    oof_df = pd.DataFrame(oof_records)
    oof_path = pred_dir / f"oof_{exp_name}.csv"
    oof_df.to_csv(oof_path, index=False)

    update_metrics_summary(results_dir / "metrics_summary.csv", exp_name, fold_metrics)
    print(f"  Salvati OOF in {oof_path} e metriche in {results_dir / 'metrics_summary.csv'}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--features",
        nargs="+",
        default=["logmel_span", "wav2vec2", "hubert"],
        choices=list(FEATURE_SPECS.keys()),
        help="Rappresentazioni audio da valutare in 5-fold CV",
    )
    parser.add_argument(
        "--head",
        default="logreg",
        choices=["logreg", "mlp"],
        help="Classificatore sopra le feature/embedding audio",
    )
    parser.add_argument(
        "--C",
        type=float,
        default=0.1,
        help="Parametro di regolarizzazione C per LogisticRegression",
    )
    args = parser.parse_args()

    cfg = load_config()
    seed = int(cfg["seed"])
    features_dir = Path(cfg["audio"]["features_dir"])
    results_dir = Path(cfg["paths"]["results_dir"])

    df = load_unified_split("train").reset_index(drop=True)
    with open(cfg["paths"]["folds_file"], "r", encoding="utf-8") as f:
        folds = json.load(f)

    for feat_key in args.features:
        run_experiment(df, folds, features_dir, results_dir, feat_key, args.head, args.C, seed)


if __name__ == "__main__":
    main()