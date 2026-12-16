import os

os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["HF_HUB_VERBOSITY"] = "error"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import argparse
from functools import partial
import gc
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from transformers.utils import logging as hf_logging

from data_classes.dataset import (
    IMPOLSTextDataset,
    ST2_ID2LABEL,
    ST3_ID2LABEL,
    collate_impols_batch,
    load_unified_split,
)
from model_classes.transformer_models import SpanAwareMultiTaskModel, SpanAwareSingleTaskModel
from utils import load_config, log_metrics_to_csv, set_seed

logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
hf_logging.set_verbosity_error()
hf_logging.disable_progress_bar()


def get_device(requested: str = "cpu") -> torch.device:
    """Seleziona il device di calcolo."""
    if requested == "cpu":
        torch.set_num_threads(4)
        return torch.device("cpu")
    if requested == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    torch.set_num_threads(4)
    return torch.device("cpu")


def clear_device_cache(device: torch.device) -> None:
    """Libera memoria RAM e cache GPU/MPS tra un modello e l'altro."""
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()


def prob_to_logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Converte probabilità binarie p in log-odds log(p / (1 - p))."""
    p_clip = np.clip(p, eps, 1.0 - eps)
    return np.log(p_clip / (1.0 - p_clip))


def probs_to_log(probs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Converte probabilità multiclasse in log-probabilità."""
    return np.log(np.clip(probs, eps, 1.0 - eps))


def format_exp_name(exp_name: str) -> str:
    """Converte i nomi estesi con '__' in un formato compatto (es. mm_late_stack_umberto_hubert)."""
    if "__" in exp_name:
        left, right = exp_name.split("__", 1)
        parts = left.split("_")
        prefix = "_".join(parts[:3])
        text_part = parts[3] if len(parts) > 3 else ""
        audio_part = right.replace("audio_", "").replace("_logreg", "")
        return f"{prefix}_{text_part}_{audio_part}"
    return exp_name


def select_best_models_from_cv(metrics_path: Path) -> dict[str, tuple[str, float]]:
    """
    Legge results/metrics_summary.csv e seleziona automaticamente il miglior modello
    in 5-fold CV (macro_f1_avg) per ciascuna delle quattro famiglie di esperimenti.
    """
    if not metrics_path.exists():
        raise FileNotFoundError(f"File delle metriche CV non trovato: {metrics_path}")

    df_m = pd.read_csv(metrics_path)
    df_mean = df_m[df_m["fold"].astype(str) == "mean_5fold"].copy()
    if df_mean.empty:
        raise ValueError("Nessuna riga 'mean_5fold' trovata in metrics_summary.csv.")

    subsets = {
        "Single-Task": df_mean[
            (df_mean["modality"] == "text") & (df_mean["experiment"].str.endswith("_singletask"))
        ],
        "Multi-Task": df_mean[
            (df_mean["modality"] == "text") & (df_mean["experiment"].str.endswith("_multitask"))
        ],
        "Audio-Only": df_mean[df_mean["modality"] == "audio"],
        "Multimodal": df_mean[df_mean["modality"] == "multimodal"],
    }

    selected: dict[str, tuple[str, float]] = {}
    print("Selezione automatica da 5-FOLD CV")
    for family_name, sub in subsets.items():
        if sub.empty:
            raise ValueError(f"Nessun esperimento trovato in CV per la famiglia '{family_name}'.")
        best_row = sub.sort_values("macro_f1_avg", ascending=False).iloc[0]
        exp_name = str(best_row["experiment"])
        cv_score = float(best_row["macro_f1_avg"])
        selected[family_name] = (exp_name, cv_score)
        print(f"  - {family_name:<12} -> {format_exp_name(exp_name)} (CV AVG F1 = {cv_score:.4f})")
    return selected


def load_cached_test_probs(
    exp_name: str,
    df_test: pd.DataFrame,
    results_dir: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Ricarica le probabilità già calcolate se il file results/predictions/test_<exp>.csv esiste."""
    pred_path = results_dir / "predictions" / f"test_{exp_name}.csv"
    if not pred_path.exists():
        return None
    df_p = pd.read_csv(pred_path)
    if len(df_p) != len(df_test) or not (df_p["id"].astype(str).values == df_test["id"].astype(str).values).all():
        return None

    p1 = np.column_stack([1.0 - df_p["st1_prob_1"].values, df_p["st1_prob_1"].values])
    p2 = np.column_stack([1.0 - df_p["st2_prob_IMP"].values, df_p["st2_prob_IMP"].values])
    p3 = df_p[["st3_prob_IMPconv", "st3_prob_IMPgen", "st3_prob_IMPcvrs"]].values
    return p1, p2, p3


def evaluate_and_save_test(
    exp_name: str,
    modality: str,
    df_test: pd.DataFrame,
    p1: np.ndarray,
    p2: np.ndarray,
    p3: np.ndarray,
    results_dir: Path,
) -> dict[str, float]:
    """Calcola le Macro-F1 sui 3 subtask del test set, salva predizioni e metriche."""
    st1_pred = p1.argmax(axis=1)
    st2_pred = np.array([ST2_ID2LABEL[i] for i in p2.argmax(axis=1)])
    st3_pred = np.array([ST3_ID2LABEL[i] for i in p3.argmax(axis=1)])

    # Maschere gerarchiche sui veri esempi applicabili di ST2 e ST3
    mask_st2 = (df_test["st1_label"] == 1).values
    mask_st3 = (df_test["st2_label"] == "IMP").values

    f1_st1 = f1_score(df_test["st1_label"], st1_pred, average="macro")
    f1_st2 = f1_score(df_test.loc[mask_st2, "st2_label"], st2_pred[mask_st2], average="macro")
    f1_st3 = f1_score(df_test.loc[mask_st3, "st3_label"], st3_pred[mask_st3], average="macro")
    metrics = {
        "st1_f1": float(f1_st1),
        "st2_f1": float(f1_st2),
        "st3_f1": float(f1_st3),
        "macro_f1_avg": float(np.mean([f1_st1, f1_st2, f1_st3])),
    }

    # Salva le metriche in un file dedicato al test set (separato dalla CV)
    log_metrics_to_csv(
        exp_name,
        modality,
        "test_ensemble",
        metrics,
        csv_path=results_dir / "test_metrics_summary.csv",
    )

    # Salva le predizioni dettagliate sul test set nello stesso formato degli OOF
    pred_df = pd.DataFrame({
        "id": df_test["id"].values,
        "st1_gold": df_test["st1_label"].values,
        "st1_pred": st1_pred.astype(int),
        "st1_prob_1": p1[:, 1].astype(float),
        "st2_gold": df_test["st2_label"].values,
        "st2_pred": st2_pred,
        "st2_prob_IMP": p2[:, 1].astype(float),
        "st3_gold": df_test["st3_label"].values,
        "st3_pred": st3_pred,
        "st3_prob_IMPconv": p3[:, 0].astype(float),
        "st3_prob_IMPgen": p3[:, 1].astype(float),
        "st3_prob_IMPcvrs": p3[:, 2].astype(float),
    })
    pred_dir = results_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    pred_df.to_csv(pred_dir / f"test_{exp_name}.csv", index=False)

    return metrics


@torch.no_grad()
def predict_text_ensemble(
    backbone_key: str,
    arch: str,
    df_test: pd.DataFrame,
    cfg: dict,
    device: torch.device,
    batch_size: int = 16,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Carica i 5 checkpoint del modello testuale selezionato e media le probabilità sul test set."""
    model_name = cfg["models"]["bert_name"] if backbone_key == "bert" else cfg["models"]["umberto_name"]
    exp_name = f"{backbone_key}_{arch}"
    ckpt_dir = Path(cfg["paths"]["checkpoints_dir"]) / exp_name
    n_splits = int(cfg["cv"]["n_splits"])

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    start_tok = cfg["models"]["span_start_token"]
    end_tok = cfg["models"]["span_end_token"]
    tokenizer.add_special_tokens({"additional_special_tokens": [start_tok, end_tok]})
    start_id = tokenizer.convert_tokens_to_ids(start_tok)
    end_id = tokenizer.convert_tokens_to_ids(end_tok)

    max_len = int(cfg["models"]["max_length"])
    test_ds = IMPOLSTextDataset(df_test, tokenizer, max_len, start_tok)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    collate_fn = partial(collate_impols_batch, pad_token_id=pad_id)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    p1_folds, p2_folds, p3_folds = [], [], []

    for fold_idx in range(n_splits):
        ckpt_path = ckpt_dir / f"fold_{fold_idx}.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint mancante: {ckpt_path}")

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)

        if arch == "singletask":
            fold_probs = {}
            for task_key, n_cls in [("st1", 2), ("st2", 2), ("st3", 3)]:
                model = SpanAwareSingleTaskModel(model_name, len(tokenizer), start_id, end_id, n_cls)
                model.load_state_dict(ckpt[task_key])
                model.to(device)
                model.eval()

                task_p = []
                for batch in test_loader:
                    logits = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
                    task_p.append(torch.softmax(logits, dim=-1).cpu().numpy())
                fold_probs[task_key] = np.vstack(task_p)
                del model
                clear_device_cache(device)

            p1_folds.append(fold_probs["st1"])
            p2_folds.append(fold_probs["st2"])
            p3_folds.append(fold_probs["st3"])
        else:
            model = SpanAwareMultiTaskModel(model_name, len(tokenizer), start_id, end_id)
            model.load_state_dict(ckpt)
            model.to(device)
            model.eval()

            b1, b2, b3 = [], [], []
            for batch in test_loader:
                l1, l2, l3 = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
                b1.append(torch.softmax(l1, dim=-1).cpu().numpy())
                b2.append(torch.softmax(l2, dim=-1).cpu().numpy())
                b3.append(torch.softmax(l3, dim=-1).cpu().numpy())

            p1_folds.append(np.vstack(b1))
            p2_folds.append(np.vstack(b2))
            p3_folds.append(np.vstack(b3))
            del model
            clear_device_cache(device)

        del ckpt
        clear_device_cache(device)

    return (
        np.mean(p1_folds, axis=0),
        np.mean(p2_folds, axis=0),
        np.mean(p3_folds, axis=0),
    )


def resolve_audio_npz(proc_dir: Path, audio_prefix: str, split: str) -> Path:
    """Individua il file .npz delle feature audio in data/processed/audio_features (o data/processed)."""
    search_dirs = [proc_dir / "audio_features", proc_dir]
    for d in search_dirs:
        if not d.exists():
            continue
        exact = d / f"{audio_prefix}_{split}.npz"
        if exact.exists():
            return exact
        matches = sorted(d.glob(f"*{audio_prefix}*{split}*.npz"))
        if matches:
            return matches[0]
        fallback = sorted(d.glob(f"*{audio_prefix}*.npz"))
        if len(fallback) == 1:
            return fallback[0]
    raise FileNotFoundError(f"File feature audio non trovato per '{audio_prefix}' ({split}) in {search_dirs}")


def load_aligned_audio_features(npz_path: Path, target_ids: pd.Series) -> np.ndarray:
    """Carica le feature audio estratte da file .npz e le allinea all'ordine esatto degli ID."""
    data = np.load(npz_path, allow_pickle=False)
    id_key = "ids" if "ids" in data else "id"
    ids = [str(i) for i in data[id_key].tolist()]

    if "X" in data:
        mat = data["X"]
    elif "features" in data:
        mat = data["features"]
    elif "embeddings" in data:
        mat = data["embeddings"]
    elif "full" in data and "span" in data:
        mat = np.hstack([data["full"], data["span"]])
    else:
        feat_keys = [k for k in data.files if k != id_key and data[k].ndim == 2]
        if not feat_keys:
            raise KeyError(f"Chiavi non riconosciute in {npz_path}: {list(data.files)}")
        mat = data[feat_keys[0]]

    id_to_row = {uid: idx for idx, uid in enumerate(ids)}
    aligned_rows = [mat[id_to_row[str(uid)]] for uid in target_ids]
    return np.asarray(aligned_rows, dtype=np.float32)


def predict_audio_ensemble(
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    folds: dict,
    cfg: dict,
    audio_prefix: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Addestra i 5 classificatori audio sui fold di training e media le probabilità sul test set."""
    proc_dir = Path(cfg["paths"]["processed_dir"])
    train_npz = resolve_audio_npz(proc_dir, audio_prefix, "train")
    test_npz = resolve_audio_npz(proc_dir, audio_prefix, "test")

    X_train_all = load_aligned_audio_features(train_npz, df_train["id"])
    X_test_all = load_aligned_audio_features(test_npz, df_test["id"])

    seed = int(cfg["seed"])
    n_splits = int(cfg["cv"]["n_splits"])
    p1_folds, p2_folds, p3_folds = [], [], []

    for fold_idx in range(n_splits):
        train_ids = set(folds[f"fold_{fold_idx}"]["train_ids"])
        tr_mask = df_train["id"].isin(train_ids).values

        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_train_all[tr_mask])
        X_te = scaler.transform(X_test_all)
        sub_df = df_train.loc[tr_mask].reset_index(drop=True)

        # ST1
        clf1 = LogisticRegression(C=0.1, max_iter=1000, class_weight="balanced", random_state=seed)
        clf1.fit(X_tr, sub_df["st1_label"])
        p1_folds.append(clf1.predict_proba(X_te))

        # ST2 (solo esempi impliciti)
        m2 = (sub_df["st1_label"] == 1).values
        clf2 = LogisticRegression(C=0.1, max_iter=1000, class_weight="balanced", random_state=seed)
        clf2.fit(X_tr[m2], sub_df.loc[m2, "st2_label"])
        p2_raw = clf2.predict_proba(X_te)
        idx_imp = list(clf2.classes_).index("IMP")
        p2_folds.append(np.column_stack([1.0 - p2_raw[:, idx_imp], p2_raw[:, idx_imp]]))

        # ST3 (solo implicature)
        m3 = (sub_df["st2_label"] == "IMP").values
        clf3 = LogisticRegression(C=0.1, max_iter=1000, class_weight="balanced", random_state=seed)
        clf3.fit(X_tr[m3], sub_df.loc[m3, "st3_label"])
        p3_raw = clf3.predict_proba(X_te)
        c3 = list(clf3.classes_)
        p3_folds.append(np.column_stack([
            p3_raw[:, c3.index("IMPconv")],
            p3_raw[:, c3.index("IMPgen")],
            p3_raw[:, c3.index("IMPcvrs")],
        ]))

    return (
        np.mean(p1_folds, axis=0),
        np.mean(p2_folds, axis=0),
        np.mean(p3_folds, axis=0),
    )


def predict_late_stacking_ensemble(
    folds: dict,
    cfg: dict,
    text_test_probs: tuple[np.ndarray, np.ndarray, np.ndarray],
    audio_test_probs: tuple[np.ndarray, np.ndarray, np.ndarray],
    text_oof_name: str,
    audio_oof_name: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Addestra i 5 meta-learner (LogisticRegression) sui logit OOF di testo e audio
    e combina le rispettive probabilità predette sul test set.
    """
    pred_dir = Path(cfg["paths"]["results_dir"]) / "predictions"
    oof_t = pd.read_csv(pred_dir / f"oof_{text_oof_name}.csv")
    oof_a = pd.read_csv(pred_dir / f"oof_{audio_oof_name}.csv")

    oof_t["id"] = oof_t["id"].astype(str)
    oof_a["id"] = oof_a["id"].astype(str)
    oof = oof_t.merge(oof_a, on=["id", "fold", "st1_gold", "st2_gold", "st3_gold"], suffixes=("_t", "_a"))

    # Costruisce le meta-feature OOF (logit per task binari, log-probabilità per ST3)
    X_oof_st1 = np.column_stack([
        prob_to_logit(oof["st1_prob_1_t"].values),
        prob_to_logit(oof["st1_prob_1_a"].values),
    ])
    X_oof_st2 = np.column_stack([
        prob_to_logit(oof["st2_prob_IMP_t"].values),
        prob_to_logit(oof["st2_prob_IMP_a"].values),
    ])
    st3_cols_t = ["st3_prob_IMPconv_t", "st3_prob_IMPgen_t", "st3_prob_IMPcvrs_t"]
    st3_cols_a = ["st3_prob_IMPconv_a", "st3_prob_IMPgen_a", "st3_prob_IMPcvrs_a"]
    X_oof_st3 = np.hstack([
        probs_to_log(oof[st3_cols_t].values),
        probs_to_log(oof[st3_cols_a].values),
    ])

    # Costruisce le corrispondenti meta-feature sul test set
    t_p1, t_p2, t_p3 = text_test_probs
    a_p1, a_p2, a_p3 = audio_test_probs

    X_test_st1 = np.column_stack([prob_to_logit(t_p1[:, 1]), prob_to_logit(a_p1[:, 1])])
    X_test_st2 = np.column_stack([prob_to_logit(t_p2[:, 1]), prob_to_logit(a_p2[:, 1])])
    X_test_st3 = np.hstack([probs_to_log(t_p3), probs_to_log(a_p3)])

    seed = int(cfg["seed"])
    n_splits = int(cfg["cv"]["n_splits"])
    p1_folds, p2_folds, p3_folds = [], [], []

    for fold_idx in range(n_splits):
        train_ids = set(folds[f"fold_{fold_idx}"]["train_ids"])
        tr_mask = oof["id"].isin(train_ids).values

        # Meta-learner ST1
        sc1 = StandardScaler()
        meta1 = LogisticRegression(C=0.5, max_iter=1000, class_weight="balanced", random_state=seed)
        meta1.fit(sc1.fit_transform(X_oof_st1[tr_mask]), oof.loc[tr_mask, "st1_gold"].astype(int))
        p1_folds.append(meta1.predict_proba(sc1.transform(X_test_st1)))

        # Meta-learner ST2 (solo sui veri impliciti del training)
        m2 = tr_mask & (oof["st1_gold"] == 1).values
        sc2 = StandardScaler()
        meta2 = LogisticRegression(C=0.5, max_iter=1000, class_weight="balanced", random_state=seed)
        meta2.fit(sc2.fit_transform(X_oof_st2[m2]), oof.loc[m2, "st2_gold"])
        p2_raw = meta2.predict_proba(sc2.transform(X_test_st2))
        idx_imp = list(meta2.classes_).index("IMP")
        p2_folds.append(np.column_stack([1.0 - p2_raw[:, idx_imp], p2_raw[:, idx_imp]]))

        # Meta-learner ST3 (solo sulle vere implicature del training)
        m3 = tr_mask & (oof["st2_gold"] == "IMP").values
        sc3 = StandardScaler()
        meta3 = LogisticRegression(C=0.5, max_iter=1000, class_weight="balanced", random_state=seed)
        meta3.fit(sc3.fit_transform(X_oof_st3[m3]), oof.loc[m3, "st3_gold"])
        p3_raw = meta3.predict_proba(sc3.transform(X_test_st3))
        c3 = list(meta3.classes_)
        p3_folds.append(np.column_stack([
            p3_raw[:, c3.index("IMPconv")],
            p3_raw[:, c3.index("IMPgen")],
            p3_raw[:, c3.index("IMPcvrs")],
        ]))

    return (
        np.mean(p1_folds, axis=0),
        np.mean(p2_folds, axis=0),
        np.mean(p3_folds, axis=0),
    )


def main() -> None:
    """Seleziona automaticamente i migliori modelli dalla CV, li valuta sul test set e proclama il vincitore."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu", "mps", "auto"], default="cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    cfg = load_config()
    set_seed(int(cfg["seed"]))
    device = get_device(args.device)
    results_dir = Path(cfg["paths"]["results_dir"])

    # Azzera l'eventuale file precedente per evitare righe duplicate
    test_summary_csv = results_dir / "test_metrics_summary.csv"
    if test_summary_csv.exists():
        test_summary_csv.unlink()

    # 1. Legge metrics_summary.csv e seleziona automaticamente il migliore di ogni famiglia
    selected = select_best_models_from_cv(results_dir / "metrics_summary.csv")
    best_st_exp, _ = selected["Single-Task"]
    best_mt_exp, _ = selected["Multi-Task"]
    best_au_exp, _ = selected["Audio-Only"]
    best_mm_exp, _ = selected["Multimodal"]

    df_train = load_unified_split("train")
    df_test = load_unified_split("test")
    with open(cfg["paths"]["folds_file"], "r", encoding="utf-8") as f:
        folds = json.load(f)

    print(f"\nValutazione finale sul Test Set (N={len(df_test)}) | Device={device}\n")

    cached_probs: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    summary_rows = []

    # 2. Inferenza sul test set per il miglior Single-Task selezionato dalla CV
    print(f"[1/4] Inferenza 5-fold ensemble: {best_st_exp}...")
    probs_st = load_cached_test_probs(best_st_exp, df_test, results_dir)
    if probs_st is None:
        st_backbone = best_st_exp.split("_")[0]
        probs_st = predict_text_ensemble(st_backbone, "singletask", df_test, cfg, device, args.batch_size)
    else:
        print(f"      -> Ricaricate predizioni già salvate da test_{best_st_exp}.csv")
    cached_probs[best_st_exp] = probs_st
    m_st = evaluate_and_save_test(best_st_exp, "text", df_test, *probs_st, results_dir)
    summary_rows.append({"Famiglia": "Single-Task", "Modello": best_st_exp, **m_st})

    # 3. Inferenza sul test set per il miglior Multi-Task selezionato dalla CV
    print(f"[2/4] Inferenza 5-fold ensemble: {best_mt_exp}...")
    probs_mt = load_cached_test_probs(best_mt_exp, df_test, results_dir)
    if probs_mt is None:
        mt_backbone = best_mt_exp.split("_")[0]
        probs_mt = predict_text_ensemble(mt_backbone, "multitask", df_test, cfg, device, args.batch_size)
    else:
        print(f"      -> Ricaricate predizioni già salvate da test_{best_mt_exp}.csv")
    cached_probs[best_mt_exp] = probs_mt
    m_mt = evaluate_and_save_test(best_mt_exp, "text", df_test, *probs_mt, results_dir)
    summary_rows.append({"Famiglia": "Multi-Task", "Modello": best_mt_exp, **m_mt})

    # 4. Inferenza sul test set per il miglior Audio-Only selezionato dalla CV
    print(f"[3/4] Inferenza 5-fold ensemble: {best_au_exp}...")
    au_prefix = best_au_exp.split("_")[1]
    cached_probs[best_au_exp] = predict_audio_ensemble(df_train, df_test, folds, cfg, audio_prefix=au_prefix)
    m_au = evaluate_and_save_test(best_au_exp, "audio", df_test, *cached_probs[best_au_exp], results_dir)
    summary_rows.append({"Famiglia": "Audio-Only", "Modello": best_au_exp, **m_au})

    # 5. Inferenza sul test set per il miglior Multimodale selezionato dalla CV
    clean_mm_exp = format_exp_name(best_mm_exp)
    print(f"[4/4] Inferenza 5-fold ensemble: {clean_mm_exp}...")
    if best_mm_exp.startswith("mm_late_stack_"):
        text_exp, audio_exp = best_mm_exp.removeprefix("mm_late_stack_").split("__")
        mm_probs = predict_late_stacking_ensemble(
            folds,
            cfg,
            text_test_probs=cached_probs[text_exp],
            audio_test_probs=cached_probs[audio_exp],
            text_oof_name=text_exp,
            audio_oof_name=audio_exp,
        )
    elif best_mm_exp.startswith("mm_late_blend_"):
        text_exp, audio_exp = best_mm_exp.removeprefix("mm_late_blend_").split("__")
        t_p1, t_p2, t_p3 = cached_probs[text_exp]
        a_p1, a_p2, a_p3 = cached_probs[audio_exp]
        mm_probs = (0.85 * t_p1 + 0.15 * a_p1, 0.85 * t_p2 + 0.15 * a_p2, 0.85 * t_p3 + 0.15 * a_p3)
    else:
        raise ValueError(f"Strategia multimodale non gestita automaticamente: {best_mm_exp}")

    # Rimuove l'eventuale file con il nome lungo generato al run precedente
    old_long_pred = results_dir / "predictions" / f"test_{best_mm_exp}.csv"
    if clean_mm_exp != best_mm_exp and old_long_pred.exists():
        old_long_pred.unlink()

    m_mm = evaluate_and_save_test(clean_mm_exp, "multimodal", df_test, *mm_probs, results_dir)
    summary_rows.append({"Famiglia": "Multimodal", "Modello": clean_mm_exp, **m_mm})

    # 6. Ordina i modelli in base alle prestazioni reali sul Test Set e proclama il vincitore
    summary_rows.sort(key=lambda r: r["macro_f1_avg"], reverse=True)
    winner = summary_rows[0]

    display_df = pd.DataFrame(summary_rows)
    for col in ["st1_f1", "st2_f1", "st3_f1", "macro_f1_avg"]:
        display_df[col] = display_df[col].map(lambda v: f"{v:.4f}")

    print("\nClassifica finale sul Test Set")
    print(display_df.to_string(index=False))
    print("-" * 72)
    print(
        f">>>Miglior modello sul Test Set: {winner['Modello']} ({winner['Famiglia']}) "
        f"| Macro-F1 AVG = {winner['macro_f1_avg']:.4f}"
    )
    print(f"Metriche salvate in: {test_summary_csv}")


if __name__ == "__main__":
    main()