import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import Normalizer
from data_classes.dataset import load_unified_split
from utils import load_config, log_metrics_to_csv, set_seed


def build_sparse_features(train_df: pd.DataFrame, val_df: pd.DataFrame):
    """Combina n-grammi di parole e sotto-parole (char_wb) distinguendo span e contesto."""
    vec_span_word = TfidfVectorizer(ngram_range=(1, 2), max_features=8000, sublinear_tf=True)
    vec_span_char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=10000, sublinear_tf=True)
    vec_left = TfidfVectorizer(ngram_range=(1, 2), max_features=5000, sublinear_tf=True)
    vec_ctx = TfidfVectorizer(ngram_range=(1, 2), max_features=10000, sublinear_tf=True)

    X_tr = hstack([
        vec_span_word.fit_transform(train_df["span_text"]),
        vec_span_char.fit_transform(train_df["span_text"]),
        vec_left.fit_transform(train_df["left_context"]),
        vec_ctx.fit_transform(train_df["text_marked"]),
    ]).tocsr()

    X_va = hstack([
        vec_span_word.transform(val_df["span_text"]),
        vec_span_char.transform(val_df["span_text"]),
        vec_left.transform(val_df["left_context"]),
        vec_ctx.transform(val_df["text_marked"]),
    ]).tocsr()

    return X_tr, X_va


def project_to_dense_300d(X_tr, X_va, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Proietta la matrice sparsa in uno spazio denso a 300 dimensioni normalizzato (similarità coseno)."""
    svd = TruncatedSVD(n_components=300, random_state=seed)
    norm = Normalizer(copy=False)
    Z_tr = norm.fit_transform(svd.fit_transform(X_tr))
    Z_va = norm.transform(svd.transform(X_va))
    return Z_tr, Z_va


def calibrate_st1_threshold(X_tr, train_df: pd.DataFrame, seed: int = 42) -> float:
    """Trova la soglia ottimale per ST1 tramite 3-fold inner CV sul solo training set."""
    inner_cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)
    oof_p1 = np.zeros(len(train_df))
    oof_st2 = np.empty(len(train_df), dtype=object)
    oof_st3 = np.empty(len(train_df), dtype=object)

    for in_tr, in_va in inner_cv.split(train_df, train_df["st1_label"], groups=train_df["speaker"]):
        sub_tr = train_df.iloc[in_tr]

        m1 = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)
        m1.fit(X_tr[in_tr], sub_tr["st1_label"])
        oof_p1[in_va] = m1.predict_proba(X_tr[in_va])[:, 1]

        mask2 = (sub_tr["st1_label"] == 1).values
        m2 = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)
        m2.fit(X_tr[in_tr][mask2], sub_tr.loc[mask2, "st2_label"])
        oof_st2[in_va] = m2.predict(X_tr[in_va])

        mask3 = (sub_tr["st2_label"] == "IMP").values
        m3 = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)
        m3.fit(X_tr[in_tr][mask3], sub_tr.loc[mask3, "st3_label"])
        oof_st3[in_va] = m3.predict(X_tr[in_va])

    gold_st2 = train_df["st2_label"].fillna("NONE").values
    gold_st3 = train_df["st3_label"].fillna("NONE").values

    best_thr, best_score = 0.50, -1.0
    for thr in np.linspace(0.35, 0.65, 13):
        pred1 = (oof_p1 >= thr).astype(int)
        pred2 = np.where(pred1 == 1, oof_st2, "NONE")
        pred3 = np.where((pred1 == 1) & (oof_st2 == "IMP"), oof_st3, "NONE")

        f1_1 = f1_score(train_df["st1_label"], pred1, average="macro")
        f1_2 = f1_score(gold_st2, pred2, labels=["IMP", "PPP"], average="macro", zero_division=0)
        f1_3 = f1_score(gold_st3, pred3, labels=["IMPconv", "IMPgen", "IMPcvrs"], average="macro", zero_division=0)
        avg = float(np.mean([f1_1, f1_2, f1_3]))
        if avg > best_score:
            best_score = avg
            best_thr = float(thr)

    return best_thr


def run_experiment(exp_name: str, use_dense_svd: bool, df: pd.DataFrame, folds: dict, cfg: dict) -> None:
    seed = cfg["seed"]
    oof_records = []
    oracle_scores, cascade_scores = [], []

    print(f"\n==================== {exp_name.upper()} ====================")
    for fold_idx in range(cfg["cv"]["n_splits"]):
        fold_data = folds[f"fold_{fold_idx}"]
        train_df = df[df["id"].isin(fold_data["train_ids"])].reset_index(drop=True)
        val_df = df[df["id"].isin(fold_data["val_ids"])].reset_index(drop=True)

        X_tr, X_va = build_sparse_features(train_df, val_df)
        if use_dense_svd:
            X_tr, X_va = project_to_dense_300d(X_tr, X_va, seed=seed)

        best_thr = calibrate_st1_threshold(X_tr, train_df, seed=seed)

        # Subtask 1
        clf1 = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)
        clf1.fit(X_tr, train_df["st1_label"])
        st1_prob = clf1.predict_proba(X_va)[:, 1]
        st1_pred = (st1_prob >= best_thr).astype(int)

        # Subtask 2
        mask_tr2 = (train_df["st1_label"] == 1).values
        clf2 = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)
        clf2.fit(X_tr[mask_tr2], train_df.loc[mask_tr2, "st2_label"])
        st2_pred_all = clf2.predict(X_va)

        # Subtask 3
        mask_tr3 = (train_df["st2_label"] == "IMP").values
        clf3 = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)
        clf3.fit(X_tr[mask_tr3], train_df.loc[mask_tr3, "st3_label"])
        st3_pred_all = clf3.predict(X_va)

        # Valutazione ORACLE
        mask_va2 = (val_df["st1_label"] == 1).values
        mask_va3 = (val_df["st2_label"] == "IMP").values
        f1_st1 = f1_score(val_df["st1_label"], st1_pred, average="macro")
        f1_st2_ora = f1_score(val_df.loc[mask_va2, "st2_label"], st2_pred_all[mask_va2], average="macro")
        f1_st3_ora = f1_score(val_df.loc[mask_va3, "st3_label"], st3_pred_all[mask_va3], average="macro")
        oracle_m = {
            "st1_f1": f1_st1,
            "st2_f1": f1_st2_ora,
            "st3_f1": f1_st3_ora,
            "macro_f1_avg": float(np.mean([f1_st1, f1_st2_ora, f1_st3_ora])),
        }
        oracle_scores.append(oracle_m)
        log_metrics_to_csv(exp_name, "text", "oracle", fold_idx, oracle_m)

        # Valutazione CASCADE
        st2_casc = np.where(st1_pred == 1, st2_pred_all, "NONE")
        st3_casc = np.where((st1_pred == 1) & (st2_pred_all == "IMP"), st3_pred_all, "NONE")
        f1_st2_casc = f1_score(
            val_df["st2_label"].fillna("NONE").values, st2_casc, labels=["IMP", "PPP"], average="macro", zero_division=0
        )
        f1_st3_casc = f1_score(
            val_df["st3_label"].fillna("NONE").values,
            st3_casc,
            labels=["IMPconv", "IMPgen", "IMPcvrs"],
            average="macro",
            zero_division=0,
        )
        cascade_m = {
            "st1_f1": f1_st1,
            "st2_f1": f1_st2_casc,
            "st3_f1": f1_st3_casc,
            "macro_f1_avg": float(np.mean([f1_st1, f1_st2_casc, f1_st3_casc])),
        }
        cascade_scores.append(cascade_m)
        log_metrics_to_csv(exp_name, "text", "cascade", fold_idx, cascade_m)

        print(
            f"Fold {fold_idx} (thr={best_thr:.2f}) | "
            f"Oracle Avg={oracle_m['macro_f1_avg']:.4f} (ST1={f1_st1:.4f}, ST2={f1_st2_ora:.4f}, ST3={f1_st3_ora:.4f}) | "
            f"Cascade Avg={cascade_m['macro_f1_avg']:.4f}"
        )

        for i, row in val_df.iterrows():
            oof_records.append({
                "id": row["id"],
                "fold": fold_idx,
                "st1_gold": row["st1_label"],
                "st1_pred": int(st1_pred[i]),
                "st1_prob": float(st1_prob[i]),
                "st2_gold": row["st2_label"],
                "st2_pred_oracle": st2_pred_all[i],
                "st2_pred_cascade": st2_casc[i],
                "st3_gold": row["st3_label"],
                "st3_pred_oracle": st3_pred_all[i],
                "st3_pred_cascade": st3_casc[i],
            })

    for mode, scores_list in [("oracle", oracle_scores), ("cascade", cascade_scores)]:
        mean_m = {k: float(np.mean([s[k] for s in scores_list])) for k in scores_list[0]}
        log_metrics_to_csv(exp_name, "text", mode, "mean_5fold", mean_m)
        print(
            f">>> MEDIA 5-FOLD [{mode.upper()}]: "
            f"ST1={mean_m['st1_f1']:.4f} | ST2={mean_m['st2_f1']:.4f} | "
            f"ST3={mean_m['st3_f1']:.4f} | AVG={mean_m['macro_f1_avg']:.4f}"
        )

    pred_dir = Path(cfg["paths"]["results_dir"]) / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(oof_records).to_csv(pred_dir / f"oof_{exp_name}.csv", index=False)


def main() -> None:
    cfg = load_config()
    set_seed(cfg["seed"])

    df = load_unified_split("train")
    with open(cfg["paths"]["folds_file"], "r", encoding="utf-8") as f:
        folds = json.load(f)

    run_experiment("tfidf_subword_logreg", use_dense_svd=False, df=df, folds=folds, cfg=cfg)
    run_experiment("svd_dense_subword_logreg", use_dense_svd=True, df=df, folds=folds, cfg=cfg)


if __name__ == "__main__":
    main()