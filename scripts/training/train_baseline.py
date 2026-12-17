import gzip
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

from data_classes.dataset import load_unified_split
from utils import load_config, log_metrics_to_csv, set_seed

# Configurazione tokenizzazione e percorsi per gli embedding statici FastText (italiano, 300 dim)
TOKEN_PATTERN = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ]+")
FASTTEXT_VEC_GZ = Path("embeddings/cc.it.300.vec.gz")
FASTTEXT_CACHE = Path("embeddings/fasttext_it_impols_cache.npz")
FASTTEXT_DIM = 300


def tokenize(text: str) -> list[str]:
    """Estrae solo i token alfabetici (incluse lettere accentate italiane)."""
    return TOKEN_PATTERN.findall(str(text))


def load_or_build_fasttext_subset(texts: list[str]) -> dict[str, np.ndarray]:
    """Estrae dal file ufficiale solo i vettori delle parole presenti nel corpus e li salva in cache."""
    needed_words = set()
    for text in texts:
        for tok in tokenize(text):
            needed_words.add(tok)
            needed_words.add(tok.lower())

    # Se esiste già una cache con copertura sufficiente, la ricarica direttamente
    if FASTTEXT_CACHE.exists():
        cached = np.load(FASTTEXT_CACHE, allow_pickle=False)
        words = cached["words"].tolist()
        matrix = cached["matrix"]
        emb = {w: matrix[i] for i, w in enumerate(words)}
        if len(needed_words) > 0 and sum(w in emb for w in needed_words) / len(needed_words) > 0.70:
            print(f"Cache FastText caricata: {len(emb):,} vettori ({FASTTEXT_CACHE})")
            return emb

    if not FASTTEXT_VEC_GZ.exists():
        raise FileNotFoundError(
            f"File {FASTTEXT_VEC_GZ} non trovato. Scaricalo prima nella cartella embeddings/."
        )

    # Lettura in streaming del file compresso per filtrare solo il vocabolario del dataset
    print(f"Estrazione vettori FastText da {FASTTEXT_VEC_GZ}...")
    emb: dict[str, np.ndarray] = {}
    with gzip.open(FASTTEXT_VEC_GZ, "rt", encoding="utf-8", errors="ignore") as f:
        _ = f.readline()  # salta l'intestazione (num_parole dim)
        for line in f:
            parts = line.rstrip().split(" ")
            if len(parts) != FASTTEXT_DIM + 1:
                continue
            word = parts[0]
            if word in needed_words:
                emb[word] = np.asarray(parts[1:], dtype=np.float32)

    # Salvataggio compresso della cache per evitare di rileggere il file ai run successivi
    FASTTEXT_CACHE.parent.mkdir(parents=True, exist_ok=True)
    words_arr = np.array(list(emb.keys()))
    mat_arr = (
        np.vstack([emb[w] for w in words_arr])
        if len(words_arr) > 0
        else np.zeros((0, FASTTEXT_DIM), dtype=np.float32)
    )
    np.savez_compressed(FASTTEXT_CACHE, words=words_arr, matrix=mat_arr)
    print(f"Cache salvata in {FASTTEXT_CACHE}: {len(emb):,} parole trovate su {len(needed_words):,} forme distinte.")
    return emb


def compute_idf_weights(texts: pd.Series) -> dict[str, float]:
    """Calcola i pesi IDF strettamente sul training fold per evitare leakage."""
    n_docs = len(texts)
    df_counts: Counter[str] = Counter()
    for text in texts:
        unique_toks = {t.lower() for t in tokenize(text)}
        df_counts.update(unique_toks)
    return {w: math.log((1.0 + n_docs) / (1.0 + count)) + 1.0 for w, count in df_counts.items()}


def texts_to_fasttext_matrix(
    texts: pd.Series, emb: dict[str, np.ndarray], idf_weights: dict[str, float]
) -> np.ndarray:
    """Media pesata IDF degli embedding statici FastText per ciascun segmento, con normalizzazione L2."""
    default_idf = max(idf_weights.values(), default=1.0)
    out = np.zeros((len(texts), FASTTEXT_DIM), dtype=np.float32)

    for i, text in enumerate(texts):
        acc = np.zeros(FASTTEXT_DIM, dtype=np.float32)
        weight_sum = 0.0
        for tok in tokenize(text):
            vec = emb.get(tok)
            if vec is None:
                vec = emb.get(tok.lower())
            if vec is not None:
                w = idf_weights.get(tok.lower(), default_idf)
                acc += w * vec
                weight_sum += w
        if weight_sum > 0.0:
            acc /= weight_sum
            norm = float(np.linalg.norm(acc))
            if norm > 0.0:
                acc /= norm
        out[i] = acc
    return out


def build_tfidf_features(train_df: pd.DataFrame, val_df: pd.DataFrame):
    """Costruisce matrici TF-IDF separate fittate solo sul training fold."""
    vec_span_w = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=12000)
    vec_span_c = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=3, max_features=20000)
    vec_left_w = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=8000)
    vec_full_w = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=15000)

    X_tr = hstack([
        vec_span_w.fit_transform(train_df["span_text"]),
        vec_span_c.fit_transform(train_df["span_text"]),
        vec_left_w.fit_transform(train_df["left_context"]),
        vec_full_w.fit_transform(train_df["text_marked"]),
    ]).tocsr()

    X_va = hstack([
        vec_span_w.transform(val_df["span_text"]),
        vec_span_c.transform(val_df["span_text"]),
        vec_left_w.transform(val_df["left_context"]),
        vec_full_w.transform(val_df["text_marked"]),
    ]).tocsr()
    return X_tr, X_va


def build_fasttext_features(train_df: pd.DataFrame, val_df: pd.DataFrame, emb: dict[str, np.ndarray]):
    """Concatena i vettori FastText di span, contesto sinistro e destro, standardizzati sul solo train."""
    idf_weights = compute_idf_weights(train_df["text_marked"])

    X_tr = np.hstack([
        texts_to_fasttext_matrix(train_df["span_text"], emb, idf_weights),
        texts_to_fasttext_matrix(train_df["left_context"], emb, idf_weights),
        texts_to_fasttext_matrix(train_df["right_context"], emb, idf_weights),
    ])
    X_va = np.hstack([
        texts_to_fasttext_matrix(val_df["span_text"], emb, idf_weights),
        texts_to_fasttext_matrix(val_df["left_context"], emb, idf_weights),
        texts_to_fasttext_matrix(val_df["right_context"], emb, idf_weights),
    ])

    # StandardScaler fittato solo sul training fold
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr)
    X_va = scaler.transform(X_va)
    return X_tr, X_va


def run_baseline_experiment(
    exp_name: str,
    df: pd.DataFrame,
    folds: dict,
    cfg: dict,
    feature_mode: str,
    fasttext_emb: dict[str, np.ndarray] | None = None,
) -> None:
    """Esegue la 5-fold CV speaker-disjoint per una baseline testuale (TF-IDF o FastText) sui 3 subtask."""
    print(f"\n--- Baseline: {exp_name} ---")
    seed = int(cfg["seed"])
    c_val = 2.0 if feature_mode == "tfidf" else 0.1

    oof_records = []
    fold_scores = []

    for fold_idx in range(int(cfg["cv"]["n_splits"])):
        fold_data = folds[f"fold_{fold_idx}"]
        train_df = df[df["id"].isin(fold_data["train_ids"])].reset_index(drop=True)
        val_df = df[df["id"].isin(fold_data["val_ids"])].reset_index(drop=True)

        if feature_mode == "tfidf":
            X_tr_all, X_va_all = build_tfidf_features(train_df, val_df)
        else:
            X_tr_all, X_va_all = build_fasttext_features(train_df, val_df, fasttext_emb)

        # Subtask 1: Esplicito (0) vs Implicito (1)
        clf_st1 = LogisticRegression(C=c_val, max_iter=1000, class_weight="balanced", random_state=seed)
        clf_st1.fit(X_tr_all, train_df["st1_label"])
        p1 = clf_st1.predict_proba(X_va_all)
        st1_pred = clf_st1.predict(X_va_all)

        # Subtask 2: PPP vs IMP (addestrato solo sugli esempi impliciti)
        mask_tr2 = (train_df["st1_label"] == 1).values
        clf_st2 = LogisticRegression(C=c_val, max_iter=1000, class_weight="balanced", random_state=seed)
        clf_st2.fit(X_tr_all[mask_tr2], train_df.loc[mask_tr2, "st2_label"])
        p2 = clf_st2.predict_proba(X_va_all)
        st2_classes = list(clf_st2.classes_)
        st2_pred = clf_st2.predict(X_va_all)

        # Subtask 3: tipo di implicatura (addestrato solo sugli esempi IMP)
        mask_tr3 = (train_df["st2_label"] == "IMP").values
        clf_st3 = LogisticRegression(C=c_val, max_iter=1000, class_weight="balanced", random_state=seed)
        clf_st3.fit(X_tr_all[mask_tr3], train_df.loc[mask_tr3, "st3_label"])
        p3 = clf_st3.predict_proba(X_va_all)
        st3_classes = list(clf_st3.classes_)
        st3_pred = clf_st3.predict(X_va_all)

        # Valutazione Macro-F1 sui rispettivi sottoinsiemi del fold di validazione
        mask_va2 = (val_df["st1_label"] == 1).values
        mask_va3 = (val_df["st2_label"] == "IMP").values
        f1_st1 = f1_score(val_df["st1_label"], st1_pred, average="macro")
        f1_st2 = f1_score(val_df.loc[mask_va2, "st2_label"], st2_pred[mask_va2], average="macro")
        f1_st3 = f1_score(val_df.loc[mask_va3, "st3_label"], st3_pred[mask_va3], average="macro")

        fold_m = {
            "st1_f1": f1_st1,
            "st2_f1": f1_st2,
            "st3_f1": f1_st3,
            "macro_f1_avg": float(np.mean([f1_st1, f1_st2, f1_st3])),
        }
        fold_scores.append(fold_m)
        log_metrics_to_csv(exp_name, "text", fold_idx, fold_m)
        print(
            f"  Fold {fold_idx} | ST1={f1_st1:.4f} | ST2={f1_st2:.4f} | "
            f"ST3={f1_st3:.4f} | AVG={fold_m['macro_f1_avg']:.4f}"
        )

        # Indici delle colonne di probabilità per classe
        idx_imp = st2_classes.index("IMP")
        idx_conv = st3_classes.index("IMPconv")
        idx_gen = st3_classes.index("IMPgen")
        idx_cvrs = st3_classes.index("IMPcvrs")

        # Raccolta delle predizioni Out-Of-Fold
        for i, row in enumerate(val_df.itertuples(index=False)):
            oof_records.append({
                "id": row.id,
                "fold": fold_idx,
                "st1_gold": row.st1_label,
                "st1_pred": int(st1_pred[i]),
                "st1_prob_1": float(p1[i, 1]),
                "st2_gold": row.st2_label,
                "st2_pred": st2_pred[i],
                "st2_prob_IMP": float(p2[i, idx_imp]),
                "st3_gold": row.st3_label,
                "st3_pred": st3_pred[i],
                "st3_prob_IMPconv": float(p3[i, idx_conv]),
                "st3_prob_IMPgen": float(p3[i, idx_gen]),
                "st3_prob_IMPcvrs": float(p3[i, idx_cvrs]),
            })

    # Media sui 5 fold e salvataggio su disco
    oof_df = pd.DataFrame(oof_records)
    mean_m = {k: float(np.mean([s[k] for s in fold_scores])) for k in fold_scores[0]}
    log_metrics_to_csv(exp_name, "text", "mean_5fold", mean_m)
    print(
        f"  MEAN 5-FOLD {exp_name} | "
        f"ST1={mean_m['st1_f1']:.4f} | ST2={mean_m['st2_f1']:.4f} | "
        f"ST3={mean_m['st3_f1']:.4f} | AVG={mean_m['macro_f1_avg']:.4f}"
    )

    pred_dir = Path(cfg["paths"]["results_dir"]) / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    oof_df.to_csv(pred_dir / f"oof_{exp_name}.csv", index=False)


def main() -> None:
    """Carica il dataset, prepara la cache FastText ed esegue le due baseline testuali."""
    cfg = load_config()
    set_seed(int(cfg["seed"]))

    df_train = load_unified_split("train")
    with open(cfg["paths"]["folds_file"], "r", encoding="utf-8") as f:
        folds = json.load(f)

    # Raccoglie tutti i testi (train + test) per costruire una sola volta la cache FastText
    all_texts = df_train["text_raw"].tolist()
    try:
        df_test = load_unified_split("test")
        all_texts.extend(df_test["text_raw"].tolist())
    except Exception:
        pass

    fasttext_emb = load_or_build_fasttext_subset(all_texts)

    # Calcola la copertura del vocabolario FastText sui token del training set
    total_toks, found_toks = 0, 0
    for text in df_train["text_raw"]:
        for tok in tokenize(text):
            total_toks += 1
            if tok in fasttext_emb or tok.lower() in fasttext_emb:
                found_toks += 1
    print(
        f"Copertura FastText sui token di training: {found_toks:,}/{total_toks:,} "
        f"({100.0 * found_toks / max(1, total_toks):.2f}%)"
    )

    run_baseline_experiment("tfidf_subword_logreg", df_train, folds, cfg, feature_mode="tfidf")
    run_baseline_experiment(
        "fasttext_pretrained_logreg", df_train, folds, cfg, feature_mode="fasttext", fasttext_emb=fasttext_emb
    )


if __name__ == "__main__":
    main()