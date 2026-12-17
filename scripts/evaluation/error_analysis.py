import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

from data_classes.dataset import load_unified_split
from utils import load_config


def print_cv_summary_with_std(metrics_path: Path) -> None:
    """Stampa la tabella riassuntiva dei 5 fold (media ± deviazione standard) per ogni modello."""
    if not metrics_path.exists():
        print(f"File {metrics_path} non trovato.")
        return

    df_m = pd.read_csv(metrics_path)
    # Esclude la riga aggregata 'mean_5fold' per calcolare media e std solo sui singoli fold
    df_folds = df_m[df_m["fold"].astype(str) != "mean_5fold"].copy()

    print("\n Riepilogo 5-FOLD CV")
    rows = []
    for mod, grp in df_folds.groupby("modello", sort=False):
        row = {"modello": mod}
        for col in ["st1_f1", "st2_f1", "st3_f1", "macro_f1_avg"]:
            mean_v = grp[col].mean()
            std_v = grp[col].std(ddof=1)  # deviazione standard campionaria sui 5 fold
            row[col] = f"{mean_v:.4f} ± {std_v:.4f}"
        rows.append(row)

    summary_df = pd.DataFrame(rows)
    print(summary_df.to_string(index=False))


def print_test_summary(test_metrics_path: Path) -> None:
    """Stampa la tabella riassuntiva delle prestazioni finali sul Test Set ordinata per Macro-F1."""
    if not test_metrics_path.exists():
        print(f"File {test_metrics_path} non trovato.")
        return

    # Ordina i modelli valutati sul test set dal punteggio medio più alto al più basso
    df_t = pd.read_csv(test_metrics_path).sort_values("macro_f1_avg", ascending=False).copy()
    print("\n Riepilogo valutazione finale sul Test Set")

    # Seleziona le colonne del CSV e le rinomina con iniziale maiuscola per la stampa a terminale
    display_df = (
        df_t[["modello", "famiglia", "st1_f1", "st2_f1", "st3_f1", "macro_f1_avg"]]
        .rename(columns={"modello": "Modello", "famiglia": "Famiglia"})
        .copy()
    )
    for col in ["st1_f1", "st2_f1", "st3_f1", "macro_f1_avg"]:
        display_df[col] = display_df[col].map(lambda v: f"{v:.4f}")
    print(display_df.to_string(index=False))


def resolve_best_test_model(test_metrics_path: Path) -> str:
    """Individua automaticamente il modello vincitore da test_metrics_summary.csv."""
    if not test_metrics_path.exists():
        raise FileNotFoundError(f"File metriche test set non trovato: {test_metrics_path}")

    df_t = pd.read_csv(test_metrics_path)
    if df_t.empty:
        raise ValueError("Il file test_metrics_summary.csv è vuoto.")

    # Estrae il modello con la Macro-F1 media più elevata sul test set
    best_row = df_t.sort_values("macro_f1_avg", ascending=False).iloc[0]
    return str(best_row["modello"])


def analyze_subtask(
    df: pd.DataFrame,
    task_name: str,
    gold_col: str,
    pred_col: str,
    labels: list,
    conf_series: pd.Series,
    out_dir: Path,
    file_prefix: str,
    top_k: int = 5,
) -> np.ndarray:
    """Calcola report, matrice di confusione, statistiche sugli errori ed esporta i casi errati in CSV."""
    y_true = df[gold_col].values
    y_pred = df[pred_col].values

    print(f"\n {task_name} ({file_prefix}) | N={len(df)} ")
    print(classification_report(y_true, y_pred, labels=labels, digits=4, zero_division=0))

    # Calcola e stampa la matrice di confusione
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cm_df = pd.DataFrame(
        cm,
        index=[f"reale_{l}" for l in labels],
        columns=[f"pred_{l}" for l in labels],
    )
    print("Matrice di confusione:")
    print(cm_df.to_string())

    # Aggiunge al DataFrame la confidenza del modello, i flag di errore e la lunghezza dello span
    df_err = df.copy()
    df_err["pred_confidence"] = conf_series.values
    df_err["is_error"] = df_err[gold_col] != df_err[pred_col]
    df_err["span_words"] = df_err["span_text"].astype(str).str.split().str.len()

    n_err = int(df_err["is_error"].sum())
    print(f"\nTotale errori: {n_err}/{len(df_err)} ({100.0 * n_err / max(1, len(df_err)):.2f}%)")

    # Confronta la lunghezza media dello span tra predizioni corrette ed errate
    mean_ok = df_err.loc[~df_err["is_error"], "span_words"].mean()
    mean_ko = df_err.loc[df_err["is_error"], "span_words"].mean()
    print(f"Lunghezza media span (parole): corretti={mean_ok:.1f} | errati={mean_ko:.1f}")

    # Analisi per oratore (solo su chi ha almeno 15 esempi nel subtask)
    if "speaker" in df_err.columns:
        spk_stats = (
            df_err.groupby("speaker")
            .agg(n=("is_error", "size"), errors=("is_error", "sum"), err_rate=("is_error", "mean"))
            .reset_index()
        )
        spk_stats = spk_stats[spk_stats["n"] >= 15].sort_values("err_rate", ascending=False)
        if not spk_stats.empty:
            print("\nOratori con più alto tasso di errore (N >= 15):")
            print(spk_stats.head(5).to_string(index=False))

    # Filtra i soli errori e li ordina per confidenza decrescente
    errors_only = df_err[df_err["is_error"]].sort_values("pred_confidence", ascending=False)
    candidate_cols = [
        "id",
        "fold",
        "speaker",
        "year",
        gold_col,
        pred_col,
        "pred_confidence",
        "span_text",
        "text_marked",
    ]
    # Seleziona solo le colonne effettivamente presenti
    cols_to_save = [c for c in candidate_cols if c in errors_only.columns]
    out_csv = out_dir / f"{file_prefix}_errors_{task_name.lower()}.csv"
    errors_only[cols_to_save].to_csv(out_csv, index=False)

    print(f"\nTop {top_k} errori ad alta confidenza (salvati tutti in {out_csv}):")
    for r in errors_only.head(top_k).itertuples(index=False):
        span_preview = str(r.span_text).replace("\n", " ")[:140]
        spk_label = getattr(r, "speaker", "N/A")
        print(
            f"  [id={r.id} | {spk_label} | reale={getattr(r, gold_col)} -> pred={getattr(r, pred_col)} "
            f"(conf={r.pred_confidence:.3f})] \"{span_preview}\""
        )

    return cm


def compare_two_models(pred_dir: Path, model_a: str, model_b: str, split: str = "cv") -> None:
    """Confronta due modelli (OOF o Test) sugli stessi ID contando accordi e disaccordi per subtask."""
    prefix = "oof" if split == "cv" else "test"
    path_a = pred_dir / f"{prefix}_{model_a}.csv"
    path_b = pred_dir / f"{prefix}_{model_b}.csv"
    if not (path_a.exists() and path_b.exists()):
        return

    # Carica e allinea le predizioni dei due modelli tramite l'ID univoco dell'esempio
    df_a = pd.read_csv(path_a)
    df_b = pd.read_csv(path_b)
    df_a["id"] = df_a["id"].astype(str)
    df_b["id"] = df_b["id"].astype(str)
    df_a = df_a.sort_values("id").reset_index(drop=True)
    df_b = df_b.sort_values("id").reset_index(drop=True)
    merged = df_a.merge(df_b, on="id", suffixes=("_a", "_b"))

    print(f"\nConfronto errori ({split.upper()}): {model_a} vs {model_b}")
    # Definisce i sottoinsiemi gerarchici per ciascuno dei tre subtask
    tasks = [
        ("ST1", merged, "st1_gold_a", "st1_pred_a", "st1_pred_b"),
        ("ST2", merged[merged["st1_gold_a"] == 1], "st2_gold_a", "st2_pred_a", "st2_pred_b"),
        ("ST3", merged[merged["st2_gold_a"] == "IMP"], "st3_gold_a", "st3_pred_a", "st3_pred_b"),
    ]
    for name, sub, g_col, pa_col, pb_col in tasks:
        ok_a = sub[pa_col] == sub[g_col]
        ok_b = sub[pb_col] == sub[g_col]
        # Scompone gli esempi in 4 categorie: entrambi giusti, solo A, solo B, entrambi errati
        both_ok = int((ok_a & ok_b).sum())
        only_a = int((ok_a & ~ok_b).sum())
        only_b = int((~ok_a & ok_b).sum())
        both_err = int((~ok_a & ~ok_b).sum())
        print(
            f"{name} (N={len(sub):4d}) | Entrambi OK: {both_ok:4d} | Solo {model_a}: {only_a:3d} | "
            f"Solo {model_b}: {only_b:3d} | Entrambi ERR: {both_err:3d}"
        )


def save_plots(
    cms: dict,
    metrics_path: Path,
    model_name: str,
    plots_dir: Path,
    split: str = "cv",
) -> None:
    """Genera e salva i grafici PNG: matrici di confusione normalizzate e grafico a barre comparativo."""
    try:
        import matplotlib
        matplotlib.use("Agg")  # backend non interattivo per salvare PNG senza aprire finestre
        import matplotlib.pyplot as plt
    except ImportError:
        print("\nMatplotlib non installato: salto generazione grafici PNG.")
        return
    plots_dir.mkdir(parents=True, exist_ok=True)

    # Mappa i nomi tecnici dei modelli in etichette leggibili per titoli e assi dei grafici
    label_map = {
        "tfidf_subword_logreg": "TF-IDF",
        "fasttext_pretrained_logreg": "FastText\npretrained",
        "bert_singletask": "BERT\nsingle task",
        "umberto_singletask": "UmBERTo\nsingle task",
        "bert_multitask": "BERT\nmulti task",
        "umberto_multitask": "UmBERTo\nmulti task",
        "audio_logmel_span_logreg": "Log-Mel\n(span)",
        "audio_logmel_full_logreg": "Log-Mel\n(full)",
        "audio_wav2vec2_logreg": "wav2vec 2.0",
        "audio_hubert_logreg": "HuBERT",
        "mm_late_blend_umberto_multitask__audio_hubert_logreg": "Late Blend\n(UmBERTo+HuBERT)",
        "mm_late_stack_umberto_multitask__audio_hubert_logreg": "Late Stack\n(UmBERTo+HuBERT)",
        "mm_late_stack_umberto_hubert": "Late Stack\n(UmBERTo+HuBERT)",
        "mm_fusion_umberto_hubert": "Feature Fusion\n(UmBERTo+HuBERT)",
    }
    pretty_model = label_map.get(model_name, model_name).replace("\n", " ")
    split_tag = "5-fold CV" if split == "cv" else "Test Set"

    # 1. Matrici di confusione affiancate (ST1, ST2, ST3), normalizzate per riga (recall per classe)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    specs = [
        ("ST1", ["0 (Espl)", "1 (Impl)"]),
        ("ST2", ["PPP", "IMP"]),
        ("ST3", ["IMPconv", "IMPgen", "IMPcvrs"]),
    ]
    for ax, (task, tick_labels) in zip(axes, specs):
        cm = cms[task]
        cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
        ax.set_title(f"{task} — {pretty_model} ({split_tag})")
        ax.set_xticks(range(len(tick_labels)))
        ax.set_yticks(range(len(tick_labels)))
        ax.set_xticklabels(tick_labels, rotation=0, ha="center")
        ax.set_yticklabels(tick_labels)
        ax.set_xlabel("Predetto")
        ax.set_ylabel("Reale")
        # Scrive in ogni cella sia il conteggio assoluto sia la percentuale sulla riga
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                color = "white" if cm_norm[i, j] > 0.55 else "black"
                ax.text(
                    j,
                    i,
                    f"{cm[i, j]}\n({cm_norm[i, j] * 100:.1f}%)",
                    ha="center",
                    va="center",
                    color=color,
                    fontsize=9,
                )
    fig.tight_layout()
    cm_filename = f"confusion_matrices_{model_name}.png" if split == "cv" else f"confusion_matrices_test_{model_name}.png"
    fig.savefig(plots_dir / cm_filename, dpi=200)
    plt.close(fig)

    # 2. Grafico a barre comparativo delle Macro-F1 sui 3 subtask per lo split corrente
    if metrics_path.exists():
        df_m = pd.read_csv(metrics_path)
        if split == "cv":
            df_plot = df_m[df_m["fold"].astype(str) == "mean_5fold"].copy()
            y_label = "Macro-F1 (5-fold CV)"
            bar_title = "Confronto prestazioni per subtask (5-fold CV)"
            bar_filename = "models_comparison_f1.png"
        else:
            df_plot = df_m.sort_values("macro_f1_avg", ascending=False).copy()
            y_label = "Macro-F1 (Test Set)"
            bar_title = "Confronto prestazioni finali per subtask (Test Set)"
            bar_filename = "test_models_comparison_f1.png"

        if not df_plot.empty:
            models = df_plot["modello"].tolist()
            pretty_labels = [label_map.get(m, m.replace("_", "\n")) for m in models]
            x = np.arange(len(models))
            width = 0.25

            fig, ax = plt.subplots(figsize=(max(9.5, len(models) * 1.45), 5.2))
            ax.bar(x - width, df_plot["st1_f1"], width, label="ST1 (Detection)")
            ax.bar(x, df_plot["st2_f1"], width, label="ST2 (IMP vs PPP)")
            ax.bar(x + width, df_plot["st3_f1"], width, label="ST3 (Tipo IMP)")

            ax.set_ylabel(y_label)
            ax.set_title(bar_title)
            ax.set_xticks(x)
            ax.set_xticklabels(pretty_labels, rotation=0, ha="center", fontsize=8.5 if len(models) > 7 else 9.5)
            ax.set_ylim(0.0, 1.05)
            ax.grid(axis="y", linestyle="--", alpha=0.4)
            ax.legend()
            fig.tight_layout()
            fig.savefig(plots_dir / bar_filename, dpi=200)
            plt.close(fig)

    print(f"\nGrafici ({split_tag}) salvati in {plots_dir}/")


def run_split_error_analysis(
    split: str,
    model_name: str,
    compare_model: str | None,
    pred_dir: Path,
    metrics_path: Path,
    out_dir: Path,
    plots_dir: Path,
    top_k: int,
) -> None:
    """Esegue l'analisi completa degli errori sui 3 subtask per lo split indicato ('cv' o 'test')."""
    data_split = "train" if split == "cv" else "test"
    pred_prefix = "oof" if split == "cv" else "test"
    file_prefix = model_name if split == "cv" else f"test_{model_name}"

    pred_path = pred_dir / f"{pred_prefix}_{model_name}.csv"
    if not pred_path.exists():
        raise FileNotFoundError(f"File predizioni non trovato: {pred_path}")

    # Unisce le predizioni ai metadati del dataset (speaker, anno, testo dello span)
    df_meta = load_unified_split(data_split)
    df_pred = pd.read_csv(pred_path)
    df_meta["id"] = df_meta["id"].astype(str)
    df_pred["id"] = df_pred["id"].astype(str)
    meta_cols = [c for c in ["id", "speaker", "year", "span_text", "text_marked"] if c in df_meta.columns]
    df = df_pred.merge(df_meta[meta_cols], on="id", how="left")

    cms = {}

    # ST1: valutato sull'intero split (esplicito vs implicito)
    conf_st1 = pd.Series(np.where(df["st1_pred"] == 1, df["st1_prob_1"], 1.0 - df["st1_prob_1"]))
    cms["ST1"] = analyze_subtask(
        df, "ST1", "st1_gold", "st1_pred", [0, 1], conf_st1, out_dir, file_prefix, top_k
    )

    # ST2: valutato solo sugli esempi con contenuto implicito (PPP vs IMP)
    df_st2 = df[df["st1_gold"] == 1].reset_index(drop=True)
    conf_st2 = pd.Series(np.where(df_st2["st2_pred"] == "IMP", df_st2["st2_prob_IMP"], 1.0 - df_st2["st2_prob_IMP"]))
    cms["ST2"] = analyze_subtask(
        df_st2, "ST2", "st2_gold", "st2_pred", ["PPP", "IMP"], conf_st2, out_dir, file_prefix, top_k
    )

    # ST3: valutato solo sulle implicature (IMPconv vs IMPgen vs IMPcvrs)
    df_st3 = df[df["st2_gold"] == "IMP"].reset_index(drop=True)
    prob_cols_st3 = ["st3_prob_IMPconv", "st3_prob_IMPgen", "st3_prob_IMPcvrs"]
    conf_st3 = df_st3[prob_cols_st3].max(axis=1)
    cms["ST3"] = analyze_subtask(
        df_st3,
        "ST3",
        "st3_gold",
        "st3_pred",
        ["IMPconv", "IMPgen", "IMPcvrs"],
        conf_st3,
        out_dir,
        file_prefix,
        top_k,
    )

    # Se richiesto, confronta gli errori con un secondo modello sullo stesso split
    if compare_model and compare_model != model_name:
        compare_two_models(pred_dir, model_name, compare_model, split=split)

    # Genera e salva matrici di confusione e grafici comparativi
    save_plots(cms, metrics_path, model_name, plots_dir, split=split)


def main() -> None:
    """Punto di ingresso CLI: coordina l'analisi degli errori su 5-fold CV, Test Set o entrambi."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--split",
        choices=["cv", "test", "all"],
        default="all",
        help="Split da analizzare: 'cv' (5-fold OOF), 'test' (test set) o 'all' (entrambi)",
    )
    parser.add_argument("--exp", default="umberto_singletask", help="Nome modello OOF da analizzare in CV")
    parser.add_argument("--compare", default="bert_singletask", help="Secondo modello per confronto errori in CV")
    parser.add_argument(
        "--test-exp",
        default=None,
        help="Nome modello sul Test Set (se omesso, seleziona automaticamente il vincitore)",
    )
    parser.add_argument(
        "--test-compare",
        default="mm_late_stack_umberto_hubert",
        help="Secondo modello per confronto errori sul Test Set",
    )
    parser.add_argument("--top-k", type=int, default=5, help="Numero di errori ad alta confidenza da stampare")
    args = parser.parse_args()

    cfg = load_config()
    results_dir = Path(cfg["paths"]["results_dir"])
    pred_dir = results_dir / "predictions"
    cv_metrics_path = results_dir / "metrics_summary.csv"
    test_metrics_path = results_dir / "test_metrics_summary.csv"
    out_dir = results_dir / "error_analysis"
    plots_dir = results_dir / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Analisi 5-Fold Cross-Validation (predizioni OOF)
    if args.split in ("cv", "all"):
        print_cv_summary_with_std(cv_metrics_path)
        run_split_error_analysis(
            split="cv",
            model_name=args.exp,
            compare_model=args.compare,
            pred_dir=pred_dir,
            metrics_path=cv_metrics_path,
            out_dir=out_dir,
            plots_dir=plots_dir,
            top_k=args.top_k,
        )

    # 2. Analisi finale sul Test Set
    if args.split in ("test", "all"):
        print_test_summary(test_metrics_path)
        best_test_model = args.test_exp or resolve_best_test_model(test_metrics_path)
        print(f"\n>>> Analisi errori Test Set sul modello vincitore: {best_test_model}")
        run_split_error_analysis(
            split="test",
            model_name=best_test_model,
            compare_model=args.test_compare,
            pred_dir=pred_dir,
            metrics_path=test_metrics_path,
            out_dir=out_dir,
            plots_dir=plots_dir,
            top_k=args.top_k,
        )


if __name__ == "__main__":
    main()