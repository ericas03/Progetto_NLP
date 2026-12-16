import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

from data_classes.dataset import load_unified_split
from utils import load_config


def print_cv_summary_with_std(metrics_path: Path) -> None:
    """Stampa la tabella riassuntiva dei 5 fold per ogni esperimento."""
    if not metrics_path.exists():
        print(f"[WARN] File {metrics_path} non trovato.")
        return

    df_m = pd.read_csv(metrics_path)
    # Esclude la riga aggregata 'mean_5fold' per calcolare media e std solo sui singoli fold
    df_folds = df_m[df_m["fold"].astype(str) != "mean_5fold"].copy()

    print("\n RIEPILOGO 5-FOLD CV (MEDIA ± STD)")
    rows = []
    for exp, grp in df_folds.groupby("experiment", sort=False):
        row = {"experiment": exp}
        for col in ["st1_f1", "st2_f1", "st3_f1", "macro_f1_avg"]:
            mean_v = grp[col].mean()
            std_v = grp[col].std(ddof=1)
            row[col] = f"{mean_v:.4f} ± {std_v:.4f}"
        rows.append(row)

    summary_df = pd.DataFrame(rows)
    print(summary_df.to_string(index=False))


def analyze_subtask(
    df: pd.DataFrame,
    task_name: str,
    gold_col: str,
    pred_col: str,
    labels: list,
    conf_series: pd.Series,
    out_dir: Path,
    exp_name: str,
    top_k: int = 5,
) -> np.ndarray:
    """Calcola report, matrice di confusione, statistiche sugli errori ed esporta i casi errati in CSV."""
    y_true = df[gold_col].values
    y_pred = df[pred_col].values

    print(f"\n {task_name} ({exp_name}) | N={len(df)} ")
    print(classification_report(y_true, y_pred, labels=labels, digits=4, zero_division=0))

    # Matrice di confusione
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

    # Confronto lunghezza media dello span tra predizioni corrette ed errate
    mean_ok = df_err.loc[~df_err["is_error"], "span_words"].mean()
    mean_ko = df_err.loc[df_err["is_error"], "span_words"].mean()
    print(f"Lunghezza media span (parole): corretti={mean_ok:.1f} | errati={mean_ko:.1f}")

    # Analisi per oratore (filtrando solo chi ha almeno 15 esempi nel subtask)
    spk_stats = (
        df_err.groupby("speaker")
        .agg(n=("is_error", "size"), errors=("is_error", "sum"), err_rate=("is_error", "mean"))
        .reset_index()
    )
    spk_stats = spk_stats[spk_stats["n"] >= 15].sort_values("err_rate", ascending=False)
    if not spk_stats.empty:
        print("\nOratori con più alto tasso di errore (N >= 15):")
        print(spk_stats.head(5).to_string(index=False))

    # Salva tutti gli errori ordinati per confidenza decrescente per l'ispezione qualitativa
    errors_only = df_err[df_err["is_error"]].sort_values("pred_confidence", ascending=False)
    cols_to_save = [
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
    out_csv = out_dir / f"{exp_name}_errors_{task_name.lower()}.csv"
    errors_only[cols_to_save].to_csv(out_csv, index=False)

    print(f"\nTop {top_k} errori ad alta confidenza (salvati tutti in {out_csv}):")
    for r in errors_only.head(top_k).itertuples(index=False):
        span_preview = str(r.span_text).replace("\n", " ")[:140]
        print(
            f"  [id={r.id} | {r.speaker} | reale={getattr(r, gold_col)} -> pred={getattr(r, pred_col)} "
            f"(conf={r.pred_confidence:.3f})] \"{span_preview}\""
        )

    return cm

def compare_two_models(pred_dir: Path, exp_a: str, exp_b: str) -> None:
    """Confronta due esperimenti OOF sugli stessi ID contando accordi e disaccordi per subtask."""
    path_a = pred_dir / f"oof_{exp_a}.csv"
    path_b = pred_dir / f"oof_{exp_b}.csv"
    if not (path_a.exists() and path_b.exists()):
        return

    df_a = pd.read_csv(path_a)
    df_b = pd.read_csv(path_b)
    df_a["id"] = df_a["id"].astype(str)
    df_b["id"] = df_b["id"].astype(str)
    df_a = df_a.sort_values("id").reset_index(drop=True)
    df_b = df_b.sort_values("id").reset_index(drop=True)
    merged = df_a.merge(df_b, on="id", suffixes=("_a", "_b"))

    print(f"\nCONFRONTO ERRORI: {exp_a} vs {exp_b}")
    tasks = [
        ("ST1", merged, "st1_gold_a", "st1_pred_a", "st1_pred_b"),
        ("ST2", merged[merged["st1_gold_a"] == 1], "st2_gold_a", "st2_pred_a", "st2_pred_b"),
        ("ST3", merged[merged["st2_gold_a"] == "IMP"], "st3_gold_a", "st3_pred_a", "st3_pred_b"),
    ]
    for name, sub, g_col, pa_col, pb_col in tasks:
        ok_a = sub[pa_col] == sub[g_col]
        ok_b = sub[pb_col] == sub[g_col]
        both_ok = int((ok_a & ok_b).sum())
        only_a = int((ok_a & ~ok_b).sum())
        only_b = int((~ok_a & ok_b).sum())
        both_err = int((~ok_a & ~ok_b).sum())
        print(
            f"{name} (N={len(sub):4d}) | Entrambi OK: {both_ok:4d} | Solo {exp_a}: {only_a:3d} | "
            f"Solo {exp_b}: {only_b:3d} | Entrambi ERR: {both_err:3d}"
        )


def save_plots(cms: dict, metrics_path: Path, exp_name: str, plots_dir: Path) -> None:
    """Genera e salva i grafici PNG: matrici di confusione normalizzate e grafico a barre comparativo."""
    try:
        import matplotlib
        matplotlib.use("Agg")  # backend non interattivo per salvare PNG senza aprire finestre
        import matplotlib.pyplot as plt
    except ImportError:
        print("\n[INFO] matplotlib non installato: salto generazione grafici PNG.")
        return

    plots_dir.mkdir(parents=True, exist_ok=True)

    # Etichette per i titoli e l'asse X dei grafici
    label_map = {
        "tfidf_subword_logreg": "TF-IDF",
        "fasttext_pretrained_logreg": "FastText\npretrained",
        "bert_singletask": "BERT\nsingle task",
        "umberto_singletask": "UmBERTo\nsingle task",
        "bert_multitask": "BERT\nmulti task",
        "umberto_multitask": "UmBERTo\nmultitask",
    }
    pretty_exp = label_map.get(exp_name, exp_name).replace("\n", " ")

    # 1. Matrici di confusione affiancate (ST1, ST2, ST3), normalizzate per riga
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
        ax.set_title(f"{task} ({pretty_exp})")
        ax.set_xticks(range(len(tick_labels)))
        ax.set_yticks(range(len(tick_labels)))
        ax.set_xticklabels(tick_labels, rotation=0, ha="center")
        ax.set_yticklabels(tick_labels)
        ax.set_xlabel("Predetto")
        ax.set_ylabel("Reale")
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
    cm_path = plots_dir / f"confusion_matrices_{exp_name}.png"
    fig.savefig(cm_path, dpi=200)
    plt.close(fig)

    # 2. Confronto Macro-F1 media sui 5 fold tra tutti i modelli in metrics_summary.csv
    if metrics_path.exists():
        df_m = pd.read_csv(metrics_path)
        df_mean = df_m[df_m["fold"].astype(str) == "mean_5fold"].copy()
        if not df_mean.empty:
            exps = df_mean["experiment"].tolist()
            pretty_labels = [label_map.get(e, e.replace("_", "\n")) for e in exps]
            x = np.arange(len(exps))
            width = 0.25

            fig, ax = plt.subplots(figsize=(max(9.5, len(exps) * 1.8), 5))
            ax.bar(x - width, df_mean["st1_f1"], width, label="ST1 (Detection)")
            ax.bar(x, df_mean["st2_f1"], width, label="ST2 (IMP vs PPP)")
            ax.bar(x + width, df_mean["st3_f1"], width, label="ST3 (Tipo IMP)")

            ax.set_ylabel("Macro-F1 (5-fold CV)")
            ax.set_title("Confronto prestazioni per subtask")
            ax.set_xticks(x)
            ax.set_xticklabels(pretty_labels, rotation=0, ha="center")
            ax.set_ylim(0.0, 1.05)
            ax.grid(axis="y", linestyle="--", alpha=0.4)
            ax.legend()
            fig.tight_layout()
            bar_path = plots_dir / "models_comparison_f1.png"
            fig.savefig(bar_path, dpi=200)
            plt.close(fig)

    print(f"\nGrafici salvati in {plots_dir}/")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", default="umberto_singletask", help="Nome esperimento OOF da analizzare")
    parser.add_argument("--compare", default="bert_singletask", help="Secondo esperimento per confronto errori")
    parser.add_argument("--top-k", type=int, default=5, help="Numero di errori ad alta confidenza da stampare")
    args = parser.parse_args()

    cfg = load_config()
    results_dir = Path(cfg["paths"]["results_dir"])
    pred_dir = results_dir / "predictions"
    metrics_path = results_dir / "metrics_summary.csv"
    out_dir = results_dir / "error_analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    print_cv_summary_with_std(metrics_path)

    oof_path = pred_dir / f"oof_{args.exp}.csv"
    if not oof_path.exists():
        raise FileNotFoundError(f"File OOF non trovato: {oof_path}")

    # Unisce le predizioni OOF ai metadati del dataset (speaker, anno, testo dello span)
    df_train = load_unified_split("train")
    df_oof = pd.read_csv(oof_path)
    df_train["id"] = df_train["id"].astype(str)
    df_oof["id"] = df_oof["id"].astype(str)
    df = df_oof.merge(
        df_train[["id", "speaker", "year", "span_text", "text_marked"]],
        on="id",
        how="left",
    )

    cms = {}

    # ST1: tutti gli esempi
    conf_st1 = pd.Series(np.where(df["st1_pred"] == 1, df["st1_prob_1"], 1.0 - df["st1_prob_1"]))
    cms["ST1"] = analyze_subtask(df, "ST1", "st1_gold", "st1_pred", [0, 1], conf_st1, out_dir, args.exp, args.top_k)

    # ST2: valutato solo sui veri impliciti
    df_st2 = df[df["st1_gold"] == 1].reset_index(drop=True)
    conf_st2 = pd.Series(np.where(df_st2["st2_pred"] == "IMP", df_st2["st2_prob_IMP"], 1.0 - df_st2["st2_prob_IMP"]))
    cms["ST2"] = analyze_subtask(
        df_st2, "ST2", "st2_gold", "st2_pred", ["PPP", "IMP"], conf_st2, out_dir, args.exp, args.top_k
    )

    # ST3: valutato solo sulle vere implicature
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
        args.exp,
        args.top_k,
    )

    compare_two_models(pred_dir, args.exp, args.compare)
    save_plots(cms, metrics_path, args.exp, results_dir / "plots")


if __name__ == "__main__":
    main()