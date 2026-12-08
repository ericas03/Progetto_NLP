from pathlib import Path
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from utils import load_config, read_impols_csv, save_json


def inspect_csv_folder(folder: Path) -> dict[str, pd.DataFrame]:
    csv_files = sorted(folder.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"Nessun file .csv trovato in {folder}")

    dfs = {}
    print(f"\n=== CONTENUTO {folder} ===")
    for csv_file in csv_files:
        df = read_impols_csv(csv_file)
        dfs[csv_file.name] = df
        print(f"- {csv_file.name}: {df.shape[0]} righe x {df.shape[1]} colonne | Colonne: {list(df.columns)}")
    return dfs


def verify_audio_files(df: pd.DataFrame, audio_dir: Path, id_col: str) -> dict[str, int]:
    if not audio_dir.exists():
        print(f"ATTENZIONE: cartella {audio_dir} non trovata.")
        return {"expected": len(df), "found": 0, "empty": 0}

    mp3_files = {p.stem: p for p in audio_dir.glob("*.mp3")}
    ids = df[id_col].astype(str).tolist()
    matched = [i for i in ids if i in mp3_files]
    empty = [i for i in matched if mp3_files[i].stat().st_size == 0]
    print(f"Audio in {audio_dir.name}: {len(matched)}/{len(ids)} presenti | Vuoti (0 byte): {len(empty)}")
    return {"expected": len(ids), "found": len(matched), "empty": len(empty)}


def main() -> None:
    cfg = load_config()
    paths = cfg["paths"]

    Path(paths["processed_dir"]).mkdir(parents=True, exist_ok=True)
    Path(paths["checkpoints_dir"]).mkdir(parents=True, exist_ok=True)
    Path(paths["results_dir"]).mkdir(parents=True, exist_ok=True)

    train_dfs = inspect_csv_folder(Path(paths["train_dir"]))
    test_dfs = inspect_csv_folder(Path(paths["test_dir"]))

    st1_train_name = max(train_dfs, key=lambda k: len(train_dfs[k]))
    st1_test_name = max(test_dfs, key=lambda k: len(test_dfs[k]))
    df_train_full = train_dfs[st1_train_name]
    df_test_full = test_dfs[st1_test_name]

    print(f"\n=== ESEMPIO PRIMA RIGA ({st1_train_name}) ===")
    for col, val in df_train_full.iloc[0].items():
        print(f"  {col}: {val}")

    eda_report: dict = {"train_distributions": {}, "audio_check": {}, "speakers": {}}

    print("\n=== DISTRIBUZIONE CLASSI NEI 3 SUBTASK (TRAIN) ===")
    for name, df in train_dfs.items():
        candidate_labels = [c for c in df.columns if df[c].nunique() <= 10 and "year" not in c.lower()]
        for col in candidate_labels:
            counts = df[col].value_counts(dropna=False).to_dict()
            eda_report["train_distributions"][f"{name}_{col}"] = {str(k): int(v) for k, v in counts.items()}
            print(f"\n[{name}] -> {col}:")
            print(df[col].value_counts(dropna=False))

    id_col = next((c for c in df_train_full.columns if "id" in c.lower()), df_train_full.columns[0])
    speaker_col = next((c for c in df_train_full.columns if "speaker" in c.lower() or "oratore" in c.lower()), None)
    st1_label_col = [c for c in df_train_full.columns if df_train_full[c].nunique() <= 10 and "year" not in c.lower()][0]

    print("\n=== VERIFICA INTEGRITÀ AUDIO ===")
    eda_report["audio_check"]["train"] = verify_audio_files(df_train_full, Path(paths["audio_train_dir"]), id_col)
    eda_report["audio_check"]["test"] = verify_audio_files(df_test_full, Path(paths["audio_test_dir"]), id_col)

    if speaker_col:
        train_speakers = set(df_train_full[speaker_col].dropna().unique())
        test_speakers = set(df_test_full[speaker_col].dropna().unique())
        eda_report["speakers"] = {
            "train_unique": len(train_speakers),
            "test_unique": len(test_speakers),
            "overlap": len(train_speakers & test_speakers),
        }
        print(f"\nOratori unici -> Train: {len(train_speakers)} | Test: {len(test_speakers)} | In comune: {len(train_speakers & test_speakers)}")

        sgkf = StratifiedGroupKFold(
            n_splits=cfg["cv"]["n_splits"],
            shuffle=True,
            random_state=cfg["seed"],
        )
        folds = {}
        for fold_idx, (tr_idx, va_idx) in enumerate(
            sgkf.split(df_train_full, df_train_full[st1_label_col], groups=df_train_full[speaker_col])
        ):
            folds[f"fold_{fold_idx}"] = {
                "train_ids": df_train_full.iloc[tr_idx][id_col].astype(str).tolist(),
                "val_ids": df_train_full.iloc[va_idx][id_col].astype(str).tolist(),
            }
            print(f"Fold {fold_idx}: train={len(tr_idx)} | val={len(va_idx)}")

        save_json(folds, paths["folds_file"])
        print(f"\nSplit salvato correttamente in: {paths['folds_file']}")

    save_json(eda_report, Path(paths["results_dir"]) / "eda_summary.json")
    print("Report EDA salvato in: results/eda_summary.json")


if __name__ == "__main__":
    main()