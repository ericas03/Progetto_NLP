import re
from pathlib import Path
import pandas as pd
from utils import load_config, read_impols_csv


SPAN_PATTERN = re.compile(r"<s>(.*?)</s>", flags=re.DOTALL)


def format_span_text(
    text: str, start_tok: str = "[TGT]", end_tok: str = "[/TGT]"
) -> tuple[str, str, str, str]:
    """
    Converte <s>...</s> in [TGT]...[/TGT] ed estrae separatamente:
    - testo completo marcato
    - segmento target (span)
    - contesto precedente (left_context)
    - contesto successivo (right_context)
    """
    match = SPAN_PATTERN.search(text)
    if match:
        target_span = match.group(1).strip()
        left_ctx = text[: match.start()].strip()
        right_ctx = text[match.end() :].strip()
    else:
        target_span = text.strip()
        left_ctx = ""
        right_ctx = ""

    formatted_text = text.replace("<s>", f" {start_tok} ").replace("</s>", f" {end_tok} ")
    formatted_text = re.sub(r"\s+", " ", formatted_text).strip()
    return formatted_text, target_span, left_ctx, right_ctx


def load_unified_split(split: str = "train", config_path: str = "config/config.yaml") -> pd.DataFrame:
    """Unisce i 3 CSV di train (o test) tramite 'id' in un unico DataFrame strutturato."""
    cfg = load_config(config_path)
    base_dir = Path(cfg["paths"]["train_dir"] if split == "train" else cfg["paths"]["test_dir"])
    start_tok = cfg["models"]["span_start_token"]
    end_tok = cfg["models"]["span_end_token"]

    df1 = read_impols_csv(base_dir / f"impols_task1.{split}.csv").rename(columns={"tag": "st1_label"})
    df2 = read_impols_csv(base_dir / f"impols_task2.{split}.csv")[["id", "tag"]].rename(columns={"tag": "st2_label"})
    df3 = read_impols_csv(base_dir / f"impols_task3.{split}.csv")[["id", "tag"]].rename(columns={"tag": "st3_label"})

    df = df1.merge(df2, on="id", how="left").merge(df3, on="id", how="left")
    df["id"] = df["id"].astype(str)
    df["st1_label"] = df["st1_label"].astype(int)

    parsed = df["text"].apply(lambda t: format_span_text(str(t), start_tok, end_tok))
    df["text_marked"] = [p[0] for p in parsed]
    df["span_text"] = [p[1] for p in parsed]
    df["left_context"] = [p[2] for p in parsed]
    df["right_context"] = [p[3] for p in parsed]

    return df.rename(columns={"text": "text_raw"})