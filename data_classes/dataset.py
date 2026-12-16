import re
from pathlib import Path
import pandas as pd
import torch
from torch.utils.data import Dataset
from utils import load_config, read_impols_csv

# Regex per individuare lo span annotato con <s>...</s> anche su più righe
SPAN_PATTERN = re.compile(r"<s>(.*?)</s>", flags=re.DOTALL)

# Mappature bidirezionali etichetta <-> indice numerico per ST2 e ST3
ST2_LABEL2ID = {"PPP": 0, "IMP": 1}
ST2_ID2LABEL = {0: "PPP", 1: "IMP"}

ST3_LABEL2ID = {"IMPconv": 0, "IMPgen": 1, "IMPcvrs": 2}
ST3_ID2LABEL = {0: "IMPconv", 1: "IMPgen", 2: "IMPcvrs"}


def format_span_text(
    text: str, start_tok: str = "[TGT]", end_tok: str = "[/TGT]"
) -> tuple[str, str, str, str]:
    """
    Sostituisce <s>...</s> con i token speciali [TGT] e [/TGT] ed estrae
    il testo completo marcato, il segmento target (span), il contesto precedente e il contesto successivo.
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

    # Inserisce spazi attorno ai marcatori per evitare che si fondano con le parole adiacenti
    formatted_text = text.replace("<s>", f" {start_tok} ").replace("</s>", f" {end_tok} ")
    formatted_text = re.sub(r"\s+", " ", formatted_text).strip()
    return formatted_text, target_span, left_ctx, right_ctx


def center_window_around_span(
    text_marked: str, start_tok: str = "[TGT]", max_words: int = 180
) -> str:
    """Ritaglia una finestra di al massimo `max_words` parole centrata su [TGT] per evitare troncamenti dello span."""
    words = text_marked.split()
    if len(words) <= max_words or start_tok not in words:
        return text_marked

    tgt_idx = words.index(start_tok)
    half = max_words // 2
    start = max(0, tgt_idx - half)
    end = min(len(words), start + max_words)

    # Se la finestra tocca la fine del testo, arretra l'inizio per mantenere comunque `max_words` parole
    if end - start < max_words:
        start = max(0, end - max_words)
    return " ".join(words[start:end])


def load_unified_split(split: str = "train", config_path: str = "config/config.yaml") -> pd.DataFrame:
    """Carica i 3 CSV di un split (train o test), li unisce tramite 'id' e separa span e contesti."""
    cfg = load_config(config_path)
    base_dir = Path(cfg["paths"]["train_dir"] if split == "train" else cfg["paths"]["test_dir"])
    start_tok = cfg["models"]["span_start_token"]
    end_tok = cfg["models"]["span_end_token"]

    # Lettura dei tre file tabellari del task
    df1 = read_impols_csv(base_dir / f"impols_task1.{split}.csv").rename(columns={"tag": "st1_label"})
    df2 = read_impols_csv(base_dir / f"impols_task2.{split}.csv")[["id", "tag"]].rename(columns={"tag": "st2_label"})
    df3 = read_impols_csv(base_dir / f"impols_task3.{split}.csv")[["id", "tag"]].rename(columns={"tag": "st3_label"})

    # Merge a sinistra su ST1, gli esempi non applicabili a ST2/ST3 restano NaN
    df = df1.merge(df2, on="id", how="left").merge(df3, on="id", how="left")
    df["id"] = df["id"].astype(str)
    df["st1_label"] = df["st1_label"].astype(int)

    # Estrazione del testo marcato, dello span target e dei due contesti laterali
    parsed = df["text"].apply(lambda t: format_span_text(str(t), start_tok, end_tok))
    df["text_marked"] = [p[0] for p in parsed]
    df["span_text"] = [p[1] for p in parsed]
    df["left_context"] = [p[2] for p in parsed]
    df["right_context"] = [p[3] for p in parsed]

    return df.rename(columns={"text": "text_raw"})


class IMPOLSTextDataset(Dataset):
    """Dataset PyTorch per i modelli Transformer testuali con finestra centrata sullo span target."""
    def __init__(self, df: pd.DataFrame, tokenizer, max_length: int = 256, start_tok: str = "[TGT]"):
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.start_tok = start_tok
        # Stima delle parole (~0.7 parole per subword) per restare entro max_length token
        self.max_words = max(120, int(max_length * 0.7))

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        row = self.df.iloc[idx]
        text = center_window_around_span(row["text_marked"], self.start_tok, max_words=self.max_words)
        # Tokenizzazione senza padding fisso, il padding viene applicato dinamicamente per batchdt
        enc = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )

        # Le etichette assenti (NaN) vengono mappate a -100 per essere ignorate dalla CrossEntropyLoss
        st1 = int(row["st1_label"])
        st2 = ST2_LABEL2ID[row["st2_label"]] if pd.notna(row["st2_label"]) else -100
        st3 = ST3_LABEL2ID[row["st3_label"]] if pd.notna(row["st3_label"]) else -100

        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "st1_label": torch.tensor(st1, dtype=torch.long),
            "st2_label": torch.tensor(st2, dtype=torch.long),
            "st3_label": torch.tensor(st3, dtype=torch.long),
        }


def collate_impols_batch(batch: list[dict[str, torch.Tensor]], pad_token_id: int = 0) -> dict[str, torch.Tensor]:
    """Applica padding dinamico fino alla lunghezza massima del singolo batch per ridurre memoria e calcolo."""
    max_len = max(item["input_ids"].size(0) for item in batch)
    batch_size = len(batch)

    input_ids = torch.full((batch_size, max_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((batch_size, max_len), dtype=torch.long)

    for i, item in enumerate(batch):
        seq_len = item["input_ids"].size(0)
        input_ids[i, :seq_len] = item["input_ids"]
        attention_mask[i, :seq_len] = item["attention_mask"]

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "st1_label": torch.stack([item["st1_label"] for item in batch]),
        "st2_label": torch.stack([item["st2_label"] for item in batch]),
        "st3_label": torch.stack([item["st3_label"] for item in batch]),
    }