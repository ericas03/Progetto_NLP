import argparse
import json
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from data_classes.dataset import load_unified_split
from train_audio import FEATURE_SPECS, ST3_CLASSES, get_prob_for_class, load_audio_matrix, update_metrics_summary
from utils import load_config


# Mappatura delle etichette testuali di ST2 e ST3 in indici numerici
ST2_CLASSES = ["PPP", "IMP"]
ST2_TO_ID = {c: i for i, c in enumerate(ST2_CLASSES)}
ST3_TO_ID = {c: i for i, c in enumerate(ST3_CLASSES)}


def set_seed(seed: int) -> None:
    """Fissa i seed per rendere riproducibili gli esperimenti."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def load_aligned_oofs(results_dir: Path, text_exp: str, audio_exp: str) -> pd.DataFrame:
    """Carica le predizioni di testo e audio e le allinea per ID, verificando che i fold coincidano."""
    pred_dir = results_dir / "predictions"
    text_path = pred_dir / f"oof_{text_exp}.csv"
    audio_path = pred_dir / f"oof_{audio_exp}.csv"

    if not text_path.exists():
        raise FileNotFoundError(f"OOF testo non trovato: {text_path}")
    if not audio_path.exists():
        raise FileNotFoundError(f"OOF audio non trovato: {audio_path}")

    df_t = pd.read_csv(text_path)
    df_a = pd.read_csv(audio_path)
    df_t["id"] = df_t["id"].astype(str)
    df_a["id"] = df_a["id"].astype(str)

    prob_cols = [
        "st1_prob_1",
        "st2_prob_IMP",
        "st3_prob_IMPconv",
        "st3_prob_IMPgen",
        "st3_prob_IMPcvrs",
    ]
    merged = df_t.merge(
        df_a[["id", "fold"] + prob_cols],
        on="id",
        suffixes=("_text", "_audio"),
        how="inner",
    )
    if len(merged) != len(df_t):
        raise ValueError(f"Disallineamento ID tra {text_exp} ({len(df_t)}) e {audio_exp} ({len(merged)})")
    if not (merged["fold_text"] == merged["fold_audio"]).all():
        raise ValueError("I fold di testo e audio non coincidono!")

    merged["fold"] = merged["fold_text"].astype(int)
    return merged


def best_alpha_binary(y_true: np.ndarray, p_text: np.ndarray, p_audio: np.ndarray, grid: np.ndarray) -> float:
    """Cerca su una griglia il peso alpha ottimale (su Macro-F1) per combinare probabilità binarie."""
    best_a, best_score = 1.0, -1.0
    for a in grid:
        p = a * p_text + (1.0 - a) * p_audio
        pred = (p >= 0.5).astype(int)
        score = f1_score(y_true, pred, average="macro", zero_division=0)
        if score > best_score:
            best_score = score
            best_a = float(a)
    return best_a


def best_alpha_multiclass(y_true: np.ndarray, P_text: np.ndarray, P_audio: np.ndarray, grid: np.ndarray) -> float:
    """Cerca il peso alpha ottimale (su Macro-F1) per combinare probabilità multiclasse (ST3)."""
    best_a, best_score = 1.0, -1.0
    for a in grid:
        P = a * P_text + (1.0 - a) * P_audio
        pred_idx = np.argmax(P, axis=1)
        pred = np.array([ST3_CLASSES[i] for i in pred_idx])
        score = f1_score(y_true, pred, labels=ST3_CLASSES, average="macro", zero_division=0)
        if score > best_score:
            best_score = score
            best_a = float(a)
    return best_a


def run_late_blend(results_dir: Path, text_exp: str, audio_exp: str, exp_name: str) -> None:
    """Late fusion tramite media pesata delle probabilità OOF (peso alpha stimato solo sui fold di train)."""
    df = load_aligned_oofs(results_dir, text_exp, audio_exp)
    grid = np.linspace(0.0, 1.0, 21)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    print(f"\n[Late Blend] Modello: {exp_name} (text={text_exp}, audio={audio_exp})")
    oof_records = []
    fold_metrics = []

    for fold_idx in sorted(df["fold"].unique()):
        # Split train/val con i 5 fold speaker-disjoint
        tr = df[df["fold"] != fold_idx]
        va = df[df["fold"] == fold_idx]

        # ST1: stima alpha su train e applicazione su val
        a1 = best_alpha_binary(
            tr["st1_gold"].astype(int).values,
            tr["st1_prob_1_text"].values,
            tr["st1_prob_1_audio"].values,
            grid,
        )
        p1_va = a1 * va["st1_prob_1_text"].values + (1.0 - a1) * va["st1_prob_1_audio"].values
        st1_pred = (p1_va >= 0.5).astype(int)
        st1_f1 = f1_score(va["st1_gold"].astype(int).values, st1_pred, average="macro", zero_division=0)

        # ST2: calcolato solo sugli esempi impliciti
        tr_st2 = tr[tr["st1_gold"].astype(int) == 1]
        va_st2_mask = (va["st1_gold"].astype(int) == 1).values
        a2 = best_alpha_binary(
            (tr_st2["st2_gold"].astype(str) == "IMP").astype(int).values,
            tr_st2["st2_prob_IMP_text"].values,
            tr_st2["st2_prob_IMP_audio"].values,
            grid,
        )
        p2_va = a2 * va["st2_prob_IMP_text"].values + (1.0 - a2) * va["st2_prob_IMP_audio"].values
        st2_pred_all = np.where(p2_va >= 0.5, "IMP", "PPP")
        st2_f1 = f1_score(
            va.loc[va_st2_mask, "st2_gold"].astype(str).values,
            st2_pred_all[va_st2_mask],
            labels=ST2_CLASSES,
            average="macro",
            zero_division=0,
        )

        # ST3: calcolato solo sulle implicature
        st3_t_cols = [f"st3_prob_{c}_text" for c in ST3_CLASSES]
        st3_a_cols = [f"st3_prob_{c}_audio" for c in ST3_CLASSES]
        tr_st3 = tr[tr["st2_gold"].astype(str) == "IMP"]
        va_st3_mask = (va["st2_gold"].astype(str) == "IMP").values
        a3 = best_alpha_multiclass(
            tr_st3["st3_gold"].astype(str).values,
            tr_st3[st3_t_cols].values,
            tr_st3[st3_a_cols].values,
            grid,
        )
        P3_va = a3 * va[st3_t_cols].values + (1.0 - a3) * va[st3_a_cols].values
        st3_pred_all = np.array([ST3_CLASSES[i] for i in np.argmax(P3_va, axis=1)])
        st3_f1 = f1_score(
            va.loc[va_st3_mask, "st3_gold"].astype(str).values,
            st3_pred_all[va_st3_mask],
            labels=ST3_CLASSES,
            average="macro",
            zero_division=0,
        )

        avg_f1 = float(np.mean([st1_f1, st2_f1, st3_f1]))
        print(
            f"  Fold {fold_idx} | alpha(text)=({a1:.2f}, {a2:.2f}, {a3:.2f}) | "
            f"ST1={st1_f1:.4f} | ST2={st2_f1:.4f} | ST3={st3_f1:.4f} | AVG={avg_f1:.4f}"
        )

        fold_metrics.append({
            "timestamp": timestamp,
            "experiment": exp_name,
            "modality": "multimodal",
            "fold": int(fold_idx),
            "st1_f1": round(st1_f1, 6),
            "st2_f1": round(st2_f1, 6),
            "st3_f1": round(st3_f1, 6),
            "macro_f1_avg": round(avg_f1, 6),
        })

        for i, row in enumerate(va.itertuples(index=False)):
            oof_records.append({
                "id": str(row.id),
                "fold": int(fold_idx),
                "st1_gold": int(row.st1_gold),
                "st1_pred": int(st1_pred[i]),
                "st1_prob_1": float(p1_va[i]),
                "st2_gold": row.st2_gold,
                "st2_pred": st2_pred_all[i],
                "st2_prob_IMP": float(p2_va[i]),
                "st3_gold": row.st3_gold,
                "st3_pred": st3_pred_all[i],
                "st3_prob_IMPconv": float(P3_va[i, 0]),
                "st3_prob_IMPgen": float(P3_va[i, 1]),
                "st3_prob_IMPcvrs": float(P3_va[i, 2]),
            })

    finalize_and_save(results_dir, exp_name, timestamp, fold_metrics, oof_records)


def prob_to_logit(p: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """Converte probabilità in log-odds con clipping per evitare infiniti."""
    p_clip = np.clip(p, eps, 1.0 - eps)
    return np.log(p_clip / (1.0 - p_clip))


def run_late_stack(results_dir: Path, text_exp: str, audio_exp: str, exp_name: str, seed: int) -> None:
    """Late fusion con stacking: allena una Regressione Logistica sui logit OOF di testo e audio."""
    df = load_aligned_oofs(results_dir, text_exp, audio_exp)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    print(f"\n[Late Stacking] Modello: {exp_name} (text={text_exp}, audio={audio_exp})")
    oof_records = []
    fold_metrics = []

    st3_t_cols = [f"st3_prob_{c}_text" for c in ST3_CLASSES]
    st3_a_cols = [f"st3_prob_{c}_audio" for c in ST3_CLASSES]

    for fold_idx in sorted(df["fold"].unique()):
        tr = df[df["fold"] != fold_idx]
        va = df[df["fold"] == fold_idx]

        # Meta-classificatore ST1
        X1_tr = prob_to_logit(tr[["st1_prob_1_text", "st1_prob_1_audio"]].values)
        X1_va = prob_to_logit(va[["st1_prob_1_text", "st1_prob_1_audio"]].values)
        m1 = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=0.5, max_iter=1000, random_state=seed + int(fold_idx))),
        ])
        m1.fit(X1_tr, tr["st1_gold"].astype(int).values)
        st1_pred = m1.predict(X1_va).astype(int)
        st1_prob_1 = get_prob_for_class(m1.predict_proba(X1_va), m1.classes_, 1)
        st1_f1 = f1_score(va["st1_gold"].astype(int).values, st1_pred, average="macro", zero_division=0)

        # Meta-classificatore ST2
        tr_st2 = tr[tr["st1_gold"].astype(int) == 1]
        va_st2_mask = (va["st1_gold"].astype(int) == 1).values
        X2_tr = prob_to_logit(tr_st2[["st2_prob_IMP_text", "st2_prob_IMP_audio"]].values)
        X2_va = prob_to_logit(va[["st2_prob_IMP_text", "st2_prob_IMP_audio"]].values)
        m2 = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=0.5, max_iter=1000, random_state=seed + 100 + int(fold_idx))),
        ])
        m2.fit(X2_tr, tr_st2["st2_gold"].astype(str).values)
        st2_pred_all = m2.predict(X2_va)
        st2_prob_imp = get_prob_for_class(m2.predict_proba(X2_va), m2.classes_, "IMP")
        st2_f1 = f1_score(
            va.loc[va_st2_mask, "st2_gold"].astype(str).values,
            st2_pred_all[va_st2_mask],
            labels=ST2_CLASSES,
            average="macro",
            zero_division=0,
        )

        # Meta-classificatore ST3
        tr_st3 = tr[tr["st2_gold"].astype(str) == "IMP"]
        va_st3_mask = (va["st2_gold"].astype(str) == "IMP").values
        X3_tr = prob_to_logit(tr_st3[st3_t_cols + st3_a_cols].values)
        X3_va = prob_to_logit(va[st3_t_cols + st3_a_cols].values)
        m3 = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=0.5, max_iter=1000, random_state=seed + 200 + int(fold_idx))),
        ])
        m3.fit(X3_tr, tr_st3["st3_gold"].astype(str).values)
        st3_pred_all = m3.predict(X3_va)
        st3_probs = m3.predict_proba(X3_va)
        p_conv = get_prob_for_class(st3_probs, m3.classes_, "IMPconv")
        p_gen = get_prob_for_class(st3_probs, m3.classes_, "IMPgen")
        p_cvrs = get_prob_for_class(st3_probs, m3.classes_, "IMPcvrs")
        st3_f1 = f1_score(
            va.loc[va_st3_mask, "st3_gold"].astype(str).values,
            st3_pred_all[va_st3_mask],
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
            "modality": "multimodal",
            "fold": int(fold_idx),
            "st1_f1": round(st1_f1, 6),
            "st2_f1": round(st2_f1, 6),
            "st3_f1": round(st3_f1, 6),
            "macro_f1_avg": round(avg_f1, 6),
        })

        for i, row in enumerate(va.itertuples(index=False)):
            oof_records.append({
                "id": str(row.id),
                "fold": int(fold_idx),
                "st1_gold": int(row.st1_gold),
                "st1_pred": int(st1_pred[i]),
                "st1_prob_1": float(st1_prob_1[i]),
                "st2_gold": row.st2_gold,
                "st2_pred": st2_pred_all[i],
                "st2_prob_IMP": float(st2_prob_imp[i]),
                "st3_gold": row.st3_gold,
                "st3_pred": st3_pred_all[i],
                "st3_prob_IMPconv": float(p_conv[i]),
                "st3_prob_IMPgen": float(p_gen[i]),
                "st3_prob_IMPcvrs": float(p_cvrs[i]),
            })

    finalize_and_save(results_dir, exp_name, timestamp, fold_metrics, oof_records)


#Feature Fusion
class MultimodalSpanDataset(Dataset):
    """Dataset PyTorch che restituisce token testuali, maschera dello span target e feature audio."""

    def __init__(
        self,
        df: pd.DataFrame,
        X_audio: np.ndarray,
        tokenizer,
        max_length: int,
        start_token_id: int,
        end_token_id: int,
    ):
        self.df = df.reset_index(drop=True)
        self.X_audio = X_audio.astype(np.float32)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.start_token_id = start_token_id
        self.end_token_id = end_token_id

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]
        text = str(row["text_marked"])
        enc = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].squeeze(0)
        attention_mask = enc["attention_mask"].squeeze(0)

        # Costruzione della maschera sui token compresi tra [TGT] e [/TGT]
        span_mask = torch.zeros_like(attention_mask, dtype=torch.float32)
        starts = (input_ids == self.start_token_id).nonzero(as_tuple=True)[0]
        ends = (input_ids == self.end_token_id).nonzero(as_tuple=True)[0]

        if len(starts) > 0 and len(ends) > 0 and int(ends[0]) > int(starts[0]) + 1:
            span_mask[int(starts[0]) + 1 : int(ends[0])] = 1.0
        elif len(starts) > 0 and int(starts[0]) + 1 < int(attention_mask.sum()):
            # Fallback se lo span è stato troncato prima di [/TGT]
            span_mask[int(starts[0]) + 1 : int(attention_mask.sum())] = 1.0
        else:
            span_mask = attention_mask.float()

        # Etichette: -100 indica esempi da ignorare nella CrossEntropyLoss
        y_st1 = int(row["st1_label"])
        y_st2 = ST2_TO_ID[str(row["st2_label"])] if y_st1 == 1 and pd.notna(row["st2_label"]) else -100
        y_st3 = (
            ST3_TO_ID[str(row["st3_label"])]
            if y_st2 == ST2_TO_ID["IMP"] and pd.notna(row["st3_label"])
            else -100
        )

        return {
            "id": str(row["id"]),
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "span_mask": span_mask,
            "audio_feat": torch.from_numpy(self.X_audio[idx]),
            "y_st1": torch.tensor(y_st1, dtype=torch.long),
            "y_st2": torch.tensor(y_st2, dtype=torch.long),
            "y_st3": torch.tensor(y_st3, dtype=torch.long),
        }


class MultimodalMultiTaskNet(nn.Module):
    """
    Combina il testo con le feature audio proiettate alla stessa dimensione,
    usando un gate appreso per aggiungere l'audio al testo solo dove aiuta la classificazione.
    """

    def __init__(self, text_model_name: str, vocab_size: int, audio_dim: int, dropout: float = 0.2):
        super().__init__()
        self.text_encoder = AutoModel.from_pretrained(text_model_name)
        self.text_encoder.resize_token_embeddings(vocab_size)
        hidden_dim = self.text_encoder.config.hidden_size

        # Proietta la concatenazione [CLS ; span_mean] -> hidden_dim
        self.text_proj = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Porta le feature audio alla stessa dimensione dell'encoder testuale
        self.audio_map = nn.Sequential(
            nn.Linear(audio_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Bias negativo per partire quasi chiuso e non disturbare il testo all'inizio
        self.fusion_gate = nn.Linear(hidden_dim * 2, hidden_dim)
        nn.init.constant_(self.fusion_gate.bias, -2.0)

        self.fusion_norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

        # Tre head di classificazione condivise per ST1, ST2 e ST3
        self.head_st1 = nn.Linear(hidden_dim, 2)
        self.head_st2 = nn.Linear(hidden_dim, 2)
        self.head_st3 = nn.Linear(hidden_dim, 3)

    def forward(self, input_ids, attention_mask, span_mask, audio_feat):
        outputs = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask)
        seq_out = outputs.last_hidden_state

        # Rappresentazione globale ([CLS]) + media dei token dentro lo span target
        h_cls = seq_out[:, 0, :]
        denom = span_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        h_span = (seq_out * span_mask.unsqueeze(-1)).sum(dim=1) / denom

        h_text = self.text_proj(torch.cat([h_cls, h_span], dim=-1))
        h_audio = self.audio_map(audio_feat)

        # Fusione residuale pesata dal gate
        gate = torch.sigmoid(self.fusion_gate(torch.cat([h_text, h_audio], dim=-1)))
        h_fused = self.dropout(self.fusion_norm(h_text + gate * h_audio))

        return (
            self.head_st1(h_fused),
            self.head_st2(h_fused),
            self.head_st3(h_fused),
        )


def compute_balanced_weights(labels: np.ndarray, n_classes: int, device: torch.device) -> torch.Tensor:
    """Calcola i pesi inversamente proporzionali alla frequenza delle classi per bilanciare la loss."""
    valid = labels[labels >= 0]
    present = np.unique(valid)
    weights = np.ones(n_classes, dtype=np.float32)
    if len(present) > 0:
        cw = compute_class_weight(class_weight="balanced", classes=present, y=valid)
        for cls_id, w in zip(present, cw):
            weights[int(cls_id)] = float(w)
    return torch.tensor(weights, dtype=torch.float32, device=device)


@torch.no_grad()
def evaluate_multimodal(model: nn.Module, loader: DataLoader, df_va: pd.DataFrame, fold_idx: int, device: torch.device):
    """Valuta il modello su un fold di validazione, calcola le Macro-F1 e raccoglie le predizioni OOF."""
    model.eval()
    p1_list, p2_list, p3_list = [], [], []

    for batch in loader:
        l1, l2, l3 = model(
            batch["input_ids"].to(device),
            batch["attention_mask"].to(device),
            batch["span_mask"].to(device),
            batch["audio_feat"].to(device),
        )
        p1_list.append(torch.softmax(l1, dim=-1)[:, 1].cpu().numpy())
        p2_list.append(torch.softmax(l2, dim=-1)[:, 1].cpu().numpy())
        p3_list.append(torch.softmax(l3, dim=-1).cpu().numpy())

    p1 = np.concatenate(p1_list, axis=0)
    p2 = np.concatenate(p2_list, axis=0)
    P3 = np.concatenate(p3_list, axis=0)

    st1_pred = (p1 >= 0.5).astype(int)
    st2_pred_all = np.where(p2 >= 0.5, "IMP", "PPP")
    st3_pred_all = np.array([ST3_CLASSES[i] for i in np.argmax(P3, axis=1)])

    st1_f1 = f1_score(df_va["st1_label"].astype(int).values, st1_pred, average="macro", zero_division=0)
    st2_mask = (df_va["st1_label"].astype(int) == 1).values
    st2_f1 = f1_score(
        df_va.loc[st2_mask, "st2_label"].astype(str).values,
        st2_pred_all[st2_mask],
        labels=ST2_CLASSES,
        average="macro",
        zero_division=0,
    )
    st3_mask = (df_va["st2_label"].astype(str) == "IMP").values
    st3_f1 = f1_score(
        df_va.loc[st3_mask, "st3_label"].astype(str).values,
        st3_pred_all[st3_mask],
        labels=ST3_CLASSES,
        average="macro",
        zero_division=0,
    )
    avg_f1 = float(np.mean([st1_f1, st2_f1, st3_f1]))

    oof_rows = []
    for i, row in enumerate(df_va.reset_index(drop=True).itertuples(index=False)):
        oof_rows.append({
            "id": str(row.id),
            "fold": int(fold_idx),
            "st1_gold": int(row.st1_label),
            "st1_pred": int(st1_pred[i]),
            "st1_prob_1": float(p1[i]),
            "st2_gold": row.st2_label,
            "st2_pred": st2_pred_all[i],
            "st2_prob_IMP": float(p2[i]),
            "st3_gold": row.st3_label,
            "st3_pred": st3_pred_all[i],
            "st3_prob_IMPconv": float(P3[i, 0]),
            "st3_prob_IMPgen": float(P3[i, 1]),
            "st3_prob_IMPcvrs": float(P3[i, 2]),
        })

    return st1_f1, st2_f1, st3_f1, avg_f1, oof_rows


def run_feature_fusion(cfg: dict, args) -> None:
    """Addestra e valuta la rete multimodale multi-task sui 5 fold speaker-disjoint."""
    seed = int(cfg["seed"])
    set_seed(seed)

    model_name = cfg["models"]["umberto_name"] if args.text_model == "umberto" else cfg["models"]["bert_name"]
    max_length = int(cfg["models"]["max_length"])
    start_tok = cfg["models"]["span_start_token"]
    end_tok = cfg["models"]["span_end_token"]

    features_dir = Path(cfg["audio"]["features_dir"])
    results_dir = Path(cfg["paths"]["results_dir"])
    exp_name = args.exp_name or f"mm_fusion_{args.text_model}_{args.audio_feature}"
    ckpt_dir = Path(cfg["paths"]["checkpoints_dir"]) / exp_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    df = load_unified_split("train").reset_index(drop=True)
    X_audio_all = load_audio_matrix(features_dir, args.audio_feature, df["id"])
    with open(cfg["paths"]["folds_file"], "r", encoding="utf-8") as f:
        folds = json.load(f)

    # Aggiunta dei token speciali per delimitare lo span target
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.add_special_tokens({"additional_special_tokens": [start_tok, end_tok]})
    start_id = tokenizer.convert_tokens_to_ids(start_tok)
    end_id = tokenizer.convert_tokens_to_ids(end_tok)

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    id_series = df["id"].astype(str)
    all_oof_rows = []
    fold_metrics = []

    print(
        f"\n{exp_name} (Feature Fusion | {args.text_model} + {args.audio_feature} "
        f"| device={device} | freeze_text={args.freeze_text})"
    )

    for fold_idx in range(len(folds)):
        fold_oof_file = ckpt_dir / f"fold_{fold_idx}_oof.csv"
        fold_met_file = ckpt_dir / f"fold_{fold_idx}_metrics.json"
        fold_pt_file = ckpt_dir / f"fold_{fold_idx}_best.pt"

        # Se --resume è attivo, salta i fold già completati
        if args.resume and fold_oof_file.exists() and fold_met_file.exists():
            print(f"Fold {fold_idx} già completato, carico da {ckpt_dir}")
            all_oof_rows.extend(pd.read_csv(fold_oof_file).to_dict(orient="records"))
            with open(fold_met_file, "r", encoding="utf-8") as f:
                fold_metrics.append(json.load(f))
            continue

        set_seed(seed + fold_idx)
        finfo = folds[f"fold_{fold_idx}"]
        train_ids = set(str(x) for x in finfo["train_ids"])
        val_key = "val_ids" if "val_ids" in finfo else ("valid_ids" if "valid_ids" in finfo else "test_ids")
        val_ids = set(str(x) for x in finfo[val_key])

        tr_mask = id_series.isin(train_ids).values
        va_mask = id_series.isin(val_ids).values

        df_tr = df[tr_mask].reset_index(drop=True)
        df_va = df[va_mask].reset_index(drop=True)

        # StandardScaler fittato solo sul training fold per evitare leakage
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_audio_all[tr_mask]).astype(np.float32)
        X_va = scaler.transform(X_audio_all[va_mask]).astype(np.float32)

        ds_tr = MultimodalSpanDataset(df_tr, X_tr, tokenizer, max_length, start_id, end_id)
        ds_va = MultimodalSpanDataset(df_va, X_va, tokenizer, max_length, start_id, end_id)
        dl_tr = DataLoader(ds_tr, batch_size=args.batch_size, shuffle=True)
        dl_va = DataLoader(ds_va, batch_size=max(4, args.batch_size), shuffle=False)

        model = MultimodalMultiTaskNet(
            text_model_name=model_name,
            vocab_size=len(tokenizer),
            audio_dim=X_tr.shape[1],
            dropout=args.dropout,
        ).to(device)

        # Learning rate differenziato: basso per l'encoder pre-addestrato, più alto per proiezioni e teste
        if args.freeze_text:
            for p in model.text_encoder.parameters():
                p.requires_grad = False
            param_groups = [
                {"params": [p for p in model.parameters() if p.requires_grad], "lr": args.head_lr}
            ]
        else:
            encoder_params = list(model.text_encoder.parameters())
            enc_ids = {id(p) for p in encoder_params}
            head_params = [p for p in model.parameters() if id(p) not in enc_ids]
            param_groups = [
                {"params": encoder_params, "lr": args.lr},
                {"params": head_params, "lr": args.head_lr},
            ]

        optimizer = torch.optim.AdamW(param_groups, weight_decay=float(cfg["training"]["weight_decay"]))
        steps_per_epoch = max(1, (len(dl_tr) + args.grad_accum - 1) // args.grad_accum)
        total_steps = steps_per_epoch * args.epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=int(0.1 * total_steps),
            num_training_steps=total_steps,
        )

        # Pesi di classe calcolati solo sul training fold
        y1_tr = df_tr["st1_label"].astype(int).values
        y2_tr = np.array([
            ST2_TO_ID[str(r.st2_label)] if int(r.st1_label) == 1 and pd.notna(r.st2_label) else -100
            for r in df_tr.itertuples(index=False)
        ])
        y3_tr = np.array([
            ST3_TO_ID[str(r.st3_label)] if str(r.st2_label) == "IMP" and pd.notna(r.st3_label) else -100
            for r in df_tr.itertuples(index=False)
        ])

        loss_fn_st1 = nn.CrossEntropyLoss(weight=compute_balanced_weights(y1_tr, 2, device))
        loss_fn_st2 = nn.CrossEntropyLoss(weight=compute_balanced_weights(y2_tr, 2, device), ignore_index=-100)
        loss_fn_st3 = nn.CrossEntropyLoss(weight=compute_balanced_weights(y3_tr, 3, device), ignore_index=-100)

        best_avg = -1.0
        best_tuple = None
        best_oof = None

        print(f"\nFold {fold_idx} (train={len(df_tr)}, val={len(df_va)})")
        for epoch in range(1, args.epochs + 1):
            model.train()
            optimizer.zero_grad()
            running_loss = 0.0

            for step, batch in enumerate(dl_tr, start=1):
                l1, l2, l3 = model(
                    batch["input_ids"].to(device),
                    batch["attention_mask"].to(device),
                    batch["span_mask"].to(device),
                    batch["audio_feat"].to(device),
                )
                t1 = batch["y_st1"].to(device)
                t2 = batch["y_st2"].to(device)
                t3 = batch["y_st3"].to(device)

                # Somma le loss solo sui subtask che hanno almeno un esempio valido nel batch
                loss = loss_fn_st1(l1, t1)
                if (t2 != -100).any():
                    loss = loss + loss_fn_st2(l2, t2)
                if (t3 != -100).any():
                    loss = loss + loss_fn_st3(l3, t3)

                # Gradient accumulation per simulare batch più grandi
                (loss / args.grad_accum).backward()
                running_loss += float(loss.item())

                if step % args.grad_accum == 0 or step == len(dl_tr):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()

            st1_f1, st2_f1, st3_f1, avg_f1, oof_rows = evaluate_multimodal(
                model, dl_va, df_va, fold_idx, device
            )
            print(
                f"Epoch {epoch}/{args.epochs} | loss={running_loss / len(dl_tr):.4f} | "
                f"ST1={st1_f1:.4f} | ST2={st2_f1:.4f} | ST3={st3_f1:.4f} | AVG={avg_f1:.4f}"
            )

            # Salva il checkpoint migliore del fold (inclusi i parametri dello scaler per l'inferenza)
            if avg_f1 > best_avg:
                best_avg = avg_f1
                best_tuple = (st1_f1, st2_f1, st3_f1, avg_f1)
                best_oof = oof_rows
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "scaler_mean": scaler.mean_.astype(np.float32),
                        "scaler_scale": scaler.scale_.astype(np.float32),
                        "text_model_name": model_name,
                        "audio_feature": args.audio_feature,
                        "audio_dim": X_tr.shape[1],
                        "dropout": args.dropout,
                    },
                    fold_pt_file,
                )

        m_row = {
            "timestamp": timestamp,
            "experiment": exp_name,
            "modality": "multimodal",
            "fold": int(fold_idx),
            "st1_f1": round(best_tuple[0], 6),
            "st2_f1": round(best_tuple[1], 6),
            "st3_f1": round(best_tuple[2], 6),
            "macro_f1_avg": round(best_tuple[3], 6),
        }
        pd.DataFrame(best_oof).to_csv(fold_oof_file, index=False)
        with open(fold_met_file, "w", encoding="utf-8") as f:
            json.dump(m_row, f, indent=2)

        all_oof_rows.extend(best_oof)
        fold_metrics.append(m_row)
        print(
            f"  --> BEST Fold {fold_idx} | ST1={best_tuple[0]:.4f} | ST2={best_tuple[1]:.4f} | "
            f"ST3={best_tuple[2]:.4f} | AVG={best_tuple[3]:.4f}"
        )

    finalize_and_save(results_dir, exp_name, timestamp, fold_metrics, all_oof_rows)


def finalize_and_save(
    results_dir: Path,
    exp_name: str,
    timestamp: str,
    fold_metrics: list[dict],
    oof_records: list[dict],
) -> None:
    """Calcola la media sui 5 fold, salva le predizioni OOF e aggiorna metrics_summary.csv."""
    mean_st1 = float(np.mean([r["st1_f1"] for r in fold_metrics]))
    mean_st2 = float(np.mean([r["st2_f1"] for r in fold_metrics]))
    mean_st3 = float(np.mean([r["st3_f1"] for r in fold_metrics]))
    mean_avg = float(np.mean([r["macro_f1_avg"] for r in fold_metrics]))
    print(
        f"MEAN 5-FOLD ({exp_name}) | ST1={mean_st1:.4f} | ST2={mean_st2:.4f} | "
        f"ST3={mean_st3:.4f} | AVG={mean_avg:.4f}"
    )

    fold_metrics.append({
        "timestamp": timestamp,
        "experiment": exp_name,
        "modality": "multimodal",
        "fold": "mean_5fold",
        "st1_f1": round(mean_st1, 6),
        "st2_f1": round(mean_st2, 6),
        "st3_f1": round(mean_st3, 6),
        "macro_f1_avg": round(mean_avg, 6),
    })

    pred_dir = results_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    oof_path = pred_dir / f"oof_{exp_name}.csv"
    pd.DataFrame(oof_records).to_csv(oof_path, index=False)

    update_metrics_summary(results_dir / "metrics_summary.csv", exp_name, fold_metrics)
    print(f"Salvati OOF in {oof_path} e metriche in {results_dir / 'metrics_summary.csv'}")


def main() -> None:
    cfg = load_config()
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        required=True,
        choices=["late_blend", "late_stack", "feature_fusion"],
        help="Strategia di fusione multimodale",
    )
    parser.add_argument("--exp-name", default=None, help="Nome esperimento (opzionale)")

    # Parametri Late Fusion
    parser.add_argument("--text-exp", default="umberto_singletask", help="Nome esperimento testo in results/predictions/")
    parser.add_argument("--audio-exp", default="audio_hubert_logreg", help="Nome esperimento audio in results/predictions/")

    # Parametri Feature Fusion
    parser.add_argument("--text-model", default="umberto", choices=["umberto", "bert"])
    parser.add_argument("--audio-feature", default="hubert", choices=list(FEATURE_SPECS.keys()))
    parser.add_argument("--device", default="cpu", choices=["cpu", "mps"])
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=int(cfg["training"]["epochs"]))
    parser.add_argument("--lr", type=float, default=float(cfg["training"]["learning_rate"]))
    parser.add_argument("--head-lr", type=float, default=5e-4)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--freeze-text", action="store_true", help="Congela il Transformer testuale (test rapido)")
    parser.add_argument("--resume", action="store_true", help="Riprende dai fold già completati")

    args = parser.parse_args()
    results_dir = Path(cfg["paths"]["results_dir"])
    seed = int(cfg["seed"])

    if args.mode == "late_blend":
        exp_name = args.exp_name or f"mm_late_blend_{args.text_exp}__{args.audio_exp}"
        run_late_blend(results_dir, args.text_exp, args.audio_exp, exp_name)
    elif args.mode == "late_stack":
        exp_name = args.exp_name or f"mm_late_stack_{args.text_exp}__{args.audio_exp}"
        run_late_stack(results_dir, args.text_exp, args.audio_exp, exp_name, seed)
    elif args.mode == "feature_fusion":
        run_feature_fusion(cfg, args)


if __name__ == "__main__":
    main()