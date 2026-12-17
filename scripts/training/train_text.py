import os

# Disattiva barre di progresso, warning e warning del tokenizer
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["HF_HUB_VERBOSITY"] = "error"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import argparse
from functools import partial
import gc
import json
import logging
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup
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
try:
    from huggingface_hub.utils import logging as hub_logging
    hub_logging.set_verbosity_error()
except ImportError:
    pass


def get_device(requested: str = "cpu") -> torch.device:
    """Seleziona il device limitando i thread in caso di CPU."""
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
    """Libera memoria RAM e cache GPU/MPS tra un fold e l'altro."""
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()


def save_checkpoint_atomic(obj: dict, path: Path) -> None:
    """Salva il checkpoint su file temporaneo e poi lo rinomina per evitare file corrotti."""
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp_path)
    tmp_path.replace(path)


def build_tokenizer(model_name: str, start_tok: str, end_tok: str):
    """Carica il tokenizer del modello e aggiunge i token speciali per delimitare lo span target."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.add_special_tokens({"additional_special_tokens": [start_tok, end_tok]})
    start_id = tokenizer.convert_tokens_to_ids(start_tok)
    end_id = tokenizer.convert_tokens_to_ids(end_tok)
    return tokenizer, start_id, end_id


def build_optimizer(model: nn.Module, base_lr: float, weight_decay: float) -> AdamW:
    """Applica learning rate base all'encoder pre-addestrato e 5x ai layer nuovi."""
    base_lr = float(base_lr)
    weight_decay = float(weight_decay)
    encoder_params = list(model.backbone.encoder.parameters())
    encoder_ids = {id(p) for p in encoder_params}
    head_params = [p for p in model.parameters() if id(p) not in encoder_ids]

    return AdamW(
        [
            {"params": encoder_params, "lr": base_lr},
            {"params": head_params, "lr": base_lr * 5.0},
        ],
        weight_decay=weight_decay,
    )


def build_val_loader(val_df: pd.DataFrame, tokenizer, cfg: dict, batch_size: int) -> DataLoader:
    """Costruisce il DataLoader di validazione con padding dinamico per batch."""
    max_len = int(cfg["models"]["max_length"])
    val_ds = IMPOLSTextDataset(val_df, tokenizer, max_len, cfg["models"]["span_start_token"])
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    collate_fn = partial(collate_impols_batch, pad_token_id=pad_id)
    return DataLoader(val_ds, batch_size=batch_size * 2, shuffle=False, collate_fn=collate_fn)


@torch.no_grad()
def predict_single_head_from_state(
    val_df: pd.DataFrame,
    num_classes: int,
    state_dict: dict,
    model_name: str,
    tokenizer,
    start_id: int,
    end_id: int,
    cfg: dict,
    device: torch.device,
    batch_size: int = 8,
) -> np.ndarray:
    """Esegue inferenza su un modello single-task caricato da checkpoint."""
    val_loader = build_val_loader(val_df, tokenizer, cfg, batch_size)
    model = SpanAwareSingleTaskModel(model_name, len(tokenizer), start_id, end_id, num_classes)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    all_probs = []
    for batch in val_loader:
        logits = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
        all_probs.append(torch.softmax(logits, dim=-1).cpu().numpy())

    del model
    clear_device_cache(device)
    return np.vstack(all_probs)


@torch.no_grad()
def predict_multitask_from_state(
    val_df: pd.DataFrame,
    state_dict: dict,
    model_name: str,
    tokenizer,
    start_id: int,
    end_id: int,
    cfg: dict,
    device: torch.device,
    batch_size: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Esegue inferenza su un modello multi-task caricato da checkpoint."""
    val_loader = build_val_loader(val_df, tokenizer, cfg, batch_size)
    model = SpanAwareMultiTaskModel(model_name, len(tokenizer), start_id, end_id)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    p1_list, p2_list, p3_list = [], [], []
    for batch in val_loader:
        l1, l2, l3 = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
        p1_list.append(torch.softmax(l1, dim=-1).cpu().numpy())
        p2_list.append(torch.softmax(l2, dim=-1).cpu().numpy())
        p3_list.append(torch.softmax(l3, dim=-1).cpu().numpy())

    del model
    clear_device_cache(device)
    return np.vstack(p1_list), np.vstack(p2_list), np.vstack(p3_list)


def train_single_head(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    label_col: str,
    num_classes: int,
    model_name: str,
    tokenizer,
    start_id: int,
    end_id: int,
    cfg: dict,
    device: torch.device,
    batch_size: int = 8,
    grad_accum_steps: int = 2,
) -> tuple[np.ndarray, dict]:
    """Addestra un modello single-task per un singolo subtask e restituisce probabilità e pesi migliori."""
    max_len = int(cfg["models"]["max_length"])
    train_ds = IMPOLSTextDataset(train_df, tokenizer, max_len, cfg["models"]["span_start_token"])

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    collate_fn = partial(collate_impols_batch, pad_token_id=pad_id)

    epochs = int(cfg["training"]["epochs"])
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = build_val_loader(val_df, tokenizer, cfg, batch_size)

    model = SpanAwareSingleTaskModel(model_name, len(tokenizer), start_id, end_id, num_classes).to(device)
    optimizer = build_optimizer(model, cfg["training"]["learning_rate"], cfg["training"]["weight_decay"])
    updates_per_epoch = math.ceil(len(train_loader) / grad_accum_steps)
    total_steps = updates_per_epoch * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps
    )
    criterion = nn.CrossEntropyLoss()

    best_f1 = -1.0
    best_probs = None
    best_state = None

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0

        for step, batch in enumerate(train_loader):
            logits = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
            raw_loss = criterion(logits, batch[label_col].to(device))
            running_loss += raw_loss.item()

            # Gradient accumulation per simulare un batch effettivo più grande
            loss = raw_loss / grad_accum_steps
            loss.backward()

            if (step + 1) % grad_accum_steps == 0 or (step + 1) == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        # Valutazione a fine epoca sul fold di validazione
        model.eval()
        all_probs, all_labels = [], []
        with torch.no_grad():
            for batch in val_loader:
                logits = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
                all_probs.append(torch.softmax(logits, dim=-1).cpu().numpy())
                all_labels.append(batch[label_col].numpy())

        probs_arr = np.vstack(all_probs)
        labels_arr = np.concatenate(all_labels)
        valid_mask = labels_arr != -100
        f1 = f1_score(labels_arr[valid_mask], probs_arr[valid_mask].argmax(axis=1), average="macro")
        print(f"    Epoch {epoch + 1}/{epochs} | loss={running_loss / max(1, len(train_loader)):.4f} | val_F1={f1:.4f}")

        if f1 > best_f1:
            best_f1 = f1
            best_probs = probs_arr
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    del model, optimizer, scheduler
    clear_device_cache(device)
    return best_probs, best_state


def train_multitask_fold(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    model_name: str,
    tokenizer,
    start_id: int,
    end_id: int,
    cfg: dict,
    device: torch.device,
    batch_size: int = 8,
    grad_accum_steps: int = 2,
) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray], dict]:
    """Addestra un modello multi-task con encoder condiviso su ST1, ST2 e ST3 contemporaneamente."""
    max_len = int(cfg["models"]["max_length"])
    train_ds = IMPOLSTextDataset(train_df, tokenizer, max_len, cfg["models"]["span_start_token"])

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    collate_fn = partial(collate_impols_batch, pad_token_id=pad_id)

    epochs = int(cfg["training"]["epochs"])
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = build_val_loader(val_df, tokenizer, cfg, batch_size)

    model = SpanAwareMultiTaskModel(model_name, len(tokenizer), start_id, end_id).to(device)
    optimizer = build_optimizer(model, cfg["training"]["learning_rate"], cfg["training"]["weight_decay"])
    updates_per_epoch = math.ceil(len(train_loader) / grad_accum_steps)
    total_steps = updates_per_epoch * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps
    )
    criterion = nn.CrossEntropyLoss(ignore_index=-100)

    best_avg_f1 = -1.0
    best_probs = None
    best_state = None

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0

        for step, batch in enumerate(train_loader):
            y1 = batch["st1_label"].to(device)
            y2 = batch["st2_label"].to(device)
            y3 = batch["st3_label"].to(device)

            l1, l2, l3 = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))

            # Loss combinata con pesi maggiori su ST2 e ST3 per compensare il minor numero di esempi
            raw_loss = criterion(l1, y1)
            if (y2 != -100).any():
                raw_loss = raw_loss + 1.5 * criterion(l2, y2)
            if (y3 != -100).any():
                raw_loss = raw_loss + 2.0 * criterion(l3, y3)

            running_loss += raw_loss.item()
            loss = raw_loss / grad_accum_steps
            loss.backward()

            if (step + 1) % grad_accum_steps == 0 or (step + 1) == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        # Valutazione congiunta sui 3 subtask a fine epoca
        model.eval()
        p1_list, p2_list, p3_list = [], [], []
        y1_list, y2_list, y3_list = [], [], []
        with torch.no_grad():
            for batch in val_loader:
                l1, l2, l3 = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
                p1_list.append(torch.softmax(l1, dim=-1).cpu().numpy())
                p2_list.append(torch.softmax(l2, dim=-1).cpu().numpy())
                p3_list.append(torch.softmax(l3, dim=-1).cpu().numpy())
                y1_list.append(batch["st1_label"].numpy())
                y2_list.append(batch["st2_label"].numpy())
                y3_list.append(batch["st3_label"].numpy())

        p1, p2, p3 = np.vstack(p1_list), np.vstack(p2_list), np.vstack(p3_list)
        y1, y2, y3 = np.concatenate(y1_list), np.concatenate(y2_list), np.concatenate(y3_list)

        f1_1 = f1_score(y1, p1.argmax(axis=1), average="macro")
        f1_2 = f1_score(y2[y2 != -100], p2[y2 != -100].argmax(axis=1), average="macro")
        f1_3 = f1_score(y3[y3 != -100], p3[y3 != -100].argmax(axis=1), average="macro")
        avg_f1 = float(np.mean([f1_1, f1_2, f1_3]))
        print(
            f"    Epoch {epoch + 1}/{epochs} | loss={running_loss / max(1, len(train_loader)):.4f} | "
            f"val_AVG_F1={avg_f1:.4f} (ST1={f1_1:.4f}, ST2={f1_2:.4f}, ST3={f1_3:.4f})"
        )

        if avg_f1 > best_avg_f1:
            best_avg_f1 = avg_f1
            best_probs = (p1, p2, p3)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    del model, optimizer, scheduler
    clear_device_cache(device)
    return best_probs, best_state


def main() -> None:
    """Gestisce la 5-fold CV speaker-disjoint per i modelli Transformer testuali."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["bert", "umberto"], required=True)
    parser.add_argument("--arch", choices=["singletask", "multitask"], default="singletask")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--device", choices=["cpu", "mps", "auto"], default="cpu")
    parser.add_argument("--resume", action="store_true", help="Ricarica i checkpoint dei fold già completati")
    args = parser.parse_args()

    cfg = load_config()
    set_seed(int(cfg["seed"]))
    device = get_device(args.device)
    clear_device_cache(device)

    model_name = cfg["models"]["bert_name"] if args.model == "bert" else cfg["models"]["umberto_name"]
    exp_name = f"{args.model}_{args.arch}"

    print(f"\n{'=' * 70}")
    print(f"Modello: {exp_name}")
    print(
        f"Backbone: {model_name} | Device: {device} | "
        f"Batch={args.batch_size} (eff={args.batch_size * args.grad_accum}) | Resume={args.resume}"
    )
    print(f"{'=' * 70}")

    tokenizer, start_id, end_id = build_tokenizer(
        model_name, cfg["models"]["span_start_token"], cfg["models"]["span_end_token"]
    )
    df = load_unified_split("train")
    with open(cfg["paths"]["folds_file"], "r", encoding="utf-8") as f:
        folds = json.load(f)

    ckpt_dir = Path(cfg["paths"]["checkpoints_dir"]) / exp_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    oof_records = []
    fold_scores = []

    for fold_idx in range(int(cfg["cv"]["n_splits"])):
        fold_data = folds[f"fold_{fold_idx}"]
        train_df = df[df["id"].isin(fold_data["train_ids"])].reset_index(drop=True)
        val_df = df[df["id"].isin(fold_data["val_ids"])].reset_index(drop=True)
        ckpt_path = ckpt_dir / f"fold_{fold_idx}.pt"
        from_ckpt = False

        # Se --resume è attivo e il checkpoint esiste già, salta il training e ricava solo le predizioni OOF
        if args.resume and ckpt_path.exists():
            from_ckpt = True
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            if args.arch == "singletask":
                p1 = predict_single_head_from_state(
                    val_df, 2, ckpt["st1"], model_name, tokenizer, start_id, end_id, cfg, device, args.batch_size
                )
                p2 = predict_single_head_from_state(
                    val_df, 2, ckpt["st2"], model_name, tokenizer, start_id, end_id, cfg, device, args.batch_size
                )
                p3 = predict_single_head_from_state(
                    val_df, 3, ckpt["st3"], model_name, tokenizer, start_id, end_id, cfg, device, args.batch_size
                )
            else:
                p1, p2, p3 = predict_multitask_from_state(
                    val_df, ckpt, model_name, tokenizer, start_id, end_id, cfg, device, args.batch_size
                )
            del ckpt
            clear_device_cache(device)
        elif args.arch == "singletask":
            # Addestra tre modelli separati: ST1 su tutto, ST2 sugli impliciti, ST3 sulle implicature
            print(f"\n[Fold {fold_idx}] Training ST1...")
            p1, st1_state = train_single_head(
                train_df, val_df, "st1_label", 2, model_name, tokenizer, start_id, end_id,
                cfg, device, args.batch_size, args.grad_accum
            )
            print(f"[Fold {fold_idx}] Training ST2...")
            p2, st2_state = train_single_head(
                train_df[train_df["st1_label"] == 1], val_df, "st2_label", 2, model_name, tokenizer, start_id, end_id,
                cfg, device, args.batch_size, args.grad_accum
            )
            print(f"[Fold {fold_idx}] Training ST3...")
            p3, st3_state = train_single_head(
                train_df[train_df["st2_label"] == "IMP"], val_df, "st3_label", 3, model_name, tokenizer, start_id, end_id,
                cfg, device, args.batch_size, args.grad_accum
            )
            save_checkpoint_atomic({"st1": st1_state, "st2": st2_state, "st3": st3_state}, ckpt_path)
        else:
            # Addestra un unico modello condiviso sui 3 subtask
            print(f"\n[Fold {fold_idx}] Training Multi-Task (ST1+ST2+ST3)...")
            (p1, p2, p3), mt_state = train_multitask_fold(
                train_df, val_df, model_name, tokenizer, start_id, end_id,
                cfg, device, args.batch_size, args.grad_accum
            )
            save_checkpoint_atomic(mt_state, ckpt_path)

        # Calcolo predizioni e Macro-F1 sui rispettivi sottoinsiemi di validazione
        st1_pred = p1.argmax(axis=1)
        st2_pred = np.array([ST2_ID2LABEL[i] for i in p2.argmax(axis=1)])
        st3_pred = np.array([ST3_ID2LABEL[i] for i in p3.argmax(axis=1)])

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

        tag = "[addestrato]" if from_ckpt else "[train]"
        print(
            f"Fold {fold_idx} {tag:<7} | ST1={f1_st1:.4f} | ST2={f1_st2:.4f} | "
            f"ST3={f1_st3:.4f} | AVG={fold_m['macro_f1_avg']:.4f}"
        )

        # Raccolta delle predizioni Out-Of-Fold del fold corrente
        for i, row in enumerate(val_df.itertuples(index=False)):
            oof_records.append({
                "id": row.id,
                "fold": fold_idx,
                "st1_gold": row.st1_label,
                "st1_pred": int(st1_pred[i]),
                "st1_prob_1": float(p1[i, 1]),
                "st2_gold": row.st2_label,
                "st2_pred": st2_pred[i],
                "st2_prob_IMP": float(p2[i, 1]),
                "st3_gold": row.st3_label,
                "st3_pred": st3_pred[i],
                "st3_prob_IMPconv": float(p3[i, 0]),
                "st3_prob_IMPgen": float(p3[i, 1]),
                "st3_prob_IMPcvrs": float(p3[i, 2]),
            })

    # Media sui 5 fold e salvataggio finale delle predizioni OOF
    oof_df = pd.DataFrame(oof_records)
    mean_m = {k: float(np.mean([s[k] for s in fold_scores])) for k in fold_scores[0]}
    log_metrics_to_csv(exp_name, "text", "mean_5fold", mean_m)
    print("-" * 70)
    print(
        f"MEDIA 5-FOLD   | ST1={mean_m['st1_f1']:.4f} | ST2={mean_m['st2_f1']:.4f} | "
        f"ST3={mean_m['st3_f1']:.4f} | AVG={mean_m['macro_f1_avg']:.4f}"
    )
    print("=" * 70)

    pred_dir = Path(cfg["paths"]["results_dir"]) / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    oof_df.to_csv(pred_dir / f"oof_{exp_name}.csv", index=False)


if __name__ == "__main__":
    main()