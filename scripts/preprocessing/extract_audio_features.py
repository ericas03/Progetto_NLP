import argparse
import logging
import os
import time
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import torch
from transformers import AutoFeatureExtractor, AutoModel, Wav2Vec2FeatureExtractor
from transformers import logging as hf_logging

from data_classes.dataset import load_unified_split
from utils import load_config

# Riduce il rumore nell'output
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
hf_logging.set_verbosity_error()
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)


def trim_silence_safe(y: np.ndarray, sr: int, top_db: float) -> np.ndarray:
    """Rimuove eventuali silenzi iniziali/finali evitando di svuotare clip molto brevi o a volume basso."""
    y_trim, _ = librosa.effects.trim(y, top_db=top_db)
    if len(y_trim) < int(0.5 * sr):
        return y
    return y_trim


def estimate_span_window(
    row,
    duration_sec: float,
    margin_sec: float,
    max_window_sec: float | None = None,
) -> tuple[float, float]:
    """Stima la finestra [t_start, t_end] dello span target in proporzione alla posizione nel testo."""
    left_val = getattr(row, "left_context", "")
    span_val = getattr(row, "span_text", "")
    right_val = getattr(row, "right_context", "")

    left = "" if pd.isna(left_val) else str(left_val).strip()
    span = "" if pd.isna(span_val) else str(span_val).strip()
    right = "" if pd.isna(right_val) else str(right_val).strip()

    l_len = len(left)
    s_len = max(1, len(span))
    r_len = len(right)
    total_len = max(1, l_len + s_len + r_len)

    # Stima proporzionale con margine di sicurezza prima e dopo lo span
    t_start = max(0.0, (l_len / total_len) * duration_sec - margin_sec)
    t_end = min(duration_sec, ((l_len + s_len) / total_len) * duration_sec + margin_sec)

    # Limita la durata massima della finestra centrandola sullo span
    if max_window_sec is not None and (t_end - t_start) > max_window_sec:
        center = 0.5 * (t_start + t_end)
        half = 0.5 * max_window_sec
        t_start = max(0.0, center - half)
        t_end = min(duration_sec, t_start + max_window_sec)
        t_start = max(0.0, t_end - max_window_sec)

    # Garantisce almeno 0.5 secondi di audio
    if (t_end - t_start) < 0.5:
        t_end = min(duration_sec, t_start + 0.5)
        t_start = max(0.0, t_end - 0.5)

    return t_start, t_end


def slice_waveform(y: np.ndarray, sr: int, t_start: float, t_end: float) -> np.ndarray:
    """Ritaglia la forma d'onda nell'intervallo [t_start, t_end] espresso in secondi."""
    s0 = max(0, int(round(t_start * sr)))
    s1 = min(len(y), int(round(t_end * sr)))
    if s1 - s0 < int(0.25 * sr):
        return y
    return y[s0:s1]


def compute_logmel_stats(y: np.ndarray, audio_cfg: dict) -> np.ndarray:
    """Calcola lo spettrogramma Log-Mel (16 kHz, 25 ms, hop 10 ms, 80 bande) e concatena media e deviazione standard."""
    S = librosa.feature.melspectrogram(
        y=y,
        sr=audio_cfg["sample_rate"],
        n_fft=audio_cfg["n_fft"],
        win_length=audio_cfg["win_length"],
        hop_length=audio_cfg["hop_length"],
        n_mels=audio_cfg["n_mels"],
        power=2.0,
    )
    log_S = np.log10(np.maximum(S, 1e-10))
    mean_vec = log_S.mean(axis=1)
    std_vec = log_S.std(axis=1)
    return np.concatenate([mean_vec, std_vec], axis=0).astype(np.float32)


def extract_logmel_split(df: pd.DataFrame, audio_dir: Path, audio_cfg: dict, out_path: Path) -> None:
    """Estrae le feature Log-Mel sia sulla finestra dello span sia sull'intero clip per uno split."""
    sr = audio_cfg["sample_rate"]
    top_db = audio_cfg["trim_top_db"]
    margin = audio_cfg["span_margin_sec"]

    ids, feats_span, feats_full, durations = [], [], [], []
    t0 = time.time()

    for idx, row in enumerate(df.itertuples(index=False)):
        sample_id = str(row.id)
        mp3_path = audio_dir / f"{sample_id}.mp3"

        y_raw, _ = librosa.load(mp3_path, sr=sr, mono=True)
        y = trim_silence_safe(y_raw, sr, top_db=top_db)
        dur = len(y) / sr

        t_start, t_end = estimate_span_window(row, dur, margin_sec=margin, max_window_sec=None)
        y_span = slice_waveform(y, sr, t_start, t_end)

        feats_span.append(compute_logmel_stats(y_span, audio_cfg))
        feats_full.append(compute_logmel_stats(y, audio_cfg))
        ids.append(sample_id)
        durations.append(dur)

        if (idx + 1) % 200 == 0 or (idx + 1) == len(df):
            elapsed = time.time() - t0
            print(f"  [Log-Mel] {idx + 1}/{len(df)} ({elapsed:.1f}s)", end="\r", flush=True)

    X_span = np.stack(feats_span, axis=0)
    X_full = np.stack(feats_full, axis=0)
    np.savez_compressed(
        out_path,
        ids=np.array(ids),
        X_span=X_span,
        X_full=X_full,
        durations=np.array(durations, dtype=np.float32),
    )
    print(f"  [Log-Mel] Completato in {time.time() - t0:.1f}s -> {out_path} (X_span={X_span.shape}, X_full={X_full.shape})")


def load_ssl_model(model_name: str, device: torch.device):
    """Carica feature extractor e modello SSL (wav2vec 2.0 / HuBERT) in modalità valutazione."""
    try:
        fe = AutoFeatureExtractor.from_pretrained(model_name)
    except Exception:
        fe = Wav2Vec2FeatureExtractor(
            feature_size=1,
            sampling_rate=16000,
            padding_value=0.0,
            do_normalize=True,
            return_attention_mask=True,
        )
    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()
    return fe, model


def extract_ssl_split(
    df: pd.DataFrame,
    audio_dir: Path,
    audio_cfg: dict,
    model_name: str,
    tag: str,
    device: torch.device,
    out_path: Path,
) -> None:
    """Estrae gli embedding SSL sulla finestra dello span."""
    sr = audio_cfg["sample_rate"]
    top_db = audio_cfg["trim_top_db"]
    margin = audio_cfg["span_margin_sec"]
    max_sec = audio_cfg["max_ssl_sec"]

    fe, model = load_ssl_model(model_name, device)

    ids, last_means, last_stds, mid_means = [], [], [], []
    t0 = time.time()

    with torch.no_grad():
        for idx, row in enumerate(df.itertuples(index=False)):
            sample_id = str(row.id)
            mp3_path = audio_dir / f"{sample_id}.mp3"

            y_raw, _ = librosa.load(mp3_path, sr=sr, mono=True)
            y = trim_silence_safe(y_raw, sr, top_db=top_db)
            dur = len(y) / sr

            t_start, t_end = estimate_span_window(row, dur, margin_sec=margin, max_window_sec=max_sec)
            y_win = slice_waveform(y, sr, t_start, t_end)

            # Forward sull'encoder SSL congelato con output di tutti gli hidden state
            inputs = fe(y_win, sampling_rate=sr, return_tensors="pt")
            input_values = inputs["input_values"].to(device)
            outputs = model(input_values, output_hidden_states=True)

            h_last = outputs.last_hidden_state.squeeze(0)
            mid_idx = len(outputs.hidden_states) // 2
            h_mid = outputs.hidden_states[mid_idx].squeeze(0)

            # Pooling temporale sui frame
            last_means.append(h_last.mean(dim=0).cpu().numpy().astype(np.float32))
            last_stds.append(h_last.std(dim=0).cpu().numpy().astype(np.float32))
            mid_means.append(h_mid.mean(dim=0).cpu().numpy().astype(np.float32))
            ids.append(sample_id)

            if (idx + 1) % 100 == 0 or (idx + 1) == len(df):
                elapsed = time.time() - t0
                print(f"  [{tag}] {idx + 1}/{len(df)} ({elapsed:.1f}s)", end="\r", flush=True)

    X_last_mean = np.stack(last_means, axis=0)
    X_last_std = np.stack(last_stds, axis=0)
    X_mid_mean = np.stack(mid_means, axis=0)
    np.savez_compressed(
        out_path,
        ids=np.array(ids),
        X_last_mean=X_last_mean,
        X_last_std=X_last_std,
        X_mid_mean=X_mid_mean,
    )
    print(f"  [{tag}] Completato in {time.time() - t0:.1f}s -> {out_path} (shape={X_last_mean.shape})")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--features",
        nargs="+",
        default=["logmel", "wav2vec2", "hubert"],
        choices=["logmel", "wav2vec2", "hubert"],
        help="Tipi di feature audio da estrarre",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "test"],
        choices=["train", "test"],
        help="Split da processare",
    )
    parser.add_argument(
        "--device",
        default="mps" if torch.backends.mps.is_available() else "cpu",
        choices=["cpu", "mps"],
        help="Device per gli encoder SSL (wav2vec2/hubert)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Opzionale: processa solo N file per un test rapido (salva con suffisso _debug)",
    )
    args = parser.parse_args()

    cfg = load_config()
    audio_cfg = cfg["audio"]
    out_dir = Path(audio_cfg["features_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    suffix = f"_debug{args.limit}" if args.limit else ""

    for split in args.splits:
        df = load_unified_split(split).reset_index(drop=True)
        if args.limit:
            df = df.iloc[: args.limit].reset_index(drop=True)
        audio_dir = Path(cfg["paths"][f"audio_{split}_dir"])
        print(f"\n--- Split: {split.upper()} ({len(df)} file) ---")

        if "logmel" in args.features:
            out_path = out_dir / f"logmel_{split}{suffix}.npz"
            extract_logmel_split(df, audio_dir, audio_cfg, out_path)

        if "wav2vec2" in args.features:
            out_path = out_dir / f"wav2vec2_{split}{suffix}.npz"
            extract_ssl_split(
                df, audio_dir, audio_cfg, audio_cfg["wav2vec2_name"], "wav2vec2", device, out_path
            )

        if "hubert" in args.features:
            out_path = out_dir / f"hubert_{split}{suffix}.npz"
            extract_ssl_split(
                df, audio_dir, audio_cfg, audio_cfg["hubert_name"], "hubert", device, out_path
            )


if __name__ == "__main__":
    main()