#!/usr/bin/env python
"""
Inner Speech Dataset - EEG Classification with EEGNet and SWformer
Evaluates three channel configurations, three conditions, and two protocols.

Channel configs  : all128 (128ch, 32x32 CWT)  |  glasses32 (32 lateral temporal)  |  roi14 (14ch inner-speech ROI)
Conditions       : inner  |  visualized  |  pronounced
Evaluation       : LOSO (train sessions 1+2 of 9 subj, test session 3 of held-out)
                   within-subject (train sessions 1+2, test session 3, same person)
SWformer         : CWT 32x32 or 64x64, 2-stage fine-tuning (LOSO only)
CSV              : saves accuracy + kappa every --save_every epochs (default 5)

Usage:
    python train_innerspeech.py --save is_results.csv
    python train_innerspeech.py --condition inner --channels glasses32 --model swformer
    python train_innerspeech.py --mode within --condition inner --channels all --save is_within.csv
    python train_innerspeech.py --epochs 30 --ft_epochs 10 --save_every 5 --save quick_test.csv

Setup required (before first run):
    pip install pandas datalad tqdm
    cd Inner_Speech_Dataset
    python Derivatives_download_tutorial.py   # downloads ~20 GB
"""

import sys
import os
import csv
import warnings
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, cohen_kappa_score
import mne
import pywt

warnings.filterwarnings("ignore")
os.environ["TORCH_COMPILE_DISABLE"] = "1"

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(SCRIPT_DIR, "cifar10-100"))
IS_LIB_DIR = os.path.join(SCRIPT_DIR, "Inner_Speech_Dataset", "Python_Processing")
sys.path.insert(0, IS_LIB_DIR)

try:
    from model import SWformer
    from spikingjelly.clock_driven import functional as sj_fn
    SWF_AVAILABLE = True
except Exception as _e:
    print(f"[warn] SWformer unavailable: {_e}")
    SWF_AVAILABLE = False

try:
    from lib.data_extractions import extract_block_data_from_subject
    from lib.data_processing import select_time_window, filter_by_condition
    IS_LIB_OK = True
except ImportError as _e:
    print(f"[error] InnerSpeech lib unavailable: {_e}")
    print("        Fix: pip install pandas")
    IS_LIB_OK = False

# =============================================================================
# Configuration
# =============================================================================
DATA_ROOT    = Path(SCRIPT_DIR) / "Inner_Speech_Dataset" / "ds003626"
N_SUBJECTS   = 10
N_CLASSES    = 4
T_START      = 1.5       # seconds from epoch array start (epoch tmin=-0.5, so = 1.0s after cue)
T_END        = 3.5       # seconds from epoch array start (= 3.0s after cue)
DEVICE       = torch.device("cuda" if torch.cuda.is_available() else "cpu")

N_EPOCHS     = 100
FT_EPOCHS    = 30
BATCH_SIZE   = 32
LR           = 1e-3
FT_LR        = 5e-5
WEIGHT_DECAY = 1e-4
SAVE_EVERY   = 5         # evaluate + write CSV every this many epochs

# Channel config → cwt_size and subset key
CHANNEL_CONFIGS = {
    "all128":    {"cwt_size": 32, "subset": "all"},       # 128ch, 32x32 (memory-friendly)
    "glasses32": {"cwt_size": 64, "subset": "lateral32"}, # 32 most-lateral temporal channels
    "roi14":     {"cwt_size": 64, "subset": "roi14"},     # 14ch inner-speech neuroscience ROI
}

ALL_CONDITIONS = ["inner", "visualized", "pronounced"]

_FS_CACHE = {}   # cached sfreq, populated on first data load

# =============================================================================
# Channel selection
# =============================================================================

def get_channel_indices(ch_names, subset):
    """
    Returns (indices_list, selected_names_list) for a given subset key.

    all       : all channels (pass-through)
    lateral32 : 32 most lateral channels from BioSemi128 montage by |x| coordinate
    roi14     : 14-channel inner-speech ROI (SMA, left/right motor, left frontal)
    """
    if subset == "all":
        return list(range(len(ch_names))), list(ch_names)

    if subset == "lateral32":
        # Use the BioSemi128 montage to find the most lateral (high |x|) channels
        montage = mne.channels.make_standard_montage("biosemi128")
        pos = montage.get_positions()["ch_pos"]
        scored = [(ch, abs(pos[ch][0])) for ch in ch_names if ch in pos]
        scored.sort(key=lambda p: -p[1])
        selected = [ch for ch, _ in scored[:32]]

    elif subset == "roi14":
        # Based on the channel region mapping in the dataset's utils.py:
        #   C_Z  (central midline, SMA/Cz area): D15, A1, B1, A2
        #   C_L  (central left,   ~C3 motor):    D26, D21, D10, D19
        #   C_R  (central right,  ~C4 motor):    B16, B24, B29, B22
        #   FRONT_L partial (left prefrontal, Broca area): D6, D5
        roi = ["D15", "A1", "B1", "A2",
               "D26", "D21", "D10", "D19",
               "B16", "B24", "B29", "B22",
               "D6", "D5"]
        selected = [ch for ch in roi if ch in ch_names]

    else:
        raise ValueError(f"Unknown channel subset: {subset!r}")

    indices = [ch_names.index(ch) for ch in selected]
    return indices, selected

# =============================================================================
# Data loading
# =============================================================================

def _ensure_fs(sid=1):
    """Load one epoch to determine sfreq; cached after first call."""
    if not _FS_CACHE:
        print("  Detecting sampling rate...", end=" ", flush=True)
        ep, _ = extract_block_data_from_subject(DATA_ROOT, sid, "eeg", 1)
        _FS_CACHE["fs"] = int(round(ep.info["sfreq"]))
        print(f"{_FS_CACHE['fs']} Hz")
    return _FS_CACHE["fs"]


def load_sessions(sid, sessions, condition, ch_indices):
    """
    Load specific sessions for one subject, apply condition filter and time window.

    Returns: X (N, C_sel, T_window) float32,  y (N,) int64
    Y columns (from dataset): [timestamp, direction(0-3), condition(0-2), session]
    """
    all_X, all_y = [], []

    for ses in sessions:
        epochs, Y_df = extract_block_data_from_subject(DATA_ROOT, sid, "eeg", ses)

        # Cache sfreq
        if "fs" not in _FS_CACHE:
            _FS_CACHE["fs"] = int(round(epochs.info["sfreq"]))
        fs = _FS_CACHE["fs"]

        X_raw = epochs._data.astype(np.float32)   # (N, 128, T_full)

        # Convert DataFrame to numpy for the dataset's filter functions
        Y_np = Y_df.values

        # Channel selection
        if ch_indices:
            X_raw = X_raw[:, ch_indices, :]

        # Time window selection
        X_win = select_time_window(X_raw, T_START, T_END, fs)

        # Condition filter (inner / visualized / pronounced)
        if condition != "all":
            X_win, Y_np = filter_by_condition(X_win, Y_np, condition)

        # Direction labels: column 1 (0=Up, 1=Down, 2=Right, 3=Left)
        y = Y_np[:, 1].astype(np.int64)

        all_X.append(X_win)
        all_y.append(y)

    return np.vstack(all_X), np.hstack(all_y)

# =============================================================================
# CWT feature extraction (same as train_bci_v2.py, generalized)
# =============================================================================

def compute_cwt_features(X, img_size, fs):
    """
    Input : X     (N, C, T_samples)
    Output: feats (N, C, img_size, img_size)
    Wavelet: complex Morlet 'cmor1.5-1.0', img_size log-spaced scales 1-40 Hz.
    pywt broadcasts over the channel axis — one FFT call per trial.
    """
    center_freq = pywt.central_frequency("cmor1.5-1.0")
    freqs_hz    = np.geomspace(40.0, 1.0, img_size)
    scales      = center_freq * fs / freqs_hz
    N, C, T     = X.shape
    t_idx       = np.round(np.linspace(0, T - 1, img_size)).astype(int)
    feats = np.zeros((N, C, img_size, img_size), dtype=np.float32)
    for i in range(N):
        coef, _ = pywt.cwt(X[i], scales, "cmor1.5-1.0", sampling_period=1.0 / fs)
        # coef shape: (img_size, C, T) complex
        feats[i] = np.abs(coef).astype(np.float32)[:, :, t_idx].transpose(1, 0, 2)
    return feats


def _norm_with_stats(X, mean, std):
    return (X - mean) / std

# =============================================================================
# Models
# =============================================================================

class EEGNet(nn.Module):
    """Input: (B, 1, n_channels, n_samples)"""
    def __init__(self, n_classes=N_CLASSES, n_channels=128, n_samples=1024,
                 F1=8, D=2, F2=16, kernel_length=128, dropout=0.5):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(1, F1, (1, kernel_length),
                      padding=(0, kernel_length // 2), bias=False),
            nn.BatchNorm2d(F1),
            nn.Conv2d(F1, F1 * D, (n_channels, 1), groups=F1, bias=False),
            nn.BatchNorm2d(F1 * D),
            nn.ELU(),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(dropout),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(F1 * D, F1 * D, (1, 16), padding=(0, 8),
                      groups=F1 * D, bias=False),
            nn.Conv2d(F1 * D, F2, (1, 1), bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d((1, 8)),
            nn.Dropout(dropout),
        )
        with torch.no_grad():
            dummy  = torch.zeros(1, 1, n_channels, n_samples)
            n_flat = self.block2(self.block1(dummy)).numel()
        self.classifier = nn.Linear(n_flat, n_classes)

    def forward(self, x):
        return self.classifier(self.block2(self.block1(x)).flatten(1))


def _make_swformer(n_channels, cwt_size):
    """
    SWformer for InnerSpeech CWT input.
    cwt_size=32: 32/4=8  (power of 2) OK
    cwt_size=64: 64/4=16 (power of 2) OK
    embed_dims=256, FL_blocks=8: 256/8=32 OK
    in_channels = n_channels (any value)
    """
    return SWformer(
        img_size_h  = cwt_size,
        img_size_w  = cwt_size,
        patch_size  = 4,
        in_channels = n_channels,
        num_classes = N_CLASSES,
        embed_dims  = 256,
        mlp_ratios  = 4,
        drop_rate   = 0.1,
        FL_blocks   = 8,
        depths      = 3,
        T           = 4,
    )

# =============================================================================
# Training helpers
# =============================================================================

def _train_epoch(model, loader, optimizer, criterion, is_spiking):
    model.train()
    total = 0.0
    for X_b, y_b in loader:
        X_b, y_b = X_b.to(DEVICE), y_b.to(DEVICE)
        if is_spiking:
            sj_fn.reset_net(model)
        optimizer.zero_grad()
        loss = criterion(model(X_b), y_b)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total += loss.item()
    return total / len(loader)


@torch.no_grad()
def _evaluate(model, loader, is_spiking):
    model.eval()
    preds, truths = [], []
    for X_b, y_b in loader:
        X_b = X_b.to(DEVICE)
        if is_spiking:
            sj_fn.reset_net(model)
        preds.extend(model(X_b).argmax(1).cpu().tolist())
        truths.extend(y_b.tolist())
    return accuracy_score(truths, preds), cohen_kappa_score(truths, preds)


def _make_ft_optimizer(model):
    backbone = [p for n, p in model.named_parameters() if "head" not in n]
    head     = [p for n, p in model.named_parameters() if "head" in n]
    return optim.Adam([
        {"params": backbone, "lr": FT_LR / 10},
        {"params": head,     "lr": FT_LR},
    ], weight_decay=WEIGHT_DECAY)

# =============================================================================
# CSV helpers
# =============================================================================

def _init_csv(path):
    try:
        with open(path, "x", newline="") as f:
            csv.writer(f).writerow([
                "mode", "model", "channel_config", "condition",
                "subject", "epoch", "accuracy", "kappa",
            ])
    except FileExistsError:
        pass


def _append_csv(path, mode, model_name, ch_cfg, condition,
                subject, epoch, acc, kappa):
    with open(path, "a", newline="") as f:
        csv.writer(f).writerow([
            mode, model_name, ch_cfg, condition, subject, epoch,
            f"{acc:.6f}", f"{kappa:.6f}",
        ])

# =============================================================================
# LOSO evaluation
# =============================================================================

def run_loso(model_type, conditions, ch_configs, save_path):
    SEP = "=" * 72
    print(f"\n{SEP}")
    print(f"  InnerSpeech LOSO  |  Device: {DEVICE}")
    print(f"  Epochs: {N_EPOCHS}  FT: {FT_EPOCHS}  SaveEvery: {SAVE_EVERY}")
    print(f"  Conditions: {conditions}")
    print(f"  Channel configs: {ch_configs}")
    if save_path:
        _init_csv(save_path)
        print(f"  Saving to: {save_path}")
    print(f"{SEP}\n")

    if not IS_LIB_OK:
        print("[error] InnerSpeech library not available. Run: pip install pandas")
        return

    fs = _ensure_fs()

    for condition in conditions:
        for ch_cfg_name in ch_configs:
            cfg      = CHANNEL_CONFIGS[ch_cfg_name]
            cwt_size = cfg["cwt_size"]

            print(f"\n{'─'*72}")
            print(f"  Condition: {condition}  |  Channels: {ch_cfg_name}  |  CWT: {cwt_size}x{cwt_size}")
            print(f"{'─'*72}")

            # ── Detect channel layout ──────────────────────────────────────
            ep_tmp, _ = extract_block_data_from_subject(DATA_ROOT, 1, "eeg", 1)
            ch_indices, ch_names_sel = get_channel_indices(
                ep_tmp.ch_names, cfg["subset"])
            print(f"  Channels selected: {len(ch_names_sel)}"
                  f"  (e.g. {ch_names_sel[:4]}...)")

            # ── Load all subjects ──────────────────────────────────────────
            print(f"  Loading all subjects...")
            all_data = {}
            for sid in range(1, N_SUBJECTS + 1):
                try:
                    X_tr, y_tr = load_sessions(sid, [1, 2], condition, ch_indices)
                    X_te, y_te = load_sessions(sid, [3],    condition, ch_indices)
                    all_data[sid] = dict(Xtr=X_tr, ytr=y_tr, Xte=X_te, yte=y_te)
                    print(f"  Subject {sid:2d}: {len(y_tr):4d} train/ft  "
                          f"{len(y_te):3d} test")
                except Exception as exc:
                    print(f"  Subject {sid:2d}: ERROR — {exc}")
                    all_data[sid] = None

            # ── Precompute CWT (SWformer only) ─────────────────────────────
            if model_type in ("swformer", "both") and SWF_AVAILABLE:
                print(f"\n  Computing CWT ({cwt_size}x{cwt_size}) for all subjects...")
                for sid in range(1, N_SUBJECTS + 1):
                    if all_data[sid] is None:
                        continue
                    d = all_data[sid]
                    print(f"  Subject {sid:2d}...", end=" ", flush=True)
                    d["Xtr_cwt"] = compute_cwt_features(d["Xtr"], cwt_size, fs)
                    d["Xte_cwt"] = compute_cwt_features(d["Xte"], cwt_size, fs)
                    print(f"done  shapes {d['Xtr_cwt'].shape}, {d['Xte_cwt'].shape}")

            # ── Models loop ────────────────────────────────────────────────
            run_models = []
            if model_type in ("eegnet", "both"):
                run_models.append("eegnet")
            if model_type in ("swformer", "both") and SWF_AVAILABLE:
                run_models.append("swformer")

            for model_name in run_models:
                is_spiking = model_name == "swformer"
                print(f"\n  ── Model: {model_name.upper()} ──")

                for test_sid in range(1, N_SUBJECTS + 1):
                    if all_data[test_sid] is None:
                        continue

                    train_sids = [s for s in range(1, N_SUBJECTS + 1)
                                  if s != test_sid and all_data[s] is not None]

                    # Build train / test / fine-tune arrays
                    if model_name == "swformer":
                        X_tr_raw = np.concatenate(
                            [all_data[s]["Xtr_cwt"] for s in train_sids])
                        y_tr     = np.concatenate(
                            [all_data[s]["ytr"]     for s in train_sids])
                        X_te_raw = all_data[test_sid]["Xte_cwt"]
                        X_ft_raw = all_data[test_sid]["Xtr_cwt"]
                        y_ft     = all_data[test_sid]["ytr"]
                        y_te     = all_data[test_sid]["yte"]

                        axes    = (0, 2, 3)
                        tr_mean = X_tr_raw.mean(axis=axes, keepdims=True)
                        tr_std  = X_tr_raw.std(axis=axes,  keepdims=True) + 1e-8
                        X_tr = _norm_with_stats(X_tr_raw, tr_mean, tr_std)
                        X_te = _norm_with_stats(X_te_raw, tr_mean, tr_std)
                        X_ft = _norm_with_stats(X_ft_raw, tr_mean, tr_std)

                        model = _make_swformer(X_tr.shape[1], cwt_size).to(DEVICE)

                    else:  # eegnet
                        X_tr_raw = np.concatenate(
                            [all_data[s]["Xtr"] for s in train_sids])
                        y_tr     = np.concatenate(
                            [all_data[s]["ytr"] for s in train_sids])
                        X_te_raw = all_data[test_sid]["Xte"]
                        y_te     = all_data[test_sid]["yte"]

                        axes    = (0, 2)
                        tr_mean = X_tr_raw.mean(axis=axes, keepdims=True)
                        tr_std  = X_tr_raw.std(axis=axes,  keepdims=True) + 1e-8
                        X_tr = _norm_with_stats(X_tr_raw, tr_mean, tr_std)[:, np.newaxis]
                        X_te = _norm_with_stats(X_te_raw, tr_mean, tr_std)[:, np.newaxis]

                        n_ch   = X_tr.shape[2]
                        n_samp = X_tr.shape[3]
                        klen   = max(64, round(0.25 * fs))   # ~250 ms kernel
                        model  = EEGNet(n_channels=n_ch, n_samples=n_samp,
                                        kernel_length=klen).to(DEVICE)

                    print(f"\n    Fold {test_sid}/10  "
                          f"train:{len(y_tr)}  test:{len(y_te)}")

                    train_loader = DataLoader(
                        TensorDataset(torch.tensor(X_tr), torch.tensor(y_tr)),
                        BATCH_SIZE, shuffle=True, drop_last=True)
                    test_loader  = DataLoader(
                        TensorDataset(torch.tensor(X_te), torch.tensor(y_te)),
                        BATCH_SIZE)

                    optimizer = optim.Adam(
                        model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
                    scheduler = optim.lr_scheduler.CosineAnnealingLR(
                        optimizer, T_max=N_EPOCHS)
                    criterion = nn.CrossEntropyLoss()

                    # ── Stage 1: LOSO pre-train ────────────────────────────
                    for epoch in range(1, N_EPOCHS + 1):
                        loss = _train_epoch(
                            model, train_loader, optimizer, criterion, is_spiking)
                        scheduler.step()
                        if epoch % SAVE_EVERY == 0 or epoch == N_EPOCHS:
                            acc, kap = _evaluate(model, test_loader, is_spiking)
                            print(f"    ep {epoch:3d}  loss={loss:.4f}  "
                                  f"acc={acc:.3f}  kappa={kap:.3f}")
                            if save_path:
                                _append_csv(save_path, "loso_pretrain",
                                            model_name, ch_cfg_name, condition,
                                            test_sid, epoch, acc, kap)

                    # ── Stage 2: subject fine-tuning (SWformer only) ───────
                    if model_name == "swformer" and FT_EPOCHS > 0:
                        print(f"    Fine-tuning on subject {test_sid} "
                              f"({len(y_ft)} trials, {FT_EPOCHS} epochs)...")
                        ft_loader = DataLoader(
                            TensorDataset(torch.tensor(X_ft), torch.tensor(y_ft)),
                            BATCH_SIZE, shuffle=True, drop_last=True)
                        ft_opt   = _make_ft_optimizer(model)
                        ft_sched = optim.lr_scheduler.CosineAnnealingLR(
                            ft_opt, T_max=FT_EPOCHS)

                        for ep in range(1, FT_EPOCHS + 1):
                            loss = _train_epoch(
                                model, ft_loader, ft_opt, criterion, is_spiking)
                            ft_sched.step()
                            if ep % SAVE_EVERY == 0 or ep == FT_EPOCHS:
                                acc, kap = _evaluate(model, test_loader, is_spiking)
                                print(f"    ft ep {ep:3d}  loss={loss:.4f}  "
                                      f"acc={acc:.3f}  kappa={kap:.3f}")
                                if save_path:
                                    _append_csv(save_path, "loso_finetuned",
                                                model_name, ch_cfg_name, condition,
                                                test_sid, ep, acc, kap)

                    del model
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

# =============================================================================
# Within-subject evaluation
# =============================================================================

def run_within_subject(model_type, conditions, ch_configs, save_path):
    SEP = "=" * 72
    print(f"\n{SEP}")
    print(f"  InnerSpeech Within-Subject  |  Device: {DEVICE}")
    print(f"  Epochs: {N_EPOCHS}  SaveEvery: {SAVE_EVERY}")
    print(f"  Conditions: {conditions}")
    print(f"  Channel configs: {ch_configs}")
    if save_path:
        _init_csv(save_path)
        print(f"  Saving to: {save_path}")
    print(f"{SEP}\n")

    if not IS_LIB_OK:
        print("[error] InnerSpeech library not available. Run: pip install pandas")
        return

    fs = _ensure_fs()

    for condition in conditions:
        for ch_cfg_name in ch_configs:
            cfg      = CHANNEL_CONFIGS[ch_cfg_name]
            cwt_size = cfg["cwt_size"]

            print(f"\n{'─'*72}")
            print(f"  Condition: {condition}  |  Channels: {ch_cfg_name}")
            print(f"{'─'*72}")

            # Detect channel layout once
            ep_tmp, _ = extract_block_data_from_subject(DATA_ROOT, 1, "eeg", 1)
            ch_indices, ch_names_sel = get_channel_indices(
                ep_tmp.ch_names, cfg["subset"])
            print(f"  Channels selected: {len(ch_names_sel)}")

            run_models = []
            if model_type in ("eegnet", "both"):
                run_models.append("eegnet")
            if model_type in ("swformer", "both") and SWF_AVAILABLE:
                run_models.append("swformer")

            for model_name in run_models:
                is_spiking = model_name == "swformer"
                print(f"\n  ── Model: {model_name.upper()} ──")

                for sid in range(1, N_SUBJECTS + 1):
                    try:
                        X_tr_raw, y_tr = load_sessions(
                            sid, [1, 2], condition, ch_indices)
                        X_te_raw, y_te = load_sessions(
                            sid, [3],    condition, ch_indices)

                        if model_name == "swformer":
                            X_tr_cwt = compute_cwt_features(X_tr_raw, cwt_size, fs)
                            X_te_cwt = compute_cwt_features(X_te_raw, cwt_size, fs)

                            axes    = (0, 2, 3)
                            tr_mean = X_tr_cwt.mean(axis=axes, keepdims=True)
                            tr_std  = X_tr_cwt.std(axis=axes,  keepdims=True) + 1e-8
                            X_tr = _norm_with_stats(X_tr_cwt, tr_mean, tr_std)
                            X_te = _norm_with_stats(X_te_cwt, tr_mean, tr_std)

                            model = _make_swformer(X_tr.shape[1], cwt_size).to(DEVICE)

                        else:
                            axes    = (0, 2)
                            tr_mean = X_tr_raw.mean(axis=axes, keepdims=True)
                            tr_std  = X_tr_raw.std(axis=axes,  keepdims=True) + 1e-8
                            X_tr = _norm_with_stats(
                                X_tr_raw, tr_mean, tr_std)[:, np.newaxis]
                            X_te = _norm_with_stats(
                                X_te_raw, tr_mean, tr_std)[:, np.newaxis]

                            n_ch   = X_tr.shape[2]
                            n_samp = X_tr.shape[3]
                            klen   = max(64, round(0.25 * fs))
                            model  = EEGNet(n_channels=n_ch, n_samples=n_samp,
                                            kernel_length=klen).to(DEVICE)

                        print(f"\n    Subject {sid}/10  "
                              f"train:{len(y_tr)}  test:{len(y_te)}")

                        train_loader = DataLoader(
                            TensorDataset(torch.tensor(X_tr), torch.tensor(y_tr)),
                            BATCH_SIZE, shuffle=True, drop_last=True)
                        test_loader  = DataLoader(
                            TensorDataset(torch.tensor(X_te), torch.tensor(y_te)),
                            BATCH_SIZE)

                        optimizer = optim.Adam(
                            model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
                        scheduler = optim.lr_scheduler.CosineAnnealingLR(
                            optimizer, T_max=N_EPOCHS)
                        criterion = nn.CrossEntropyLoss()

                        for epoch in range(1, N_EPOCHS + 1):
                            loss = _train_epoch(
                                model, train_loader, optimizer, criterion, is_spiking)
                            scheduler.step()
                            if epoch % SAVE_EVERY == 0 or epoch == N_EPOCHS:
                                acc, kap = _evaluate(model, test_loader, is_spiking)
                                print(f"    ep {epoch:3d}  loss={loss:.4f}  "
                                      f"acc={acc:.3f}  kappa={kap:.3f}")
                                if save_path:
                                    _append_csv(save_path, "within_subject",
                                                model_name, ch_cfg_name, condition,
                                                sid, epoch, acc, kap)

                        del model
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()

                    except Exception as exc:
                        print(f"    Subject {sid}: ERROR — {exc}")
                        continue

# =============================================================================
# Entry point
# =============================================================================

def _parse_args():
    p = argparse.ArgumentParser(
        description="InnerSpeech EEG — EEGNet vs SWformer",
        formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--mode", choices=["loso", "within", "both"], default="loso",
                   help=("loso   : LOSO cross-subject (train ses 1+2 of 9, test ses 3 of held-out)\n"
                         "within : within-subject (train ses 1+2, test ses 3, same person)\n"
                         "both   : run both"))
    p.add_argument("--model", choices=["eegnet", "swformer", "both"], default="both")
    p.add_argument("--condition",
                   choices=["inner", "visualized", "pronounced", "all"],
                   default="all",
                   help="Condition to classify (default: all three)")
    p.add_argument("--channels",
                   choices=["all128", "glasses32", "roi14", "all"],
                   default="all",
                   help="Channel configuration (default: all three)")
    p.add_argument("--epochs",     type=int,   default=100)
    p.add_argument("--ft_epochs",  type=int,   default=30,
                   help="SWformer fine-tuning epochs (LOSO only; 0 to disable)")
    p.add_argument("--batch_size", type=int,   default=32)
    p.add_argument("--lr",         type=float, default=1e-3)
    p.add_argument("--ft_lr",      type=float, default=5e-5)
    p.add_argument("--save_every", type=int,   default=5,
                   help="Evaluate + append CSV every N epochs (default: 5)")
    p.add_argument("--save",       type=str,   default=None, metavar="FILE",
                   help="CSV file to save training curves and final results")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()

    N_EPOCHS     = args.epochs
    FT_EPOCHS    = args.ft_epochs
    BATCH_SIZE   = args.batch_size
    LR           = args.lr
    FT_LR        = args.ft_lr
    WEIGHT_DECAY = 1e-4
    SAVE_EVERY   = args.save_every

    conditions = ALL_CONDITIONS if args.condition == "all" else [args.condition]
    ch_configs = (list(CHANNEL_CONFIGS.keys())
                  if args.channels == "all" else [args.channels])

    if args.mode in ("loso", "both"):
        run_loso(args.model, conditions, ch_configs, save_path=args.save)
    if args.mode in ("within", "both"):
        run_within_subject(args.model, conditions, ch_configs, save_path=args.save)
