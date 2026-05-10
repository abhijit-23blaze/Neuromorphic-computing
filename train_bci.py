#!/usr/bin/env python
"""
BCI Competition IV Dataset 2a - Cross-Subject LOSO Evaluation
Models: EEGNet (baseline) vs Spiking Wavelet Transformer (SWformer)

The SWformer receives per-channel STFT spectrograms (22 channels × 32×32)
as its 2D spatial input.  EEGNet receives raw filtered EEG (1 × 22 × T).
Both are evaluated with Leave-One-Subject-Out (LOSO) cross-validation:
train on T-sessions of 8 subjects, test on E-session of the held-out subject.

Usage:
    python train_bci.py                    # both models, 100 epochs
    python train_bci.py --model eegnet     # EEGNet only
    python train_bci.py --model swformer   # SWformer only
    python train_bci.py --epochs 30        # quick test

Extra requirements (beyond requirements.txt):
    pip install mne scipy scikit-learn
"""

import sys
import os
import warnings
import argparse

warnings.filterwarnings("ignore")

# Disable torch.compile — requires MSVC (cl.exe) on Windows which is not
# installed. Without this, @torch.compile in the SWformer prints hundreds of
# warning lines then falls back to eager mode anyway.
import os
os.environ["TORCH_COMPILE_DISABLE"] = "1"

# -- make cifar10-100 modules importable --------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(SCRIPT_DIR, "cifar10-100"))

import csv
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from scipy.signal import stft as _stft
from scipy.io import loadmat
from sklearn.metrics import accuracy_score, cohen_kappa_score
import mne

try:
    from model import SWformer
    from spikingjelly.clock_driven import functional as sj_fn
    SWF_AVAILABLE = True
except Exception as _e:
    print(f"[warn] SWformer unavailable: {_e}")
    SWF_AVAILABLE = False

# ===============================================================================
# Configuration (overridable via argparse)
# ===============================================================================
DATA_DIR      = os.path.join(SCRIPT_DIR, "2a")
N_SUBJECTS    = 9
N_CLASSES     = 4
FS            = 250        # EEG sampling rate (Hz)
TMIN          = 0.5        # epoch start relative to cue (s)
TMAX          = 4.5        # epoch end   relative to cue (s)
N_CHANNELS    = 22
STFT_SIZE     = 32         # time-freq image side length for SWformer input
DEVICE        = torch.device("cuda" if torch.cuda.is_available() else "cpu")

N_EPOCHS      = 100
BATCH_SIZE    = 32
LR            = 1e-3
WEIGHT_DECAY  = 1e-4

# GDF event codes for BCI 2a
_TRAIN_CODES  = {"769": 0, "770": 1, "771": 2, "772": 3}   # class labels 0-3
_EVAL_CODE    = "783"                                         # unknown cue

# ===============================================================================
# Data loading
# ===============================================================================

def _load_filtered_raw(filepath):
    raw = mne.io.read_raw_gdf(filepath, preload=True, verbose=False)
    # Keep only the 22 EEG channels (GDF also has EOG channels)
    raw.pick(raw.ch_names[:N_CHANNELS])
    raw.filter(4.0, 40.0, method="iir", verbose=False)
    return raw


def _get_event_desc(event_id_val, id_to_desc):
    """Return the annotation description string for a given MNE integer event id."""
    desc = str(id_to_desc.get(event_id_val, event_id_val))
    # Some MNE versions prefix the description; strip to the numeric code
    for code in list(_TRAIN_CODES.keys()) + [_EVAL_CODE]:
        if desc == code or desc.endswith(f"/{code}"):
            return code
    return desc


def _extract_epochs_from_raw(raw, target_codes, labels_override=None):
    """
    Extract fixed-length epochs following specified event codes.

    labels_override: if provided, use these labels instead of deriving from
                     the event code (needed for evaluation sessions).
    Returns: X (N, C, T_samples), y (N,)
    """
    events, event_id_map = mne.events_from_annotations(raw, verbose=False)
    id_to_desc = {v: k for k, v in event_id_map.items()}

    sfreq = raw.info["sfreq"]
    n_samples = int((TMAX - TMIN) * sfreq)
    data = raw.get_data()          # (C, total_samples)

    X, y = [], []
    label_cursor = 0

    for ev in events:
        desc = _get_event_desc(ev[2], id_to_desc)
        if desc not in target_codes:
            continue
        onset = ev[0]
        start = int(onset + TMIN * sfreq)
        end   = start + n_samples
        if end > data.shape[1]:
            continue
        X.append(data[:, start:end])
        if labels_override is not None:
            if label_cursor < len(labels_override):
                y.append(int(labels_override[label_cursor]))
                label_cursor += 1
        else:
            y.append(_TRAIN_CODES[desc])

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int64)


def load_subject_train(sid):
    """Load training session (A0xT.gdf); labels embedded in the file."""
    fp  = os.path.join(DATA_DIR, f"A{sid:02d}T.gdf")
    raw = _load_filtered_raw(fp)
    return _extract_epochs_from_raw(raw, set(_TRAIN_CODES.keys()))


def load_subject_eval(sid):
    """Load evaluation session (A0xE.gdf); true labels from the .mat file."""
    fp   = os.path.join(DATA_DIR, f"A{sid:02d}E.gdf")
    lp   = os.path.join(DATA_DIR, "true_labels", f"A{sid:02d}E.mat")
    raw  = _load_filtered_raw(fp)
    mat  = loadmat(lp)
    labels = mat["classlabel"].flatten() - 1   # 1-4  →  0-3
    return _extract_epochs_from_raw(raw, {_EVAL_CODE}, labels_override=labels)


# ===============================================================================
# Feature extraction
# ===============================================================================

def compute_stft_features(X, img_size=STFT_SIZE):
    """
    Convert raw EEG epochs to per-channel STFT magnitude images.

    Input : X  (N, 22, T_samples)
    Output: feats (N, 22, img_size, img_size)

    STFT params (nperseg=64, noverlap=32, fs=250) give exactly (33, 32)
    for a 1000-sample (4 s) epoch after zero-boundary padding; we take the
    first img_size=32 frequency bins and all 32 time frames.
    """
    N, C, _ = X.shape
    feats = np.zeros((N, C, img_size, img_size), dtype=np.float32)
    for i in range(N):
        for ch in range(C):
            _, _, Zxx = _stft(X[i, ch], fs=FS, window="hann",
                              nperseg=64, noverlap=32,
                              boundary="zeros", padded=True)
            mag = np.abs(Zxx).astype(np.float32)
            # Crop / resize to (img_size, img_size)
            if mag.shape[0] >= img_size and mag.shape[1] >= img_size:
                feats[i, ch] = mag[:img_size, :img_size]
            else:
                from scipy.ndimage import zoom
                zf = (img_size / mag.shape[0], img_size / mag.shape[1])
                feats[i, ch] = zoom(mag, zf, order=1)[:img_size, :img_size]
    return feats


def normalize_channelwise(X_train, X_test, ndim_reduce):
    """
    Per-channel z-score using training set statistics.

    ndim_reduce: axes (besides channel axis 1) to average over when computing
                 mean/std.  e.g. (0, 2, 3) for (N, C, H, W).
    """
    axes = tuple(ndim_reduce)
    mean = X_train.mean(axis=axes, keepdims=True)
    std  = X_train.std(axis=axes,  keepdims=True) + 1e-8
    return (X_train - mean) / std, (X_test - mean) / std


# ===============================================================================
# EEGNet
# ===============================================================================

class EEGNet(nn.Module):
    """
    Compact EEG classifier from Lawhern et al. (2018).
    Input: (B, 1, n_channels, n_samples)
    """
    def __init__(self, n_classes=N_CLASSES, n_channels=N_CHANNELS, n_samples=1000,
                 F1=8, D=2, F2=16, kernel_length=64, dropout=0.5):
        super().__init__()
        self.block1 = nn.Sequential(
            # Temporal convolution
            nn.Conv2d(1, F1, (1, kernel_length), padding=(0, kernel_length // 2), bias=False),
            nn.BatchNorm2d(F1),
            # Spatial (depthwise) convolution
            nn.Conv2d(F1, F1 * D, (n_channels, 1), groups=F1, bias=False),
            nn.BatchNorm2d(F1 * D),
            nn.ELU(),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(dropout),
        )
        self.block2 = nn.Sequential(
            # Depthwise separable temporal convolution
            nn.Conv2d(F1 * D, F1 * D, (1, 16), padding=(0, 8), groups=F1 * D, bias=False),
            nn.Conv2d(F1 * D, F2, (1, 1), bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d((1, 8)),
            nn.Dropout(dropout),
        )
        # Dynamically compute flattened size
        with torch.no_grad():
            dummy  = torch.zeros(1, 1, n_channels, n_samples)
            n_flat = self.block2(self.block1(dummy)).numel()
        self.classifier = nn.Linear(n_flat, n_classes)

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        return self.classifier(x.flatten(1))


# ===============================================================================
# SWformer (adapted from cifar10-100/model.py)
# ===============================================================================

def _make_swformer():
    """
    Build a SWformer suited for EEG STFT input.

    Input shape : (B, 22, 32, 32)  - 22 EEG channels, 32×32 time-freq image
    After SPS  : feature map (T, B, 128, 8, 8) - square, power-of-2  ✓
    Haar matrix: 8×8  ✓   (FATM requires H_feat == W_feat == power-of-2)
    FL_blocks  : 8    ✓   (128 // 8 == 16 block_size)
    """
    return SWformer(
        img_size_h  = STFT_SIZE,
        img_size_w  = STFT_SIZE,
        patch_size  = 4,
        in_channels = N_CHANNELS,
        num_classes = N_CLASSES,
        embed_dims  = 128,
        mlp_ratios  = 4,
        drop_rate   = 0.1,
        FL_blocks   = 8,
        depths      = 2,
        T           = 4,
    )


# ===============================================================================
# Training helpers
# ===============================================================================

def _train_epoch(model, loader, optimizer, criterion, is_spiking):
    model.train()
    total_loss = 0.0
    for X_b, y_b in loader:
        X_b, y_b = X_b.to(DEVICE), y_b.to(DEVICE)
        if is_spiking:
            sj_fn.reset_net(model)
        optimizer.zero_grad()
        loss = criterion(model(X_b), y_b)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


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
    acc   = accuracy_score(truths, preds)
    kappa = cohen_kappa_score(truths, preds)
    return acc, kappa


# ===============================================================================
# LOSO cross-validation
# ===============================================================================

def _init_csv(path):
    """Create CSV with header (skips if file already exists with content)."""
    try:
        with open(path, "x", newline="") as f:   # "x" = fail if exists
            csv.writer(f).writerow(
                ["mode", "model", "subject", "epochs", "accuracy", "kappa"])
    except FileExistsError:
        pass   # resume into existing file


def _append_csv(path, mode, model_name, subject, n_epochs, acc, kappa):
    """Append one result row immediately after a fold/subject finishes."""
    with open(path, "a", newline="") as f:
        csv.writer(f).writerow(
            [mode, model_name, subject, n_epochs,
             f"{acc:.6f}", f"{kappa:.6f}"])


def run_loso(model_type="both", save_path=None):
    SEP1 = "=" * 65
    SEP2 = "-" * 65
    print(f"\n{SEP1}")
    print(f"  BCI Competition IV 2a - LOSO Cross-Subject Evaluation")
    print(f"  Device : {DEVICE}")
    print(f"  Epochs : {N_EPOCHS}   Batch : {BATCH_SIZE}   LR : {LR}")
    if save_path:
        _init_csv(save_path)
        print(f"  Saving results to : {save_path}")
    print(f"{SEP1}\n")

    # load & pre-process all subjects
    print("Loading all subjects...")
    all_data = {}
    for sid in range(1, N_SUBJECTS + 1):
        try:
            X_t, y_t = load_subject_train(sid)
            X_e, y_e = load_subject_eval(sid)
            all_data[sid] = dict(Xt=X_t, yt=y_t, Xe=X_e, ye=y_e)
            print(f"  Subject {sid:2d} : {len(y_t):3d} train  {len(y_e):3d} eval")
        except Exception as exc:
            print(f"  Subject {sid:2d} : ERROR - {exc}")
            all_data[sid] = None

    # Pre-compute STFT features (shared across folds)
    if model_type in ("swformer", "both") and SWF_AVAILABLE:
        print("\nComputing STFT features for all subjects...")
        for sid in range(1, N_SUBJECTS + 1):
            if all_data[sid] is None:
                continue
            d = all_data[sid]
            d["Xt_stft"] = compute_stft_features(d["Xt"])
            d["Xe_stft"] = compute_stft_features(d["Xe"])
            print(f"  Subject {sid:2d} done", end="\r")
        print()

    # decide which models to run
    run_models = []
    if model_type in ("eegnet", "both"):
        run_models.append("eegnet")
    if model_type in ("swformer", "both"):
        if SWF_AVAILABLE:
            run_models.append("swformer")
        else:
            print("[warn] SWformer skipped (import failed)")

    all_results = {m: {} for m in run_models}

    for model_name in run_models:
        is_spiking = model_name == "swformer"
        print(f"\n{SEP2}")
        print(f"  Model : {model_name.upper()}")
        print(f"{SEP2}")

        for test_sid in range(1, N_SUBJECTS + 1):
            if all_data[test_sid] is None:
                continue

            print(f"\n  Fold {test_sid}/9  (held-out subject: {test_sid})")

            # -- assemble train and test sets ------------------------------
            train_sids = [s for s in range(1, N_SUBJECTS + 1)
                          if s != test_sid and all_data[s] is not None]

            if model_name == "swformer":
                X_tr = np.concatenate([all_data[s]["Xt_stft"] for s in train_sids])
                y_tr = np.concatenate([all_data[s]["yt"]      for s in train_sids])
                X_te = all_data[test_sid]["Xe_stft"]
                y_te = all_data[test_sid]["ye"]
                # Normalise per channel across (N, freq, time)
                X_tr, X_te = normalize_channelwise(X_tr, X_te, (0, 2, 3))
                model = _make_swformer().to(DEVICE)
            else:
                X_tr = np.concatenate([all_data[s]["Xt"] for s in train_sids])
                y_tr = np.concatenate([all_data[s]["yt"] for s in train_sids])
                X_te = all_data[test_sid]["Xe"]
                y_te = all_data[test_sid]["ye"]
                # Normalise per channel across (N, time)
                X_tr, X_te = normalize_channelwise(X_tr, X_te, (0, 2))
                # EEGNet expects (B, 1, C, T)
                X_tr = X_tr[:, np.newaxis]
                X_te = X_te[:, np.newaxis]
                model = EEGNet(n_samples=X_tr.shape[-1]).to(DEVICE)

            print(f"    Train trials : {len(y_tr)}   Test trials : {len(y_te)}")

            train_ds = TensorDataset(torch.tensor(X_tr), torch.tensor(y_tr))
            test_ds  = TensorDataset(torch.tensor(X_te), torch.tensor(y_te))
            train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE,
                                      shuffle=True, drop_last=True)
            test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE)

            optimizer = optim.Adam(model.parameters(), lr=LR,
                                   weight_decay=WEIGHT_DECAY)
            scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer,
                                                              T_max=N_EPOCHS)
            criterion = nn.CrossEntropyLoss()

            for epoch in range(1, N_EPOCHS + 1):
                loss = _train_epoch(model, train_loader, optimizer,
                                    criterion, is_spiking)
                scheduler.step()
                log_every = max(1, N_EPOCHS // 5)
                if epoch % log_every == 0 or epoch == N_EPOCHS:
                    acc, kap = _evaluate(model, test_loader, is_spiking)
                    print(f"    ep {epoch:3d}  loss={loss:.4f}  "
                          f"acc={acc:.3f}  kappa={kap:.3f}")

            final_acc, final_kap = _evaluate(model, test_loader, is_spiking)
            all_results[model_name][test_sid] = dict(acc=final_acc, kappa=final_kap)
            print(f"    >> Subject {test_sid} final:  acc={final_acc:.4f}  kappa={final_kap:.4f}")
            if save_path:
                _append_csv(save_path, "loso", model_name, test_sid,
                            N_EPOCHS, final_acc, final_kap)
                print(f"    >> Saved to {save_path}")
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # per-model summary
        res = all_results[model_name]
        accs   = [r["acc"]   for r in res.values()]
        kappas = [r["kappa"] for r in res.values()]
        print(f"\n  {model_name.upper()} Summary")
        print(f"  {'Subj':>5}  {'Accuracy':>10}  {'Kappa':>8}")
        print(f"  {'-'*30}")
        for sid, r in sorted(res.items()):
            print(f"  {sid:>5d}  {r['acc']:>10.4f}  {r['kappa']:>8.4f}")
        print(f"  {'-'*30}")
        print(f"  {'Mean':>5}  {np.mean(accs):>10.4f}  {np.mean(kappas):>8.4f}")
        print(f"  {'Std':>5}  {np.std(accs):>10.4f}  {np.std(kappas):>8.4f}")

    # cross-model comparison
    if len(run_models) > 1:
        print(f"\n{'=' * 65}")
        print("  Cross-model comparison (mean +/- std)")
        print(f"{'-' * 65}")
        for m in run_models:
            res = all_results[m]
            accs   = [r["acc"]   for r in res.values()]
            kappas = [r["kappa"] for r in res.values()]
            print(f"  {m.upper():<12}  "
                  f"acc {np.mean(accs):.4f}+/-{np.std(accs):.4f}  "
                  f"kappa {np.mean(kappas):.4f}+/-{np.std(kappas):.4f}")
        print(f"{'=' * 65}\n")

    return all_results


# ==============================================================================
# Within-subject training  (train on T session, test on E session)
# ==============================================================================

def run_within_subject(model_type="both", save_path=None):
    """
    Subject-specific evaluation: for each of the 9 subjects independently,
    train on their T session (288 trials) and test on their E session (288 trials).

    This gives the 'ceiling' accuracy — how well the model can learn one
    person's brain patterns when it has dedicated training data for them.
    Compare against LOSO to see the subject-variability gap.
    """
    SEP1 = "=" * 65
    SEP2 = "-" * 65
    print(f"\n{SEP1}")
    print(f"  BCI Competition IV 2a - Within-Subject Evaluation")
    print(f"  Device : {DEVICE}")
    print(f"  Epochs : {N_EPOCHS}   Batch : {BATCH_SIZE}   LR : {LR}")
    if save_path:
        _init_csv(save_path)
        print(f"  Saving results to : {save_path}")
    print(f"{SEP1}\n")

    # load all subjects
    print("Loading all subjects...")
    all_data = {}
    for sid in range(1, N_SUBJECTS + 1):
        try:
            X_t, y_t = load_subject_train(sid)
            X_e, y_e = load_subject_eval(sid)
            all_data[sid] = dict(Xt=X_t, yt=y_t, Xe=X_e, ye=y_e)
            print(f"  Subject {sid:2d} : {len(y_t):3d} train  {len(y_e):3d} eval")
        except Exception as exc:
            print(f"  Subject {sid:2d} : ERROR - {exc}")
            all_data[sid] = None

    # pre-compute STFT if needed
    if model_type in ("swformer", "both") and SWF_AVAILABLE:
        print("\nComputing STFT features...")
        for sid in range(1, N_SUBJECTS + 1):
            if all_data[sid] is None:
                continue
            d = all_data[sid]
            d["Xt_stft"] = compute_stft_features(d["Xt"])
            d["Xe_stft"] = compute_stft_features(d["Xe"])
            print(f"  Subject {sid:2d} done", end="\r")
        print()

    run_models = []
    if model_type in ("eegnet", "both"):
        run_models.append("eegnet")
    if model_type in ("swformer", "both"):
        if SWF_AVAILABLE:
            run_models.append("swformer")
        else:
            print("[warn] SWformer skipped (import failed)")

    all_results = {m: {} for m in run_models}

    for model_name in run_models:
        is_spiking = model_name == "swformer"
        print(f"\n{SEP2}")
        print(f"  Model : {model_name.upper()}")
        print(f"{SEP2}")

        for sid in range(1, N_SUBJECTS + 1):
            if all_data[sid] is None:
                continue

            print(f"\n  Subject {sid}/9")
            d = all_data[sid]

            if model_name == "swformer":
                X_tr, X_te = normalize_channelwise(
                    d["Xt_stft"], d["Xe_stft"], (0, 2, 3))
                model = _make_swformer().to(DEVICE)
            else:
                X_tr, X_te = normalize_channelwise(d["Xt"], d["Xe"], (0, 2))
                X_tr = X_tr[:, np.newaxis]
                X_te = X_te[:, np.newaxis]
                model = EEGNet(n_samples=X_tr.shape[-1]).to(DEVICE)

            y_tr, y_te = d["yt"], d["ye"]
            print(f"    Train : {len(y_tr)} trials   Test : {len(y_te)} trials")

            train_ds = TensorDataset(torch.tensor(X_tr), torch.tensor(y_tr))
            test_ds  = TensorDataset(torch.tensor(X_te), torch.tensor(y_te))
            # drop_last needs at least 1 full batch; with only 288 trials this is fine
            train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE,
                                      shuffle=True, drop_last=True)
            test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE)

            optimizer = optim.Adam(model.parameters(), lr=LR,
                                   weight_decay=WEIGHT_DECAY)
            scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer,
                                                              T_max=N_EPOCHS)
            criterion = nn.CrossEntropyLoss()

            for epoch in range(1, N_EPOCHS + 1):
                loss = _train_epoch(model, train_loader, optimizer,
                                    criterion, is_spiking)
                scheduler.step()
                log_every = max(1, N_EPOCHS // 5)
                if epoch % log_every == 0 or epoch == N_EPOCHS:
                    acc, kap = _evaluate(model, test_loader, is_spiking)
                    print(f"    ep {epoch:3d}  loss={loss:.4f}  "
                          f"acc={acc:.3f}  kappa={kap:.3f}")

            final_acc, final_kap = _evaluate(model, test_loader, is_spiking)
            all_results[model_name][sid] = dict(acc=final_acc, kappa=final_kap)
            print(f"    >> Subject {sid} final:  acc={final_acc:.4f}  "
                  f"kappa={final_kap:.4f}")
            if save_path:
                _append_csv(save_path, "within_subject", model_name, sid,
                            N_EPOCHS, final_acc, final_kap)
                print(f"    >> Saved to {save_path}")
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # summary
        res    = all_results[model_name]
        accs   = [r["acc"]   for r in res.values()]
        kappas = [r["kappa"] for r in res.values()]
        print(f"\n  {model_name.upper()} Within-Subject Summary")
        print(f"  {'Subj':>5}  {'Accuracy':>10}  {'Kappa':>8}")
        print(f"  {'-'*30}")
        for s, r in sorted(res.items()):
            print(f"  {s:>5d}  {r['acc']:>10.4f}  {r['kappa']:>8.4f}")
        print(f"  {'-'*30}")
        print(f"  {'Mean':>5}  {np.mean(accs):>10.4f}  {np.mean(kappas):>8.4f}")
        print(f"  {'Std':>5}  {np.std(accs):>10.4f}  {np.std(kappas):>8.4f}")

    if len(run_models) > 1:
        print(f"\n{'=' * 65}")
        print("  Cross-model comparison (mean +/- std)")
        print(f"{'-' * 65}")
        for m in run_models:
            res    = all_results[m]
            accs   = [r["acc"]   for r in res.values()]
            kappas = [r["kappa"] for r in res.values()]
            print(f"  {m.upper():<12}  "
                  f"acc {np.mean(accs):.4f}+/-{np.std(accs):.4f}  "
                  f"kappa {np.mean(kappas):.4f}+/-{np.std(kappas):.4f}")
        print(f"{'=' * 65}\n")

    return all_results


# ==============================================================================
# Entry point
# ==============================================================================

def _parse_args():
    p = argparse.ArgumentParser(
        description="BCI Competition IV 2a - EEGNet vs SWformer",
        formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--mode", choices=["loso", "within_subject", "both"],
                   default="loso",
                   help=("loso           : cross-subject (train on 8, test on 1)\n"
                         "within_subject : per-subject  (train/test same person)\n"
                         "both           : run both modes"))
    p.add_argument("--model",      choices=["eegnet", "swformer", "both"],
                   default="both",
                   help="Which model(s) to train (default: both)")
    p.add_argument("--epochs",       type=int,   default=100)
    p.add_argument("--batch_size",   type=int,   default=32)
    p.add_argument("--lr",           type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--save",         type=str,   default=None,
                   metavar="FILE",
                   help="CSV file to append results into after each fold")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    N_EPOCHS     = args.epochs
    BATCH_SIZE   = args.batch_size
    LR           = args.lr
    WEIGHT_DECAY = args.weight_decay

    if args.mode in ("loso", "both"):
        run_loso(args.model, save_path=args.save)
    if args.mode in ("within_subject", "both"):
        run_within_subject(args.model, save_path=args.save)
