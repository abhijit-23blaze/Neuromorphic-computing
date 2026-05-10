#!/usr/bin/env python
"""
BCI Competition IV Dataset 2a - Iteration 2
Changes over train_bci.py:
  * CWT features (pywt complex Morlet) instead of STFT
  * 64x64 time-frequency scalograms
  * Larger SWformer: embed_dims=256, depths=3, img_size=64
  * 2-stage fine-tuning for SWformer:
      Stage 1 - LOSO pre-train on 8 subjects
      Stage 2 - fine-tune on held-out subject's T-session (differential LR)

Usage:
    python train_bci_v2.py                         # both models, 100 epochs
    python train_bci_v2.py --model swformer        # SWformer only
    python train_bci_v2.py --model eegnet          # EEGNet only
    python train_bci_v2.py --epochs 50 --ft_epochs 20
    python train_bci_v2.py --save v2_results.csv

Extra requirements (beyond requirements.txt):
    pip install mne scipy scikit-learn PyWavelets
"""

import sys
import os
import warnings
import argparse

warnings.filterwarnings("ignore")

os.environ["TORCH_COMPILE_DISABLE"] = "1"

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(SCRIPT_DIR, "cifar10-100"))

import csv
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from scipy.io import loadmat
from sklearn.metrics import accuracy_score, cohen_kappa_score
import mne
import pywt

try:
    from model import SWformer
    from spikingjelly.clock_driven import functional as sj_fn
    SWF_AVAILABLE = True
except Exception as _e:
    print(f"[warn] SWformer unavailable: {_e}")
    SWF_AVAILABLE = False

# =============================================================================
# Configuration
# =============================================================================
DATA_DIR     = os.path.join(SCRIPT_DIR, "2a")
N_SUBJECTS   = 9
N_CLASSES    = 4
FS           = 250       # Hz
TMIN         = 0.5       # epoch start relative to cue (s)
TMAX         = 4.5       # epoch end   relative to cue (s)
N_CHANNELS   = 22
CWT_SIZE     = 64        # scalogram side length (freq bins × time bins)
DEVICE       = torch.device("cuda" if torch.cuda.is_available() else "cpu")

N_EPOCHS     = 100
FT_EPOCHS    = 30        # subject fine-tuning epochs (0 to disable)
BATCH_SIZE   = 32
LR           = 1e-3
FT_LR        = 5e-5      # fine-tuning LR for head; backbone gets FT_LR / 10
WEIGHT_DECAY = 1e-4

_TRAIN_CODES = {"769": 0, "770": 1, "771": 2, "772": 3}
_EVAL_CODE   = "783"

# =============================================================================
# Data loading (unchanged from train_bci.py)
# =============================================================================

def _load_filtered_raw(filepath):
    raw = mne.io.read_raw_gdf(filepath, preload=True, verbose=False)
    raw.pick(raw.ch_names[:N_CHANNELS])
    raw.filter(4.0, 40.0, method="iir", verbose=False)
    return raw


def _get_event_desc(event_id_val, id_to_desc):
    desc = str(id_to_desc.get(event_id_val, event_id_val))
    for code in list(_TRAIN_CODES.keys()) + [_EVAL_CODE]:
        if desc == code or desc.endswith(f"/{code}"):
            return code
    return desc


def _extract_epochs_from_raw(raw, target_codes, labels_override=None):
    events, event_id_map = mne.events_from_annotations(raw, verbose=False)
    id_to_desc = {v: k for k, v in event_id_map.items()}
    sfreq    = raw.info["sfreq"]
    n_samp   = int((TMAX - TMIN) * sfreq)
    data     = raw.get_data()
    X, y     = [], []
    lbl_cur  = 0
    for ev in events:
        desc = _get_event_desc(ev[2], id_to_desc)
        if desc not in target_codes:
            continue
        start = int(ev[0] + TMIN * sfreq)
        end   = start + n_samp
        if end > data.shape[1]:
            continue
        X.append(data[:, start:end])
        if labels_override is not None:
            if lbl_cur < len(labels_override):
                y.append(int(labels_override[lbl_cur]))
                lbl_cur += 1
        else:
            y.append(_TRAIN_CODES[desc])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int64)


def load_subject_train(sid):
    fp  = os.path.join(DATA_DIR, f"A{sid:02d}T.gdf")
    raw = _load_filtered_raw(fp)
    return _extract_epochs_from_raw(raw, set(_TRAIN_CODES.keys()))


def load_subject_eval(sid):
    fp  = os.path.join(DATA_DIR, f"A{sid:02d}E.gdf")
    lp  = os.path.join(DATA_DIR, "true_labels", f"A{sid:02d}E.mat")
    raw = _load_filtered_raw(fp)
    mat = loadmat(lp)
    labels = mat["classlabel"].flatten() - 1   # 1-4 -> 0-3
    return _extract_epochs_from_raw(raw, {_EVAL_CODE}, labels_override=labels)


# =============================================================================
# CWT feature extraction
# =============================================================================

def compute_cwt_features(X, img_size=CWT_SIZE, fs=FS):
    """
    Convert raw EEG epochs to per-channel CWT magnitude scalograms.

    Input : X     (N, 22, T_samples)
    Output: feats (N, 22, img_size, img_size)

    Wavelet  : complex Morlet 'cmor1.5-1.0'
    Freq axis: img_size log-spaced bins from 40 Hz down to 1 Hz
    Time axis: uniformly decimated from T_samples to img_size

    pywt.cwt broadcasts over the channel axis — one FFT-based call per trial.
    Output shape from pywt: (n_scales, n_channels, T)
    """
    center_freq = pywt.central_frequency('cmor1.5-1.0')
    freqs_hz    = np.geomspace(40.0, 1.0, img_size)      # 40 Hz → 1 Hz (high → low)
    scales      = center_freq * fs / freqs_hz             # corresponding CWT scales

    N, C, T = X.shape
    t_idx   = np.round(np.linspace(0, T - 1, img_size)).astype(int)

    feats = np.zeros((N, C, img_size, img_size), dtype=np.float32)
    for i in range(N):
        # X[i] shape: (22, T) — pywt applies CWT along the last axis
        coef, _ = pywt.cwt(X[i], scales, 'cmor1.5-1.0', sampling_period=1.0 / fs)
        # coef shape: (img_size, 22, T) complex128
        mag = np.abs(coef).astype(np.float32)             # (64, 22, T)
        feats[i] = mag[:, :, t_idx].transpose(1, 0, 2)   # (22, 64, 64)
    return feats


def normalize_channelwise(X_train, X_test, ndim_reduce):
    """Per-channel z-score using training-set statistics."""
    axes = tuple(ndim_reduce)
    mean = X_train.mean(axis=axes, keepdims=True)
    std  = X_train.std(axis=axes,  keepdims=True) + 1e-8
    return (X_train - mean) / std, (X_test - mean) / std


def _norm_with_stats(X, mean, std):
    return (X - mean) / std


# =============================================================================
# EEGNet (unchanged from train_bci.py)
# =============================================================================

class EEGNet(nn.Module):
    """Input: (B, 1, n_channels, n_samples)"""
    def __init__(self, n_classes=N_CLASSES, n_channels=N_CHANNELS, n_samples=1000,
                 F1=8, D=2, F2=16, kernel_length=64, dropout=0.5):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(1, F1, (1, kernel_length), padding=(0, kernel_length // 2), bias=False),
            nn.BatchNorm2d(F1),
            nn.Conv2d(F1, F1 * D, (n_channels, 1), groups=F1, bias=False),
            nn.BatchNorm2d(F1 * D),
            nn.ELU(),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(dropout),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(F1 * D, F1 * D, (1, 16), padding=(0, 8), groups=F1 * D, bias=False),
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
        x = self.block1(x)
        x = self.block2(x)
        return self.classifier(x.flatten(1))


# =============================================================================
# SWformer v2 — larger, 64x64 CWT input
# =============================================================================

def _make_swformer_v2():
    """
    SWformer configured for 64x64 CWT scalogram input.

    Input:         (B, 22, 64, 64) — 22 EEG channels, 64x64 time-freq image
    After SPS:     (T, B, 256, 16, 16)  — 16x16, power-of-2, square  OK
    Haar matrix:   16x16  OK  (FATM requires H_feat == W_feat == power-of-2)
    FL_blocks = 8: 256 / 8 = 32  OK
    """
    return SWformer(
        img_size_h  = CWT_SIZE,
        img_size_w  = CWT_SIZE,
        patch_size  = 4,
        in_channels = N_CHANNELS,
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


def _make_ft_optimizer(model, ft_lr=FT_LR, head_mult=10.0):
    """Differential LR: backbone = ft_lr/head_mult, head = ft_lr."""
    backbone = [p for n, p in model.named_parameters() if 'head' not in n]
    head     = [p for n, p in model.named_parameters() if 'head' in n]
    return optim.Adam([
        {'params': backbone, 'lr': ft_lr / head_mult},
        {'params': head,     'lr': ft_lr},
    ], weight_decay=WEIGHT_DECAY)


# =============================================================================
# CSV helpers
# =============================================================================

def _init_csv(path):
    try:
        with open(path, "x", newline="") as f:
            csv.writer(f).writerow(
                ["mode", "model", "subject", "epochs", "accuracy", "kappa"])
    except FileExistsError:
        pass


def _append_csv(path, mode, model_name, subject, n_epochs, acc, kappa):
    with open(path, "a", newline="") as f:
        csv.writer(f).writerow(
            [mode, model_name, subject, n_epochs,
             f"{acc:.6f}", f"{kappa:.6f}"])


# =============================================================================
# LOSO v2 with 2-stage fine-tuning
# =============================================================================

def run_loso_v2(model_type="both", save_path=None):
    SEP1 = "=" * 70
    SEP2 = "-" * 70
    print(f"\n{SEP1}")
    print(f"  BCI Comp IV 2a - LOSO v2  (CWT 64x64, larger SWformer, 2-stage FT)")
    print(f"  Device    : {DEVICE}")
    print(f"  LOSO epochs: {N_EPOCHS}   FT epochs: {FT_EPOCHS}")
    print(f"  Batch     : {BATCH_SIZE}   LR: {LR}   FT_LR: {FT_LR}")
    if save_path:
        _init_csv(save_path)
        print(f"  Saving to : {save_path}")
    print(f"{SEP1}\n")

    # ------------------------------------------------------------------
    # 1. Load raw EEG for all subjects
    # ------------------------------------------------------------------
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

    # ------------------------------------------------------------------
    # 2. Pre-compute CWT scalograms (shared across all folds)
    # ------------------------------------------------------------------
    if model_type in ("swformer", "both") and SWF_AVAILABLE:
        print(f"\nComputing CWT features ({CWT_SIZE}x{CWT_SIZE}) for all subjects...")
        for sid in range(1, N_SUBJECTS + 1):
            if all_data[sid] is None:
                continue
            d = all_data[sid]
            print(f"  Subject {sid:2d} train...", end=" ", flush=True)
            d["Xt_cwt"] = compute_cwt_features(d["Xt"])
            print(f"eval...", end=" ", flush=True)
            d["Xe_cwt"] = compute_cwt_features(d["Xe"])
            print(f"done  shapes: {d['Xt_cwt'].shape}, {d['Xe_cwt'].shape}")

    # ------------------------------------------------------------------
    # 3. Decide which models to run
    # ------------------------------------------------------------------
    run_models = []
    if model_type in ("eegnet", "both"):
        run_models.append("eegnet")
    if model_type in ("swformer", "both"):
        if SWF_AVAILABLE:
            run_models.append("swformer")
        else:
            print("[warn] SWformer skipped (import failed)")

    all_results = {m: {} for m in run_models}

    # ------------------------------------------------------------------
    # 4. Main LOSO loop
    # ------------------------------------------------------------------
    for model_name in run_models:
        is_spiking = model_name == "swformer"
        print(f"\n{SEP2}")
        print(f"  Model : {model_name.upper()}")
        print(f"{SEP2}")

        for test_sid in range(1, N_SUBJECTS + 1):
            if all_data[test_sid] is None:
                continue

            print(f"\n  Fold {test_sid}/9  (held-out: subject {test_sid})")
            train_sids = [s for s in range(1, N_SUBJECTS + 1)
                          if s != test_sid and all_data[s] is not None]

            # ---- build normalised train / test / fine-tune arrays ------
            if model_name == "swformer":
                X_tr_raw = np.concatenate([all_data[s]["Xt_cwt"] for s in train_sids])
                y_tr     = np.concatenate([all_data[s]["yt"]     for s in train_sids])
                X_te_raw = all_data[test_sid]["Xe_cwt"]
                y_te     = all_data[test_sid]["ye"]
                X_ft_raw = all_data[test_sid]["Xt_cwt"]   # T-session of held-out subject
                y_ft     = all_data[test_sid]["yt"]

                # z-score from LOSO train stats; apply same stats to te and ft
                axes    = (0, 2, 3)
                tr_mean = X_tr_raw.mean(axis=axes, keepdims=True)
                tr_std  = X_tr_raw.std(axis=axes,  keepdims=True) + 1e-8
                X_tr = _norm_with_stats(X_tr_raw, tr_mean, tr_std)
                X_te = _norm_with_stats(X_te_raw, tr_mean, tr_std)
                X_ft = _norm_with_stats(X_ft_raw, tr_mean, tr_std)

                model = _make_swformer_v2().to(DEVICE)
            else:
                X_tr_raw = np.concatenate([all_data[s]["Xt"] for s in train_sids])
                y_tr     = np.concatenate([all_data[s]["yt"] for s in train_sids])
                X_te_raw = all_data[test_sid]["Xe"]
                y_te     = all_data[test_sid]["ye"]

                axes    = (0, 2)
                tr_mean = X_tr_raw.mean(axis=axes, keepdims=True)
                tr_std  = X_tr_raw.std(axis=axes,  keepdims=True) + 1e-8
                X_tr = _norm_with_stats(X_tr_raw, tr_mean, tr_std)[:, np.newaxis]
                X_te = _norm_with_stats(X_te_raw, tr_mean, tr_std)[:, np.newaxis]

                model = EEGNet(n_samples=X_tr.shape[-1]).to(DEVICE)

            print(f"    Train: {len(y_tr):4d} trials   Test: {len(y_te):3d} trials")

            train_ds     = TensorDataset(torch.tensor(X_tr), torch.tensor(y_tr))
            test_ds      = TensorDataset(torch.tensor(X_te), torch.tensor(y_te))
            train_loader = DataLoader(train_ds, BATCH_SIZE, shuffle=True, drop_last=True)
            test_loader  = DataLoader(test_ds,  BATCH_SIZE)

            optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
            scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=N_EPOCHS)
            criterion = nn.CrossEntropyLoss()

            # ---- Stage 1: LOSO pre-training --------------------------------
            log_every = max(1, N_EPOCHS // 5)
            for epoch in range(1, N_EPOCHS + 1):
                loss = _train_epoch(model, train_loader, optimizer, criterion, is_spiking)
                scheduler.step()
                if epoch % log_every == 0 or epoch == N_EPOCHS:
                    acc, kap = _evaluate(model, test_loader, is_spiking)
                    print(f"    ep {epoch:3d}  loss={loss:.4f}  acc={acc:.3f}  kappa={kap:.3f}")

            pre_acc, pre_kap = _evaluate(model, test_loader, is_spiking)
            print(f"    [pretrain]   subj {test_sid}: acc={pre_acc:.4f}  kappa={pre_kap:.4f}")
            if save_path:
                _append_csv(save_path, "loso_pretrain", model_name,
                            test_sid, N_EPOCHS, pre_acc, pre_kap)

            # ---- Stage 2: subject-specific fine-tuning (SWformer only) ----
            if model_name == "swformer" and FT_EPOCHS > 0:
                print(f"    Fine-tuning on subject {test_sid} T-session "
                      f"({len(y_ft)} trials, {FT_EPOCHS} epochs)...")
                ft_ds     = TensorDataset(torch.tensor(X_ft), torch.tensor(y_ft))
                ft_loader = DataLoader(ft_ds, BATCH_SIZE, shuffle=True, drop_last=True)
                ft_opt    = _make_ft_optimizer(model, ft_lr=FT_LR)
                ft_sched  = optim.lr_scheduler.CosineAnnealingLR(ft_opt, T_max=FT_EPOCHS)
                ft_log    = max(1, FT_EPOCHS // 5)
                for ep in range(1, FT_EPOCHS + 1):
                    loss = _train_epoch(model, ft_loader, ft_opt, criterion, is_spiking)
                    ft_sched.step()
                    if ep % ft_log == 0 or ep == FT_EPOCHS:
                        acc, kap = _evaluate(model, test_loader, is_spiking)
                        print(f"    ft ep {ep:3d}  loss={loss:.4f}  "
                              f"acc={acc:.3f}  kappa={kap:.3f}")

                ft_acc, ft_kap = _evaluate(model, test_loader, is_spiking)
                print(f"    [fine-tuned] subj {test_sid}: acc={ft_acc:.4f}  kappa={ft_kap:.4f}")
                if save_path:
                    _append_csv(save_path, "loso_finetuned", model_name,
                                test_sid, FT_EPOCHS, ft_acc, ft_kap)
                all_results[model_name][test_sid] = dict(
                    acc_pre=pre_acc, kap_pre=pre_kap, acc_ft=ft_acc, kap_ft=ft_kap)
            else:
                all_results[model_name][test_sid] = dict(acc=pre_acc, kappa=pre_kap)

            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # ---- per-model summary -------------------------------------------
        res = all_results[model_name]
        if model_name == "swformer" and FT_EPOCHS > 0:
            accs_pre = [r["acc_pre"] for r in res.values()]
            accs_ft  = [r["acc_ft"]  for r in res.values()]
            kaps_pre = [r["kap_pre"] for r in res.values()]
            kaps_ft  = [r["kap_ft"]  for r in res.values()]
            print(f"\n  SWFORMER v2 Summary  (pretrain -> fine-tuned)")
            print(f"  {'Subj':>5}  {'Pre Acc':>9}  {'FT Acc':>9}  "
                  f"{'Pre Kappa':>11}  {'FT Kappa':>11}")
            print(f"  {'-'*55}")
            for sid in sorted(res):
                r = res[sid]
                print(f"  {sid:>5d}  {r['acc_pre']:>9.4f}  {r['acc_ft']:>9.4f}  "
                      f"{r['kap_pre']:>11.4f}  {r['kap_ft']:>11.4f}")
            print(f"  {'-'*55}")
            print(f"  {'Mean':>5}  {np.mean(accs_pre):>9.4f}  {np.mean(accs_ft):>9.4f}  "
                  f"{np.mean(kaps_pre):>11.4f}  {np.mean(kaps_ft):>11.4f}")
            print(f"  {'Std':>5}  {np.std(accs_pre):>9.4f}  {np.std(accs_ft):>9.4f}  "
                  f"{np.std(kaps_pre):>11.4f}  {np.std(kaps_ft):>11.4f}")
            gain = np.mean(accs_ft) - np.mean(accs_pre)
            print(f"\n  Fine-tuning gain: {gain:+.4f} ({gain*100:+.2f}%)")
        else:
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

    # ---- cross-model comparison ------------------------------------------
    if len(run_models) > 1:
        print(f"\n{'=' * 70}")
        print("  Cross-model comparison (mean +/- std)")
        print(f"{'-' * 70}")
        for m in run_models:
            r = all_results[m]
            if m == "swformer" and FT_EPOCHS > 0:
                accs = [v["acc_ft"] for v in r.values()]
                kaps = [v["kap_ft"] for v in r.values()]
                tag  = "(fine-tuned)"
            else:
                accs = [v["acc"]   for v in r.values()]
                kaps = [v["kappa"] for v in r.values()]
                tag  = ""
            print(f"  {m.upper():<12} {tag:<14}  "
                  f"acc {np.mean(accs):.4f}+/-{np.std(accs):.4f}  "
                  f"kappa {np.mean(kaps):.4f}+/-{np.std(kaps):.4f}")
        print(f"{'=' * 70}\n")

    return all_results


# =============================================================================
# Entry point
# =============================================================================

def _parse_args():
    p = argparse.ArgumentParser(
        description="BCI Comp IV 2a — v2: CWT features + 2-stage fine-tuning",
        formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--model",        choices=["eegnet", "swformer", "both"],
                   default="both",
                   help="Which model(s) to run (default: both)")
    p.add_argument("--epochs",       type=int,   default=100,
                   help="LOSO pre-training epochs (default: 100)")
    p.add_argument("--ft_epochs",    type=int,   default=30,
                   help="Subject fine-tuning epochs for SWformer (0 = disabled, default: 30)")
    p.add_argument("--batch_size",   type=int,   default=32)
    p.add_argument("--lr",           type=float, default=1e-3)
    p.add_argument("--ft_lr",        type=float, default=5e-5,
                   help="Head LR during fine-tuning (backbone gets ft_lr/10)")
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--save",         type=str,   default=None, metavar="FILE",
                   help="CSV file to append results after each fold")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    N_EPOCHS     = args.epochs
    FT_EPOCHS    = args.ft_epochs
    BATCH_SIZE   = args.batch_size
    LR           = args.lr
    FT_LR        = args.ft_lr
    WEIGHT_DECAY = args.weight_decay

    run_loso_v2(args.model, save_path=args.save)
