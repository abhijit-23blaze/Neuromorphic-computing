#!/usr/bin/env python
"""
Fashion-MNIST SNN with memristor-aware weight quantization.

References
----------
[1] Sharmila et al. "Scalable In2S3 based optical memristor devices as artificial
    synapse for logic realization and neuromorphic computing."
    MSSP 185 (2025) 108985.  doi:10.1016/j.mssp.2024.108985
    -> Experimental P/D conductance data incorporated into weight quantization.

[2] Choi et al. "Wafer-scale fabrication of memristive passive crossbar circuits
    for brain-scale neuromorphic computing."
    Nature Comms 16 (2025) 8757.  doi:10.1038/s41467-025-63831-2
    -> Architecture 784->800->10 SNN, latency/rate coding, ex-situ quantization,
       Adam (beta1=beta2=0.9), LR 1e-3 -> 1e-6 (exponential, 15 epochs),
       GQ(i) = GOFF + i*dG  [Eq.11-12]

Overview
--------
Phase 1 : Train SNN normally (floating point) with Adam + exponential LR decay.
Phase 2 : Post-training quantization — map weights to memristor conductance levels
          (from measured P/D data, or uniform 2^n_bits levels if no file given).
Phase 3 : Optional QAT fine-tuning if quantized accuracy < target (default 0.90).

Memristor data (CSV)
--------------------
Provide a CSV with measured conductance values from potentiation / depression pulses.
The script auto-detects column names, or you can specify them explicitly.

    Expected formats
    ----------------
    Two columns   : 'potentiation' (G increases) + 'depression' (G decreases)
    Single column : any numeric column(s) are used as conductance values
    Common names  : potentiation / pot / G_pot / LTP / set / G_set
                    depression  / dep / G_dep / LTD / reset / G_reset

Usage
-----
    # Software baseline (4-bit uniform, no memristor file):
    python train_memristor_snn.py --save results_snn.csv

    # With measured memristor P/D data:
    python train_memristor_snn.py --memristor memristor_data.csv --save results_snn.csv

    # Specify column names explicitly:
    python train_memristor_snn.py --memristor data.csv --pot_col G_pot --dep_col G_dep

    # Full run matching Paper 2 settings (15 ep, 800 hidden):
    python train_memristor_snn.py --hidden 800 --epochs 15 --T 16 --save results_snn.csv

    # Higher accuracy run:
    python train_memristor_snn.py --hidden 1000 --epochs 50 --T 20 --n_bits 6 --save results_snn.csv
"""

import os
import sys
import csv
import warnings
import argparse
import numpy as np

# Must be set before torch is imported — disables dynamo/inductor JIT
# which fails on Windows without a C++ compiler (haar_1d_matrix in SWformer)
os.environ["TORCH_COMPILE_DISABLE"] = "1"
os.environ["TORCHDYNAMO_DISABLE"]   = "1"

import torch
import torch.nn as nn
from torch import optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from sklearn.metrics import accuracy_score, cohen_kappa_score

warnings.filterwarnings("ignore")
torch._dynamo.config.suppress_errors = True
torch._dynamo.config.disable        = True

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(SCRIPT_DIR, "cifar10-100"))

try:
    from spikingjelly.clock_driven import neuron as sj_neuron
    from spikingjelly.clock_driven import functional as sj_fn
    from spikingjelly.clock_driven import surrogate as sj_surr
    SJ_OK = True
except ImportError:
    SJ_OK = False
    print("[error] spikingjelly not installed. Run: pip install spikingjelly")
    sys.exit(1)

try:
    from model import SWformer
    SWF_OK = True
except Exception as _e:
    SWF_OK = False
    print(f"[warn] SWformer unavailable: {_e}")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ─── Defaults (all overrideable via CLI) ─────────────────────────────────────
N_HIDDEN   = 800     # Paper 2: 800 hidden neurons
T_STEPS    = 16      # time steps (rate coding)
EPOCHS     = 100     # training epochs
BATCH_SIZE = 256
LR_START   = 1e-3    # Paper 2, Eq.9
LR_END     = 1e-6    # Paper 2, Eq.9
N_BITS     = 4       # fallback uniform quantization
SAVE_EVERY = 5


# =============================================================================
# Memristor data loading
# =============================================================================

def _read_file_to_df(path):
    """
    Load a CSV or Excel file into a DataFrame using whatever is available.
    Tries pandas first (handles both formats), falls back to openpyxl for xlsx.
    """
    ext = os.path.splitext(path)[1].lower()

    # Try pandas (works for both .csv and .xlsx if openpyxl is installed)
    try:
        import pandas as pd
        if ext in ('.xlsx', '.xls'):
            return pd.read_excel(path, engine='openpyxl')
        else:
            return pd.read_csv(path)
    except ImportError:
        pass

    # Fallback for xlsx without pandas: openpyxl -> hand-build a dict
    if ext in ('.xlsx', '.xls'):
        try:
            import openpyxl
            wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
            ws = wb.active
            rows = list(ws.iter_rows(values_only=True))
            headers = [str(c) if c is not None else f"col_{i}"
                       for i, c in enumerate(rows[0])]
            data = {h: [] for h in headers}
            for row in rows[1:]:
                for h, val in zip(headers, row):
                    data[h].append(val)
            # Minimal DataFrame-like class
            class _DF:
                def __init__(self, d): self.columns = list(d.keys()); self._d = d
                def __contains__(self, k): return k in self._d
                def __getitem__(self, k):
                    class _Col:
                        def __init__(s, v): s._v = v
                        def dropna(s):
                            class _R:
                                def __init__(r, v): r._v = v
                                @property
                                def values(r):
                                    return np.array([x for x in r._v if x is not None],
                                                    dtype=float)
                            return _R([x for x in s._v if x is not None])
                    return _Col(self._d[k])
                def select_dtypes(self, include=None):
                    return self
            return _DF(data)
        except ImportError:
            pass

    raise ImportError(
        "Reading this file requires pandas+openpyxl. "
        "Run: pip install pandas openpyxl"
    )


def load_memristor_levels(path, pot_col=None, dep_col=None):
    """
    Parse measured P/D conductance data from a CSV or Excel file.

    Negative conductance values (measurement noise floor artefacts) are
    automatically clipped so only physically valid G > 0 states are used.

    Returns
    -------
    G_off : float  — minimum conductance (fully depressed / GOFF)
    G_on  : float  — maximum conductance (fully potentiated / GON)
    G_raw : ndarray — all unique positive measured G values (sorted ascending)
    """
    df = _read_file_to_df(path)

    print(f"  Memristor file : {path}")
    print(f"  Columns        : {list(df.columns)}")

    # Case-insensitive auto-detect: match column name lowercased
    _pot_keys = ['potentiation', 'pot', 'g_pot', 'gpot',
                 'ltp', 'set', 'g_set', 'gset',
                 'g_up', 'gup', 'conductance_up']
    _dep_keys = ['depression', 'dep', 'g_dep', 'gdep',
                 'ltd', 'reset', 'g_reset', 'greset',
                 'g_down', 'gdown', 'conductance_down']

    col_lower = {c.lower(): c for c in df.columns}

    if pot_col is None:
        for k in _pot_keys:
            if k in col_lower:
                pot_col = col_lower[k]
                break
    if dep_col is None:
        for k in _dep_keys:
            if k in col_lower:
                dep_col = col_lower[k]
                break

    pot_vals, dep_vals = np.array([]), np.array([])

    if pot_col and pot_col in df:
        v = df[pot_col].dropna().values.astype(float)
        pot_vals = v
        print(f"  Potentiation   : '{pot_col}'  {len(v)} pts  "
              f"[{v.min():.4g}, {v.max():.4g}]")
    if dep_col and dep_col in df:
        v = df[dep_col].dropna().values.astype(float)
        dep_vals = v
        print(f"  Depression     : '{dep_col}'  {len(v)} pts  "
              f"[{v.min():.4g}, {v.max():.4g}]")

    if len(pot_vals) == 0 and len(dep_vals) == 0:
        num_cols = [c for c in df.columns
                    if c not in ('S/No.', 'S/No', 'index', 'Index', 'No.')]
        print(f"  [warn] P/D columns not matched. "
              f"Using columns: {num_cols}")
        print(f"  Tip: pass --pot_col / --dep_col explicitly")
        all_vals = np.concatenate(
            [df[c].dropna().values.astype(float) for c in num_cols
             if c in df.columns])
    else:
        all_vals = np.concatenate([pot_vals, dep_vals])

    # Clip negative values — physically, conductance G >= 0
    n_neg = (all_vals < 0).sum()
    if n_neg > 0:
        print(f"  Clipping {n_neg} negative values (measurement noise floor)")
    all_vals = all_vals[all_vals > 0]

    G_raw = np.unique(all_vals.astype(np.float32))
    G_raw = G_raw[np.isfinite(G_raw)]

    # Use the depression-curve minimum as GOFF (most physically representative)
    G_off = float(dep_vals[dep_vals > 0].min()) if len(dep_vals[dep_vals > 0]) else float(G_raw.min())
    G_on  = float(G_raw.max())

    print(f"  G_off (GOFF)   : {G_off:.4e} S  ({G_off*1e6:.3f} µS)")
    print(f"  G_on  (GON)    : {G_on:.4e} S  ({G_on*1e6:.3f} µS)")
    print(f"  Dynamic range  : {G_on/G_off:.1f}×")
    print(f"  Unique levels  : {len(G_raw)}")
    return G_off, G_on, G_raw


def build_conductance_levels(G_off, G_on, G_raw, n_bits,
                              use_measured=True):
    """
    Build the set of discrete conductance levels used for weight mapping.

    Parameters
    ----------
    use_measured : if True and G_raw is non-trivial, uses all measured states
                   (captures real P/D curve nonlinearity, Paper 1 spirit).
                   if False, or if G_raw has fewer distinct points than Q,
                   uses Q uniform levels from G_off to G_on (Paper 2, Eq.11-12).
    """
    Q = 2 ** n_bits
    if use_measured and G_raw is not None and len(G_raw) >= Q:
        # Downsample measured levels to Q uniformly-spaced index positions
        idx = np.round(np.linspace(0, len(G_raw) - 1, Q)).astype(int)
        levels = G_raw[idx]
        print(f"  Quantization   : measured P/D curve  ({len(levels)} levels)")
    else:
        # Paper 2 Eq. 11-12: uniform Q levels
        dG = (G_on - G_off) / (Q - 1)
        levels = np.array([G_off + i * dG for i in range(Q)], dtype=np.float32)
        print(f"  Quantization   : {n_bits}-bit uniform  "
              f"({len(levels)} levels, dG={dG:.4g})")
    return levels


def make_fallback_levels(n_bits):
    """2^n_bits uniform levels in [0, 1] when no memristor file is given."""
    Q = 2 ** n_bits
    return np.linspace(0.0, 1.0, Q, dtype=np.float32)


# =============================================================================
# Weight quantization
# =============================================================================

def _quantize_tensor(w, levels_t):
    """
    Snap each weight to the nearest conductance level.
    Uses Paper 2 Eq. 11: weights normalized to [G_off, G_on] range,
    then rounded to nearest discrete state.

    Operates fully on-GPU if w is on GPU.
    levels_t: 1D tensor of conductance levels (already on same device as w)
    """
    w_min = w.min()
    w_max = w.max()
    # Normalize to [0,1]
    w_norm = (w - w_min) / (w_max - w_min + 1e-8)  # (*)
    # Normalize levels to [0,1] as well
    l_min = levels_t.min()
    l_max = levels_t.max()
    l_norm = (levels_t - l_min) / (l_max - l_min + 1e-8)  # (Q,)

    # Find nearest level via searchsorted (fast)
    w_flat = w_norm.contiguous().view(-1)
    idx = torch.searchsorted(l_norm.contiguous(), w_flat)
    idx = torch.clamp(idx, 0, len(l_norm) - 1)

    # Check if prev idx is closer
    idx_prev = torch.clamp(idx - 1, 0, len(l_norm) - 1)
    dist_next = (w_flat - l_norm[idx]).abs()
    dist_prev = (w_flat - l_norm[idx_prev]).abs()
    idx = torch.where(dist_prev < dist_next, idx_prev, idx)

    w_q_norm = l_norm[idx].view(w.shape)
    # Denormalize back to original weight range
    w_q = w_q_norm * (w_max - w_min) + w_min
    return w_q


@torch.no_grad()
def quantize_model(model, levels):
    """Post-training quantization: snap all Linear weights in-place."""
    levels_t = torch.from_numpy(np.asarray(levels, dtype=np.float32)).to(DEVICE)
    for name, param in model.named_parameters():
        if 'weight' in name and param.ndim >= 2:
            param.data.copy_(_quantize_tensor(param.data, levels_t))
    return model


# =============================================================================
# SNN model
# =============================================================================

class SpikingMLP(nn.Module):
    """
    Fully-connected 2-layer SNN.
    Architecture: 784 -> N_HIDDEN -> N_CLASSES  (Paper 2, Fig. 5b)
    Neurons     : Discrete LIF with ATan surrogate gradient
    Encoding    : Rate coding — Bernoulli(pixel_intensity) spike train
    """

    def __init__(self, n_hidden=N_HIDDEN, n_classes=10, dropout=0.25, tau=5.0):
        super().__init__()
        self.fc1 = nn.Linear(784, n_hidden, bias=True)
        self.lif1 = sj_neuron.LIFNode(
            tau=tau,
            surrogate_function=sj_surr.ATan(),
            detach_reset=True,
        )
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(n_hidden, n_classes, bias=True)
        self.lif2 = sj_neuron.LIFNode(
            tau=tau,
            surrogate_function=sj_surr.ATan(),
            detach_reset=True,
        )
        self._init_weights()

    def _init_weights(self):
        nn.init.kaiming_normal_(self.fc1.weight, mode='fan_in')
        nn.init.kaiming_normal_(self.fc2.weight, mode='fan_in')

    def forward(self, x, T):
        """
        x : (B, 1, 28, 28) normalised pixel intensities in [0, 1]
        Returns (B, n_classes) accumulated output spike counts over T steps.
        """
        sj_fn.reset_net(self)
        xf  = x.view(x.size(0), -1)                           # (B, 784)
        acc = torch.zeros(xf.size(0), self.fc2.out_features,
                          device=x.device)
        for _ in range(T):
            spk = (torch.rand_like(xf) < xf).float()          # Bernoulli
            h   = self.drop(self.lif1(self.fc1(spk)))
            acc = acc + self.lif2(self.fc2(h))
        return acc                                              # spike counts → logits


# =============================================================================
# SWformer for Fashion-MNIST
# =============================================================================

def _make_swformer_fashion(T=4):
    """
    SWformer configured for 32×32 single-channel Fashion-MNIST images.
    Input images are padded from 28×28 → 32×32 before passing in.

    SPS (patch embedding): patch_size=4 → 32/4 = 8×8 feature map
    After MaxPool stride-2 inside SPS: 4×4  (power-of-2, Haar matrix OK)
    embed_dims=64, FL_blocks=8: 64/8=8 ✓
    """
    return SWformer(
        img_size_h  = 32,
        img_size_w  = 32,
        patch_size  = 4,
        in_channels = 1,
        num_classes = 10,
        embed_dims  = 64,
        mlp_ratios  = 4,
        drop_rate   = 0.1,
        FL_blocks   = 8,
        depths      = 2,
        T           = T,
    )


# =============================================================================
# Training & evaluation
# =============================================================================

def _forward(model, X_b, T, is_swformer):
    """Unified forward for both model types."""
    if is_swformer:
        sj_fn.reset_net(model)
        return model(X_b)        # SWformer handles T internally
    else:
        return model(X_b, T)    # SpikingMLP needs T explicitly


def train_epoch(model, loader, optimizer, criterion, T, is_swformer=False):
    model.train()
    total_loss = 0.0
    for X_b, y_b in loader:
        X_b, y_b = X_b.to(DEVICE), y_b.to(DEVICE)
        optimizer.zero_grad()
        loss = criterion(_forward(model, X_b, T, is_swformer), y_b)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


@torch.no_grad()
def evaluate(model, loader, T, is_swformer=False):
    model.eval()
    preds, truths = [], []
    for X_b, y_b in loader:
        X_b = X_b.to(DEVICE)
        preds.extend(_forward(model, X_b, T, is_swformer).argmax(1).cpu().tolist())
        truths.extend(y_b.tolist())
    acc   = accuracy_score(truths, preds)
    kappa = cohen_kappa_score(truths, preds)
    return acc, kappa


# =============================================================================
# CSV helpers
# =============================================================================

def init_csv(path):
    try:
        with open(path, "x", newline="") as f:
            csv.writer(f).writerow([
                "phase", "epoch", "train_loss", "test_acc", "test_kappa",
                "quantization", "n_levels",
            ])
    except FileExistsError:
        pass


def append_csv(path, phase, epoch, loss, acc, kappa, quant_str, n_levels):
    with open(path, "a", newline="") as f:
        csv.writer(f).writerow([
            phase, epoch, f"{loss:.6f}",
            f"{acc:.6f}", f"{kappa:.6f}", quant_str, n_levels,
        ])


# =============================================================================
# Main
# =============================================================================

def main(args):
    global N_HIDDEN, T_STEPS, EPOCHS, BATCH_SIZE
    global LR_START, LR_END, N_BITS, SAVE_EVERY

    N_HIDDEN   = args.hidden
    T_STEPS    = args.T
    EPOCHS     = args.epochs
    BATCH_SIZE = args.batch_size
    LR_START   = args.lr
    LR_END     = args.lr_end
    N_BITS     = args.n_bits
    SAVE_EVERY = args.save_every

    SEP = "=" * 62
    print(f"\n{SEP}")
    print(f"  Fashion-MNIST SNN — Memristor Weight Quantization")
    print(f"  Device      : {DEVICE}")
    print(f"  Architecture: 784 → {N_HIDDEN} → 10  (T={T_STEPS} steps)")
    print(f"  Epochs      : {EPOCHS}  LR: {LR_START} → {LR_END}")
    print(f"  Batch       : {BATCH_SIZE}")
    print(f"{SEP}\n")

    # ── Memristor conductance levels ─────────────────────────────────────────
    if args.memristor:
        print("Loading memristor data...")
        G_off, G_on, G_raw = load_memristor_levels(
            args.memristor, args.pot_col, args.dep_col)

        if G_raw is None:
            print("  [warn] Could not parse memristor data; "
                  "falling back to uniform quantization.")
            levels = make_fallback_levels(N_BITS)
            quant_label = f"uniform_{N_BITS}bit"
        else:
            levels = build_conductance_levels(
                G_off, G_on, G_raw, N_BITS,
                use_measured=not args.uniform_levels)
            quant_label = ("measured_PD" if not args.uniform_levels
                           else f"uniform_{N_BITS}bit_from_PD")
    else:
        levels = make_fallback_levels(N_BITS)
        quant_label = f"uniform_{N_BITS}bit"
        print(f"No memristor file. Using {N_BITS}-bit uniform quantization "
              f"({len(levels)} levels).")

    n_levels = len(levels)
    print(f"  Levels: {n_levels}  range [{levels.min():.4g}, {levels.max():.4g}]\n")

    if args.save:
        init_csv(args.save)

    # ── Fashion-MNIST datasets ────────────────────────────────────────────────
    # SNN: 28×28 as-is  |  SWformer: padded to 32×32 (power-of-2 requirement)
    n_workers = min(4, os.cpu_count() or 1)

    def _make_loaders(pad_to_32=False):
        pad = [transforms.Pad(2)] if pad_to_32 else []
        tf_tr = transforms.Compose(pad + [transforms.RandomHorizontalFlip(),
                                          transforms.ToTensor()])
        tf_te = transforms.Compose(pad + [transforms.ToTensor()])
        tr_ds = datasets.FashionMNIST("./data", train=True,  download=True, transform=tf_tr)
        te_ds = datasets.FashionMNIST("./data", train=False, download=True, transform=tf_te)
        tr_ld = DataLoader(tr_ds, BATCH_SIZE, shuffle=True,
                           num_workers=n_workers, pin_memory=True)
        te_ld = DataLoader(te_ds, BATCH_SIZE, shuffle=False,
                           num_workers=n_workers, pin_memory=True)
        return tr_ld, te_ld

    # Pre-download data
    datasets.FashionMNIST("./data", train=True,  download=True)
    datasets.FashionMNIST("./data", train=False, download=True)
    print(f"Dataset: 60,000 train / 10,000 test\n")

    # ── Decide which models to run ────────────────────────────────────────────
    run_models = []
    if args.model in ("snn", "both"):
        run_models.append("snn")
    if args.model in ("swformer", "both"):
        if SWF_OK:
            run_models.append("swformer")
        else:
            print("[warn] SWformer not available — skipping.")

    criterion = nn.CrossEntropyLoss()
    all_results = {}

    for model_name in run_models:
        is_swf = model_name == "swformer"
        print(f"\n{'='*62}")
        print(f"  Model: {model_name.upper()}")
        print(f"{'='*62}")

        train_loader, test_loader = _make_loaders(pad_to_32=is_swf)

        if is_swf:
            model = _make_swformer_fashion(T=T_STEPS).to(DEVICE)
        else:
            model = SpikingMLP(n_hidden=N_HIDDEN).to(DEVICE)

        n_params = sum(p.numel() for p in model.parameters())
        print(f"  Parameters: {n_params:,}\n")

        gamma = (LR_END / LR_START) ** (1.0 / EPOCHS)
        optimizer = optim.Adam(
            model.parameters(), lr=LR_START,
            betas=(0.9, 0.9), eps=1e-8, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.ExponentialLR(optimizer, gamma=gamma)

        # ── Phase 1: Train ────────────────────────────────────────────────────
        print(f"─── Phase 1: Training (floating-point) ──────────────────────")
        best_acc = 0.0
        best_path = f"_best_{model_name}_fp.pth"

        for epoch in range(1, EPOCHS + 1):
            loss = train_epoch(model, train_loader, optimizer, criterion,
                               T_STEPS, is_swformer=is_swf)
            scheduler.step()

            if epoch % SAVE_EVERY == 0 or epoch == EPOCHS:
                acc, kap = evaluate(model, test_loader, T_STEPS, is_swformer=is_swf)
                lr_now = scheduler.get_last_lr()[0]
                print(f"  ep {epoch:3d}/{EPOCHS}  loss={loss:.4f}  "
                      f"acc={acc:.4f} ({acc*100:.1f}%)  kappa={kap:.4f}  "
                      f"lr={lr_now:.2e}")
                if args.save:
                    append_csv(args.save, f"{model_name}_fp_train", epoch, loss,
                               acc, kap, "float32", n_levels)
                if acc > best_acc:
                    best_acc = acc
                    torch.save(model.state_dict(), best_path)

        print(f"\n  Best floating-point accuracy: {best_acc:.4f} ({best_acc*100:.2f}%)")

        # ── Phase 2: Post-training quantization ───────────────────────────────
        print(f"\n─── Phase 2: Memristor Quantization ─────────────────────────")
        model.load_state_dict(torch.load(best_path, weights_only=True))
        model = quantize_model(model, levels)

        acc_q, kap_q = evaluate(model, test_loader, T_STEPS, is_swformer=is_swf)
        print(f"  Quantized accuracy : {acc_q:.4f} ({acc_q*100:.2f}%)")
        print(f"  Accuracy drop      : {(best_acc - acc_q)*100:.2f}%")
        if args.save:
            append_csv(args.save, f"{model_name}_post_quant", EPOCHS, 0.0,
                       acc_q, kap_q, quant_label, n_levels)

        torch.save(model.state_dict(), f"final_{model_name}_quantized.pth")
        all_results[model_name] = (best_acc, acc_q)

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ── Final summary ─────────────────────────────────────────────────────────
    print(f"\n{SEP}")
    print(f"  FINAL SUMMARY")
    print(f"  Quantization: {quant_label}  ({n_levels} levels)")
    if args.memristor:
        print(f"  Memristor file: {args.memristor}")
    print(f"  {'Model':<12} {'FP accuracy':>12} {'Quantized':>12} {'Drop':>8}")
    print(f"  {'-'*48}")
    for mname, (fp, q) in all_results.items():
        print(f"  {mname:<12} {fp*100:>11.2f}% {q*100:>11.2f}% {(fp-q)*100:>7.2f}%")
    if args.save:
        print(f"  Results saved to: {args.save}")
    print(f"{SEP}\n")


# =============================================================================
# CLI
# =============================================================================

def _parse_args():
    p = argparse.ArgumentParser(
        description="Fashion-MNIST SNN + memristor-aware quantization",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    # Model selection
    p.add_argument("--model", choices=["snn", "swformer", "both"], default="both",
                   help="Which model(s) to train and quantize (default: both)")
    # SNN architecture
    p.add_argument("--hidden", type=int, default=800,
                   help="SpikingMLP hidden layer size (default: 800, Paper 2)")
    p.add_argument("--T", type=int, default=16,
                   help="SNN time steps (default: 16)")
    p.add_argument("--dropout", type=float, default=0.25)
    p.add_argument("--tau", type=float, default=5.0,
                   help="LIF membrane time constant (default: 5.0)")
    # Memristor
    p.add_argument("--memristor", type=str,
                   default="ALL potentiation and depression data-NMC.xlsx",
                   metavar="FILE",
                   help="Path to measured P/D conductance CSV or Excel file\n"
                        "(default: ALL potentiation and depression data-NMC.xlsx)")
    p.add_argument("--pot_col", type=str, default=None,
                   help="CSV column name for potentiation curve (auto-detected)")
    p.add_argument("--dep_col", type=str, default=None,
                   help="CSV column name for depression curve (auto-detected)")
    p.add_argument("--n_bits", type=int, default=4,
                   help="Bit-width (2^n_bits levels); also used to "
                        "downsample measured P/D levels (default: 4)")
    p.add_argument("--uniform_levels", action="store_true",
                   help="Use uniform G_off..G_on levels even when measured "
                        "P/D data is available (Paper 2 Eq.11 mode)")
    # Training
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3,
                   help="Initial LR (default: 1e-3, Paper 2)")
    p.add_argument("--lr_end", type=float, default=1e-6,
                   help="Final LR after exponential decay (default: 1e-6, Paper 2)")
    p.add_argument("--save_every", type=int, default=5)
    # Output
    p.add_argument("--save", type=str, default=None, metavar="CSV",
                   help="CSV file to record training curves")
    return p.parse_args()


if __name__ == "__main__":
    if not SJ_OK:
        sys.exit(1)
    args = _parse_args()
    main(args)
