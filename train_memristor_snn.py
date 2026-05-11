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
import torch
import torch.nn as nn
from torch import optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from sklearn.metrics import accuracy_score, cohen_kappa_score

warnings.filterwarnings("ignore")
os.environ["TORCH_COMPILE_DISABLE"] = "1"

try:
    from spikingjelly.clock_driven import neuron as sj_neuron
    from spikingjelly.clock_driven import functional as sj_fn
    from spikingjelly.clock_driven import surrogate as sj_surr
    SJ_OK = True
except ImportError:
    SJ_OK = False
    print("[error] spikingjelly not installed. Run: pip install spikingjelly")
    sys.exit(1)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ─── Defaults (all overrideable via CLI) ─────────────────────────────────────
N_HIDDEN   = 800     # Paper 2: 800 hidden neurons
T_STEPS    = 16      # time steps (rate coding)
EPOCHS     = 50      # training epochs
FT_EPOCHS  = 20      # QAT fine-tune epochs (only if quantized acc < target)
BATCH_SIZE = 256
LR_START   = 1e-3    # Paper 2, Eq.9
LR_END     = 1e-6    # Paper 2, Eq.9
N_BITS     = 4       # fallback uniform quantization
SAVE_EVERY = 5
TARGET_ACC = 0.90    # trigger QAT fine-tune if quantized acc drops below this


# =============================================================================
# Memristor data loading
# =============================================================================

def load_memristor_levels(csv_path, pot_col=None, dep_col=None):
    """
    Parse measured P/D conductance data from a CSV file.

    Returns
    -------
    G_off : float  — minimum (fully depressed) conductance
    G_on  : float  — maximum (fully potentiated) conductance
    G_raw : ndarray — all unique measured G values (sorted ascending)
    """
    try:
        import pandas as pd
    except ImportError:
        print("[error] pandas required: pip install pandas")
        return None, None, None

    df = pd.read_csv(csv_path)
    print(f"  Memristor CSV  : {csv_path}")
    print(f"  Columns        : {list(df.columns)}")
    print(f"  Rows           : {len(df)}")

    # Auto-detect column names (common conventions from literature)
    _pot_keys = ['potentiation', 'pot', 'G_pot', 'Gpot', 'g_pot',
                 'LTP', 'ltp', 'Set', 'set', 'G_set', 'Gset',
                 'G_up', 'gup', 'conductance_up', 'Potentiation']
    _dep_keys = ['depression', 'dep', 'G_dep', 'Gdep', 'g_dep',
                 'LTD', 'ltd', 'Reset', 'reset', 'G_reset', 'Greset',
                 'G_down', 'gdown', 'conductance_down', 'Depression']

    if pot_col is None:
        for k in _pot_keys:
            if k in df.columns:
                pot_col = k
                break
    if dep_col is None:
        for k in _dep_keys:
            if k in df.columns:
                dep_col = k
                break

    vals = []
    if pot_col and pot_col in df.columns:
        v = df[pot_col].dropna().values.astype(float)
        vals.extend(v.tolist())
        print(f"  Potentiation   : '{pot_col}'  {len(v)} pts  "
              f"[{v.min():.4g}, {v.max():.4g}]")
    if dep_col and dep_col in df.columns:
        v = df[dep_col].dropna().values.astype(float)
        vals.extend(v.tolist())
        print(f"  Depression     : '{dep_col}'  {len(v)} pts  "
              f"[{v.min():.4g}, {v.max():.4g}]")

    if not vals:
        # Fallback: all numeric columns
        num_cols = df.select_dtypes(include='number').columns.tolist()
        print(f"  [warn] P/D columns not matched. "
              f"Using all numeric columns: {num_cols}")
        print(f"  Tip: specify --pot_col and --dep_col explicitly")
        vals = df[num_cols].values.flatten().tolist()

    G_raw = np.unique(np.array(vals, dtype=np.float32))
    G_raw = G_raw[np.isfinite(G_raw)]
    G_off, G_on = float(G_raw.min()), float(G_raw.max())
    print(f"  G_off (min)    : {G_off:.6g}")
    print(f"  G_on  (max)    : {G_on:.6g}")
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
# Training & evaluation
# =============================================================================

def train_epoch(model, loader, optimizer, criterion, T):
    model.train()
    total_loss = 0.0
    for X_b, y_b in loader:
        X_b, y_b = X_b.to(DEVICE), y_b.to(DEVICE)
        optimizer.zero_grad()
        loss = criterion(model(X_b, T), y_b)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


def train_epoch_qat(model, loader, optimizer, criterion, T, levels_t):
    """QAT training: quantize weights before each forward pass (STE)."""
    model.train()
    total_loss = 0.0
    for X_b, y_b in loader:
        X_b, y_b = X_b.to(DEVICE), y_b.to(DEVICE)
        optimizer.zero_grad()

        # Apply STE quantization to weights (forward only, grad passes through)
        orig_weights = {}
        for name, param in model.named_parameters():
            if 'weight' in name and param.ndim >= 2:
                orig_weights[name] = param.data.clone()
                w_q = _quantize_tensor(param.data, levels_t)
                # STE: use quantized weights in forward, original in backward
                param.data.copy_(param.data + (w_q - param.data).detach())

        loss = criterion(model(X_b, T), y_b)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(loader)


@torch.no_grad()
def evaluate(model, loader, T):
    model.eval()
    preds, truths = [], []
    for X_b, y_b in loader:
        X_b = X_b.to(DEVICE)
        preds.extend(model(X_b, T).argmax(1).cpu().tolist())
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
    global N_HIDDEN, T_STEPS, EPOCHS, FT_EPOCHS, BATCH_SIZE
    global LR_START, LR_END, N_BITS, SAVE_EVERY, TARGET_ACC

    N_HIDDEN   = args.hidden
    T_STEPS    = args.T
    EPOCHS     = args.epochs
    FT_EPOCHS  = args.ft_epochs
    BATCH_SIZE = args.batch_size
    LR_START   = args.lr
    LR_END     = args.lr_end
    N_BITS     = args.n_bits
    SAVE_EVERY = args.save_every
    TARGET_ACC = args.target_acc

    SEP = "=" * 62
    print(f"\n{SEP}")
    print(f"  Fashion-MNIST SNN — Memristor Weight Quantization")
    print(f"  Device      : {DEVICE}")
    print(f"  Architecture: 784 → {N_HIDDEN} → 10  (T={T_STEPS} steps)")
    print(f"  Epochs      : {EPOCHS}  LR: {LR_START} → {LR_END}")
    print(f"  Batch       : {BATCH_SIZE}   Target acc: {TARGET_ACC:.0%}")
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
    levels_t = torch.from_numpy(levels).to(DEVICE)
    print(f"  Levels: {n_levels}  range [{levels.min():.4g}, {levels.max():.4g}]\n")

    if args.save:
        init_csv(args.save)

    # ── Fashion-MNIST dataset ─────────────────────────────────────────────────
    tf_train = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),       # -> [0, 1]
    ])
    tf_test = transforms.ToTensor()

    train_ds = datasets.FashionMNIST(
        root="./data", train=True,  download=True, transform=tf_train)
    test_ds  = datasets.FashionMNIST(
        root="./data", train=False, download=True, transform=tf_test)

    n_workers = min(4, os.cpu_count() or 1)
    train_loader = DataLoader(train_ds, BATCH_SIZE, shuffle=True,
                              num_workers=n_workers, pin_memory=True)
    test_loader  = DataLoader(test_ds,  BATCH_SIZE, shuffle=False,
                              num_workers=n_workers, pin_memory=True)
    print(f"Dataset: {len(train_ds):,} train / {len(test_ds):,} test\n")

    # ── Model ─────────────────────────────────────────────────────────────────
    model = SpikingMLP(n_hidden=N_HIDDEN).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n_params:,}\n")

    # Exponential LR decay (Paper 2, Eq. 9-10)
    # η_i = η_start * γ^i,  γ = (η_end/η_start)^(1/epochs)
    gamma = (LR_END / LR_START) ** (1.0 / EPOCHS)
    optimizer = optim.Adam(
        model.parameters(), lr=LR_START,
        betas=(0.9, 0.9), eps=1e-8, weight_decay=1e-4)   # Paper 2 betas
    scheduler = optim.lr_scheduler.ExponentialLR(optimizer, gamma=gamma)
    criterion = nn.CrossEntropyLoss()

    # ─────────────────────────────────────────────────────────────────────────
    # Phase 1: SNN training (floating-point)
    # ─────────────────────────────────────────────────────────────────────────
    print("─── Phase 1: SNN Training (floating-point) ──────────────────────")
    best_acc = 0.0
    best_path = "_best_snn_fp.pth"

    for epoch in range(1, EPOCHS + 1):
        loss = train_epoch(model, train_loader, optimizer, criterion, T_STEPS)
        scheduler.step()

        if epoch % SAVE_EVERY == 0 or epoch == EPOCHS:
            acc, kap = evaluate(model, test_loader, T_STEPS)
            lr_now  = scheduler.get_last_lr()[0]
            print(f"  ep {epoch:3d}/{EPOCHS}  loss={loss:.4f}  "
                  f"acc={acc:.4f} ({acc*100:.1f}%)  kappa={kap:.4f}  "
                  f"lr={lr_now:.2e}")
            if args.save:
                append_csv(args.save, "fp_train", epoch, loss,
                           acc, kap, "float32", n_levels)
            if acc > best_acc:
                best_acc = acc
                torch.save(model.state_dict(), best_path)

    print(f"\n  Best floating-point accuracy : {best_acc:.4f} ({best_acc*100:.2f}%)")

    # ─────────────────────────────────────────────────────────────────────────
    # Phase 2: Post-training quantization (Paper 2, Eq. 11-12)
    # ─────────────────────────────────────────────────────────────────────────
    print("\n─── Phase 2: Post-Training Quantization ─────────────────────────")
    model.load_state_dict(torch.load(best_path, weights_only=True))
    model = quantize_model(model, levels)

    acc_q, kap_q = evaluate(model, test_loader, T_STEPS)
    print(f"  Quantized accuracy : {acc_q:.4f} ({acc_q*100:.2f}%)")
    print(f"  Accuracy drop      : {(best_acc - acc_q)*100:.2f}%")
    if args.save:
        append_csv(args.save, "post_quant", EPOCHS, 0.0,
                   acc_q, kap_q, quant_label, n_levels)

    # ─────────────────────────────────────────────────────────────────────────
    # Phase 3: QAT fine-tuning (only if quantized accuracy < target)
    # ─────────────────────────────────────────────────────────────────────────
    acc_final = acc_q
    if FT_EPOCHS > 0 and acc_q < TARGET_ACC:
        print(f"\n─── Phase 3: QAT Fine-tuning ({FT_EPOCHS} epochs) ───────────────────")
        print(f"  (triggered because {acc_q:.4f} < target {TARGET_ACC:.2f})")

        ft_opt   = optim.Adam(
            model.parameters(), lr=LR_START / 10,
            betas=(0.9, 0.9), eps=1e-8, weight_decay=1e-4)
        ft_gamma = (LR_END / (LR_START / 10)) ** (1.0 / FT_EPOCHS)
        ft_sch   = optim.lr_scheduler.ExponentialLR(ft_opt, gamma=ft_gamma)

        best_qat_acc = acc_q
        for ep in range(1, FT_EPOCHS + 1):
            loss = train_epoch_qat(
                model, train_loader, ft_opt, criterion, T_STEPS, levels_t)
            ft_sch.step()

            if ep % SAVE_EVERY == 0 or ep == FT_EPOCHS:
                acc_ft, kap_ft = evaluate(model, test_loader, T_STEPS)
                print(f"  ft ep {ep:3d}/{FT_EPOCHS}  loss={loss:.4f}  "
                      f"acc={acc_ft:.4f} ({acc_ft*100:.1f}%)  kappa={kap_ft:.4f}")
                if args.save:
                    append_csv(args.save, "qat_finetune", ep, loss,
                               acc_ft, kap_ft, quant_label, n_levels)
                if acc_ft > best_qat_acc:
                    best_qat_acc = acc_ft
                    torch.save(model.state_dict(), "_best_snn_qat.pth")

        # Re-quantize after QAT
        if os.path.exists("_best_snn_qat.pth"):
            model.load_state_dict(
                torch.load("_best_snn_qat.pth", weights_only=True))
        model = quantize_model(model, levels)
        acc_final, kap_final = evaluate(model, test_loader, T_STEPS)
        print(f"\n  Final QAT quantized accuracy: {acc_final:.4f} "
              f"({acc_final*100:.2f}%)")
        if args.save:
            append_csv(args.save, "qat_final", FT_EPOCHS, 0.0,
                       acc_final, kap_final, quant_label, n_levels)

    # ─────────────────────────────────────────────────────────────────────────
    # Summary
    # ─────────────────────────────────────────────────────────────────────────
    print(f"\n{SEP}")
    print(f"  SUMMARY")
    print(f"  Floating-point (best) : {best_acc:.4f}  ({best_acc*100:.2f}%)")
    print(f"  After quantization    : {acc_final:.4f}  ({acc_final*100:.2f}%)")
    print(f"  Quantization scheme   : {quant_label}  ({n_levels} levels)")
    if args.memristor:
        print(f"  Memristor data file   : {args.memristor}")
    if args.save:
        print(f"  Results saved to      : {args.save}")
    print(f"  Target achieved?      : {'YES' if acc_final >= TARGET_ACC else 'NO'}")
    print(f"{SEP}\n")

    # Save final quantized model
    torch.save(model.state_dict(), "final_snn_quantized.pth")
    print("Model saved to: final_snn_quantized.pth")


# =============================================================================
# CLI
# =============================================================================

def _parse_args():
    p = argparse.ArgumentParser(
        description="Fashion-MNIST SNN + memristor-aware quantization",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    # Architecture
    p.add_argument("--hidden", type=int, default=800,
                   help="Hidden layer size (default: 800, Paper 2)")
    p.add_argument("--T", type=int, default=16,
                   help="SNN time steps for rate coding (default: 16)")
    p.add_argument("--dropout", type=float, default=0.25)
    p.add_argument("--tau", type=float, default=5.0,
                   help="LIF membrane time constant (default: 5.0)")
    # Memristor
    p.add_argument("--memristor", type=str, default=None, metavar="CSV",
                   help="Path to measured P/D conductance CSV")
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
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--ft_epochs", type=int, default=20,
                   help="QAT fine-tune epochs if quantized acc < target (0 to disable)")
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3,
                   help="Initial LR (default: 1e-3, Paper 2)")
    p.add_argument("--lr_end", type=float, default=1e-6,
                   help="Final LR after exponential decay (default: 1e-6, Paper 2)")
    p.add_argument("--target_acc", type=float, default=0.90,
                   help="QAT fine-tuning triggered if quantized acc < this (default: 0.90)")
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
