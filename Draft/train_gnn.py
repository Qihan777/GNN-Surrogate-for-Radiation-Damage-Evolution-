"""
train_gnn.py
============
Full pipeline:
  1. Load samples produced by GNN.ipynb (pickle)
  2. Split into train / val / test  (temporal — no shuffle)
  3. Define GNN model (message-passing, node-level regression)
  4. Train loop with early stopping
  5. Autoregressive rollout on test trajectory
  6. Plot reproduced concentration vs KMC ground truth for any bin

Usage
-----
    python train_gnn.py --samples samples_900K.pkl --epochs 200 --lr 1e-3

Requires: torch, torch_geometric, numpy, matplotlib, pickle
"""

import argparse
import math
import pickle
import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import add_self_loops


# ── CLI ────────────────────────────────────────────────────────────────────
def get_args():
    p = argparse.ArgumentParser()
    p.add_argument('--samples',    type=str,   default='samples_900K.pkl')
    p.add_argument('--epochs',     type=int,   default=300)
    p.add_argument('--lr',         type=float, default=1e-3)
    p.add_argument('--batch_size', type=int,   default=32)
    p.add_argument('--hidden',     type=int,   default=64)
    p.add_argument('--layers',     type=int,   default=2)
    p.add_argument('--dropout',    type=float, default=0.1)
    p.add_argument('--patience',   type=int,   default=30)
    p.add_argument('--train_frac', type=float, default=0.90,
                   help='Fraction of samples for training. Use 0.90 for single trajectory.')
    p.add_argument('--val_frac',   type=float, default=0.10,
                   help='Fraction of samples for validation (early stopping only).')
    p.add_argument('--tf_ratio',   type=float, default=0.5,
                   help='Teacher forcing ratio: fraction of steps using ground truth. '
                        '1.0=always ground truth (original), 0.0=always predicted state.')
    p.add_argument('--out_dir',    type=str,   default='results')
    p.add_argument('--plot_bins',  type=str,   default='SIA1,SIA2,SIA[11-14],V1,V2,V[11-14]',
                   help='Comma-separated bin labels to plot in rollout comparison')
    return p.parse_args()


# ── Dataset helpers ────────────────────────────────────────────────────────

def load_samples(path):
    with open(path, 'rb') as f:
        return pickle.load(f)


def split_samples(samples, train_frac=0.7, val_frac=0.15):
    """
    Temporal split — NO shuffle.
    train: first train_frac
    val:   next  val_frac
    test:  remaining (last ~15%)

    Preserves trajectory order so there is no information leakage
    between neighboring timesteps.
    """
    n       = len(samples)
    n_train = int(n * train_frac)
    n_val   = int(n * val_frac)
    train   = samples[:n_train]
    val     = samples[n_train : n_train + n_val]
    test    = samples[n_train + n_val :]
    print(f'Split  train={len(train)}  val={len(val)}  test={len(test)}'
          f'  (total={n})')
    print(f'  train t: {train[0]["time"]:.3e} → {train[-1]["time"]:.3e} s')
    print(f'  val   t: {val[0]["time"]:.3e} → {val[-1]["time"]:.3e} s')
    if len(test) > 0:
        print(f'  test  t: {test[0]["time"]:.3e} → {test[-1]["time"]:.3e} s')
    else:
        print(f'  test  : empty — use a separate run for testing')
    if len(test) < 20:
        print(f'  NOTE: test set small ({len(test)} samples). Use separate run for real evaluation.')
    return train, val, test


def to_pyg(samples, norm_cols, scaler):
    """
    Convert list of sample dicts → list of torch_geometric.data.Data objects.

    Target y is recomputed here as ABSOLUTE log_count_next, log_mass_next
    (not delta) by looking at the NEXT sample's X features.

    This stops rollout error accumulation: model predicts absolute state
    at t+1, not a delta to add to current state.

    Each Data:
        x          : (N, 17)  node features at t (normalised)
        y          : (N, 2)   [log_count_next, log_mass_next]  (un-normalised)
        edge_index : (2, E)   fixed directed edges
    """
    FEATURE_NAMES = [
        'is_SIA', 'is_V', 'is_exact',
        'log_size_lo', 'log_size_hi', 'log_size_center',
        'Em', 'Eb', 'log_diff', 'mobile',
        'log_count', 'log_mass', 'log_mean_size',
        'temperature', 'dpa', 'log_time', 'log_dt',
    ]
    log_count_idx = FEATURE_NAMES.index('log_count')
    log_mass_idx  = FEATURE_NAMES.index('log_mass')

    data_list = []
    for i, s in enumerate(samples[:-1]):
        s_next = samples[i + 1]

        # Un-normalise next sample's X to get raw log_count_next, log_mass_next
        X_next_raw                = s_next['X'].copy()
        X_next_raw[:, norm_cols]  = scaler.inverse_transform(s_next['X'][:, norm_cols])
        log_count_next = X_next_raw[:, log_count_idx]   # (N,)
        log_mass_next  = X_next_raw[:, log_mass_idx]    # (N,)
        y = np.stack([log_count_next, log_mass_next], axis=1)  # (N, 2)

        data_list.append(Data(
            x          = torch.tensor(s['X'], dtype=torch.float),
            y          = torch.tensor(y,      dtype=torch.float),
            edge_index = torch.tensor(s['edge_index'], dtype=torch.long),
        ))
    return data_list


# ── GNN model ──────────────────────────────────────────────────────────────

class EdgeConv(MessagePassing):
    """
    Simple edge-conditioned message passing.

    Message from source j to target i:
        m_ij = MLP( x_i || x_j )
    Aggregation: mean
    Update: x_i' = MLP2( x_i + mean(m_ij) )

    This is a standard GIN/GraphSAGE-style layer.
    Source nodes are mobile species (SIA1, V1).
    Target nodes receive concentration change signals.
    """
    def __init__(self, in_ch, out_ch, dropout=0.1):
        super().__init__(aggr='mean')
        self.msg_mlp = nn.Sequential(
            nn.Linear(in_ch * 2, out_ch),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(out_ch, out_ch),
        )
        self.update_mlp = nn.Sequential(
            nn.Linear(in_ch + out_ch, out_ch),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(out_ch, out_ch),
        )
        self.norm = nn.LayerNorm(out_ch)

    def forward(self, x, edge_index):
        return self.norm(self.propagate(edge_index, x=x))

    def message(self, x_i, x_j):
        # x_i: target node features, x_j: source node features
        return self.msg_mlp(torch.cat([x_i, x_j], dim=-1))

    def update(self, aggr_out, x):
        return self.update_mlp(torch.cat([x, aggr_out], dim=-1))


class SurrogateGNN(nn.Module):
    """
    Node-level regression GNN.

    Architecture:
        input projection → L × EdgeConv layers → skip connection → output head

    Input  : (N, in_features=17)
    Output : (N, 2)  [log_count_next, log_mass_next]  — absolute, not delta
    """
    def __init__(self, in_features=17, hidden=128, n_layers=3, out=2, dropout=0.1):
        super().__init__()

        self.input_proj = nn.Sequential(
            nn.Linear(in_features, hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
        )

        self.convs = nn.ModuleList([
            EdgeConv(hidden, hidden, dropout=dropout) for _ in range(n_layers)
        ])

        # Output head: predicts Δlog_count and Δlog_mass per node
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.SiLU(),
            nn.Linear(hidden // 2, out),
        )

    def forward(self, x, edge_index):
        h = self.input_proj(x)
        for conv in self.convs:
            h = h + conv(h, edge_index)   # residual connection
        return self.head(h)


# ── Loss ───────────────────────────────────────────────────────────────────

def weighted_mse(pred, target):
    """
    MSE weighted to emphasise active bins (large absolute target).
    Targets are absolute log_count_next, log_mass_next.
    Weight by target magnitude so large-count bins matter more than near-zero bins.

    weight = 1 + |target|  (simple but effective)
    """
    w    = 1.0 + target.abs()
    loss = (w * (pred - target) ** 2).mean()
    return loss


# ── Training ───────────────────────────────────────────────────────────────

def train_epoch(model, loader, optimizer, device, tf_ratio=1.0,
                log_count_idx=10, log_mass_idx=11, norm_cols=None, scaler=None):
    """
    Train one epoch with optional teacher forcing.

    tf_ratio=1.0 : always use ground-truth X (original behaviour)
    tf_ratio=0.5 : 50% steps use ground-truth, 50% use previous prediction
    tf_ratio=0.0 : always use predicted state (fully autoregressive training)

    Teacher forcing teaches the model to handle its own imperfect predictions,
    reducing rollout drift.

    NOTE: teacher forcing only applies when batch_size=1 (sequential samples).
    With batch_size>1, graphs are independent so TF has no effect across graphs.
    Within a single graph the input X already contains the current state.
    """
    model.train()
    total_loss = 0.0
    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()

        x = batch.x.clone()

        # Teacher forcing: with probability (1-tf_ratio), corrupt log_count/log_mass
        # in x with noise to simulate prediction error — teaches robustness
        if tf_ratio < 1.0:
            import random
            if random.random() > tf_ratio:
                noise_scale = 0.3 * (1.0 - tf_ratio)
                x[:, log_count_idx] = x[:, log_count_idx] + torch.randn_like(x[:, log_count_idx]) * noise_scale
                x[:, log_mass_idx]  = x[:, log_mass_idx]  + torch.randn_like(x[:, log_mass_idx])  * noise_scale

        pred = model(x, batch.edge_index)
        loss = weighted_mse(pred, batch.y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item() * batch.num_graphs
    return total_loss / len(loader.dataset)


@torch.no_grad()
def eval_epoch(model, loader, device):
    model.eval()
    total_loss = 0.0
    for batch in loader:
        batch = batch.to(device)
        pred  = model(batch.x, batch.edge_index)
        loss  = weighted_mse(pred, batch.y)
        total_loss += loss.item() * batch.num_graphs
    return total_loss / len(loader.dataset)


def train(model, train_data, val_data, args, device):
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True)
    val_loader   = DataLoader(val_data,   batch_size=args.batch_size, shuffle=False)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=10, factor=0.5
    )

    best_val  = float('inf')
    patience  = 0
    history   = {'train': [], 'val': [], 'lr': []}

    print(f'\n{"Epoch":>6}  {"Train":>10}  {"Val":>10}  {"LR":>10}  {"Time":>8}')
    print('-' * 50)

    for epoch in range(1, args.epochs + 1):
        t0         = time.time()
        train_loss = train_epoch(model, train_loader, optimizer, device, tf_ratio=args.tf_ratio)
        val_loss   = eval_epoch(model, val_loader, device)
        scheduler.step(val_loss)
        history['train'].append(train_loss)
        history['val'].append(val_loss)
        history['lr'].append(optimizer.param_groups[0]['lr'])

        lr     = optimizer.param_groups[0]['lr']
        dt     = time.time() - t0
        lr_tag = '  ↓lr' if len(history['lr']) > 1 and lr < history['lr'][-2] else ''
        print(f'{epoch:>6}  {train_loss:>10.5f}  {val_loss:>10.5f}'
              f'  {lr:>10.2e}  {dt:>7.2f}s{lr_tag}')

        if val_loss < best_val:
            best_val = val_loss
            patience = 0
            torch.save(model.state_dict(), Path(args.out_dir) / 'best_model.pt')
        else:
            patience += 1
            if patience >= args.patience:
                print(f'Early stopping at epoch {epoch}.')
                break

    return history


# ── Autoregressive rollout ─────────────────────────────────────────────────

@torch.no_grad()
def rollout(model, rollout_samples, scaler, norm_cols, bin_labels, device):
    """
    Autoregressive rollout over the test trajectory.

    Starting from the first sample (t=0 when called with full trajectory),
    step forward autoregressively.

    At each step:
        1. Build X from current bin_states + current t, dt
        2. Normalise with scaler
        3. model(X, edge_index) → y_hat  (log_count_next, log_mass_next) — ABSOLUTE
        4. Update bin_states:
               count = max(10^y_hat[:,0] - 1, 0)   # direct, no accumulation
               mass  = max(10^y_hat[:,1] - 1, 0)

    Returns
    -------
    pred_counts : np.ndarray (T, N)  predicted count per bin per timestep
    pred_masses : np.ndarray (T, N)  predicted mass per bin per timestep
    true_counts : np.ndarray (T, N)  ground truth count
    true_masses : np.ndarray (T, N)  ground truth mass
    times       : np.ndarray (T,)    time axis [s]
    """
    model.eval()
    N      = len(bin_labels)
    T      = len(rollout_samples)

    pred_counts = np.zeros((T, N))
    pred_masses = np.zeros((T, N))
    true_counts = np.zeros((T, N))
    true_masses = np.zeros((T, N))
    times       = np.array([s['time'] for s in rollout_samples])

    # Ground truth: recover from normalised X
    # X[:,10] = log_count (normalised), X[:,11] = log_mass (normalised)
    # We reconstruct from the raw y accumulation instead — simpler
    # Initialise from first sample — t=0 when called with full trajectory
    s0 = rollout_samples[0]

    # Un-normalise to get raw log_count, log_mass
    # norm_cols contains the indices of scaled features
    # We only need cols 10 (log_count) and 11 (log_mass)
    X0_raw = s0['X'].copy()
    # X in samples is already normalised — we need raw values
    # Recover: raw = scaler.inverse_transform(X[:,norm_cols])
    X0_inv = X0_raw.copy()
    X0_inv[:, norm_cols] = scaler.inverse_transform(X0_raw[:, norm_cols])

    # Current state: count and mass per bin
    # Resolve indices by name — robust to future feature reordering
    FEATURE_NAMES = [
        'is_SIA', 'is_V', 'is_exact',
        'log_size_lo', 'log_size_hi', 'log_size_center',
        'Em', 'Eb', 'log_diff', 'mobile',
        'log_count', 'log_mass', 'log_mean_size',
        'temperature', 'dpa', 'log_time', 'log_dt',
    ]
    log_count_idx = FEATURE_NAMES.index('log_count')   # 10
    log_mass_idx  = FEATURE_NAMES.index('log_mass')    # 11
    counts = np.maximum(10 ** X0_inv[:, log_count_idx] - 1.0, 0.0)
    masses = np.maximum(10 ** X0_inv[:, log_mass_idx]  - 1.0, 0.0)

    edge_index = torch.tensor(s0['edge_index'], dtype=torch.long).to(device)

    for step, s in enumerate(rollout_samples):
        # Store predictions
        pred_counts[step] = counts
        pred_masses[step] = masses

        # Ground truth: reconstruct from raw X
        X_inv = s['X'].copy()
        X_inv[:, norm_cols] = scaler.inverse_transform(s['X'][:, norm_cols])
        true_counts[step]   = np.maximum(10 ** X_inv[:, log_count_idx] - 1.0, 0.0)
        true_masses[step]   = np.maximum(10 ** X_inv[:, log_mass_idx]  - 1.0, 0.0)

        if step == T - 1:
            break

        # Build X for next step: use predicted counts/masses, keep t/dt/Em/Eb from data
        X_roll     = s['X'].copy()
        X_roll_raw = X_roll.copy()
        X_roll_raw[:, norm_cols]         = scaler.inverse_transform(X_roll[:, norm_cols])
        X_roll_raw[:, log_count_idx]     = np.log10(counts + 1.0)
        X_roll_raw[:, log_mass_idx]      = np.log10(masses + 1.0)
        X_roll[:, norm_cols]             = scaler.transform(X_roll_raw[:, norm_cols])

        # Model forward
        x_t    = torch.tensor(X_roll, dtype=torch.float).to(device)
        y_hat  = model(x_t, edge_index).cpu().numpy()   # (N, 2)

        # Update state — y_hat is absolute log_count_next, log_mass_next
        counts = np.maximum(10 ** y_hat[:, 0] - 1.0, 0.0)
        masses = np.maximum(10 ** y_hat[:, 1] - 1.0, 0.0)

    return pred_counts, pred_masses, true_counts, true_masses, times


# ── Plotting ───────────────────────────────────────────────────────────────

def _safe_name(label):
    return label.replace('[','').replace(']','').replace('>','gt').replace('-','_')


def _plot_one_bin(bl, idx, pred_counts, true_counts, times, folder):
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.semilogy(times, true_counts[:, idx] + 1e-1,
                color='#bbbbbb', lw=1.5, label='KMC')

    ax.semilogy(times, pred_counts[:, idx] + 1e-1,
                'r--', lw=1.8, label='GNN rollout')

    ax.set_xlabel('Time [s]', fontsize=13)
    ax.set_ylabel('Count', fontsize=13)
    ax.set_title(f'{bl}  —  GNN rollout vs KMC', fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fname = Path(folder) / f'rollout_{_safe_name(bl)}.png'
    plt.savefig(fname, dpi=150)
    plt.close()
    return fname

def plot_rollout(pred_counts, true_counts, times, bin_labels, plot_bins, out_dir):
    """
    Plot ALL bins into subfolders:
        results/SIA/exact/   SIA1..SIA10
        results/SIA/bins/    SIA[11-14]..SIA[>10000]
        results/V/exact/     V1..V10
        results/V/bins/      V[11-14]..V[>10000]
    Quick-access copies of --plot_bins go to results/ top level.
    """
    def subfolder(label):
        t = 'SIA' if label.startswith('SIA') else 'V'
        s = 'exact' if '[' not in label else 'bins'
        return Path(out_dir) / t / s

    for label in bin_labels:
        subfolder(label).mkdir(parents=True, exist_ok=True)
    Path(out_dir).mkdir(exist_ok=True)

    # Plot every bin into subfolders
    counts_per_folder = {}
    for idx, bl in enumerate(bin_labels):
        folder = subfolder(bl)
        _plot_one_bin(bl, idx, pred_counts, true_counts, times, folder)
        key = str(folder)
        counts_per_folder[key] = counts_per_folder.get(key, 0) + 1

    print('  All bins:')
    for folder, n in sorted(counts_per_folder.items()):
        print(f'    {folder}  ({n} plots)')

    # Quick-access top-level copies
    requested = [b.strip() for b in plot_bins.split(',')]
    print(f'  Quick-access ({out_dir}):')
    for bl in requested:
        if bl not in bin_labels:
            print(f'    Warning: "{bl}" not found')
            continue
        idx = bin_labels.index(bl)
        fname = _plot_one_bin(bl, idx, pred_counts, true_counts,
                              times, Path(out_dir))
        print(f'    {fname}')


def plot_training_curve(history, out_dir):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.semilogy(history['train'], label='train')
    ax.semilogy(history['val'],   label='val')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss (weighted MSE)')
    ax.set_title('Training curve')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(Path(out_dir) / 'training_curve.png', dpi=150)
    plt.close()


# ── Main ───────────────────────────────────────────────────────────────────

def main():
    args   = get_args()
    # Check CUDA capability — RTX 5070 is sm_120, requires PyTorch with CUDA 12.8+
    # If capability > 9.0, fall back to CPU to avoid kernel image error
    if torch.cuda.is_available():
        cap = torch.cuda.get_device_capability(0)
        if cap[0] > 9 or (cap[0] == 9 and cap[1] > 0):
            print(f'WARNING: GPU capability {cap[0]}.{cap[1]} not supported by this PyTorch.')
            print('Falling back to CPU. To use GPU, reinstall PyTorch:')
            print('  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128')
            print('  pip install torch-geometric')
            device = torch.device('cpu')
        else:
            device = torch.device('cuda')
    else:
        device = torch.device('cpu')
    Path(args.out_dir).mkdir(exist_ok=True)
    print(f'Device: {device}')

    # ── 1. Load samples ──────────────────────────────────────────────────
    print(f'\nLoading {args.samples}...')
    samples = load_samples(args.samples)
    # samples is a list of dicts from normalize_gnn_samples()
    # Each dict has: X (normalised), y, edge_index, labels, time, dt, dpa
    # We also need the scaler and norm_cols — save them alongside samples
    # Expected pickle format: {'samples': [...], 'scaler': scaler, 'norm_cols': [...]}
    if isinstance(samples, dict):
        scaler    = samples['scaler']
        norm_cols = samples['norm_cols']
        samples   = samples['samples']
    else:
        raise ValueError('Pickle must be dict with keys: samples, scaler, norm_cols')

    bin_labels = samples[0]['labels']
    N_NODES    = len(bin_labels)
    N_FEATURES = samples[0]['X'].shape[1]
    print(f'Samples: {len(samples)}  N_NODES: {N_NODES}  N_FEATURES: {N_FEATURES}')
    print(f'All bin labels:')
    sia_bins = [l for l in bin_labels if 'SIA' in l]
    v_bins   = [l for l in bin_labels if l.startswith('V')]
    print(f'  SIA: {sia_bins}')
    print(f'  V  : {v_bins}')

    # ── 2. Split ─────────────────────────────────────────────────────────
    train_s, val_s, test_s = split_samples(samples, args.train_frac, args.val_frac)

    train_data = to_pyg(train_s, norm_cols, scaler)
    val_data   = to_pyg(val_s,   norm_cols, scaler)
    test_data  = to_pyg(test_s,  norm_cols, scaler)

    # ── 3. Build model ───────────────────────────────────────────────────
    model = SurrogateGNN(
        in_features = N_FEATURES,
        hidden      = args.hidden,
        n_layers    = args.layers,
        out         = 2,
        dropout     = args.dropout,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'\nModel: {n_params:,} trainable parameters')
    print(model)

    # ── 4. Train ─────────────────────────────────────────────────────────
    print(f'\nTraining for up to {args.epochs} epochs (patience={args.patience})...')
    history = train(model, train_data, val_data, args, device)
    plot_training_curve(history, args.out_dir)

    # Load best checkpoint
    model.load_state_dict(torch.load(Path(args.out_dir) / 'best_model.pt',
                                     map_location=device))

    # ── 5. Test loss ─────────────────────────────────────────────────────
    if len(test_data) > 0:
        test_loader = DataLoader(test_data, batch_size=args.batch_size, shuffle=False)
        test_loss   = eval_epoch(model, test_loader, device)
        print(f'\nTest loss (weighted MSE): {test_loss:.5f}')
    else:
        print('\nNo test samples — skipping test loss.')

    # ── 6. Autoregressive rollout ──────────────────────────────────────
    # Always roll out on the FULL trajectory from t=0.
    # This is the fairest visual comparison: GNN vs KMC over the whole run.
    # Train samples are included — we are not doing held-out test evaluation
    # here, we are checking how well the surrogate reproduces the trajectory.
    print(f'\nRunning autoregressive rollout on full trajectory ({len(samples)} steps from t=0)...')
    pred_counts, pred_masses, true_counts, true_masses, times = rollout(
        model, samples, scaler, norm_cols, bin_labels, device
    )

    # ── 7. Plot selected bins ─────────────────────────────────────────
    print(f'\nPlotting bins: {args.plot_bins}')
    plot_rollout(pred_counts, true_counts, times, bin_labels,
                 args.plot_bins, args.out_dir)

    # Save rollout arrays for further analysis
    np.savez(Path(args.out_dir) / 'rollout.npz',
             pred_counts=pred_counts,
             pred_masses=pred_masses,
             true_counts=true_counts,
             true_masses=true_masses,
             times=times,
             bin_labels=np.array(bin_labels))
    print(f'\nRollout arrays saved to {args.out_dir}/rollout.npz')
    print('Done.')


if __name__ == '__main__':
    main()
