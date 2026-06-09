"""
train_gnn_absolute.py
=====================

Train only. No rollout here.

This version:
  - uses all raw samples from pickle
  - does NOT use delta targets
  - predicts absolute next-step [log_count_next, log_mass_next]
  - saves model checkpoint + training metadata

Run:
  python train_gnn_absolute.py --samples samples_900k_13.pkl --epochs 300 --lr 1e-3
"""

import argparse
import pickle
import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import MessagePassing


FEATURE_NAMES = [
    'is_SIA', 'is_V', 'is_exact',
    'log_size_lo', 'log_size_hi', 'log_size_center',
    'Em', 'Eb', 'log_diff', 'mobile',
    'log_count', 'log_mass', 'log_mean_size',
    'temperature', 'dpa', 'log_time', 'log_dt',
]

LOG_COUNT_IDX = FEATURE_NAMES.index('log_count')
LOG_MASS_IDX  = FEATURE_NAMES.index('log_mass')
DPA_IDX       = FEATURE_NAMES.index('dpa')
LOG_TIME_IDX  = FEATURE_NAMES.index('log_time')
LOG_DT_IDX    = FEATURE_NAMES.index('log_dt')


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument('--samples', type=str, default='samples_900K.pkl')
    p.add_argument('--epochs', type=int, default=300)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--hidden', type=int, default=64)
    p.add_argument('--layers', type=int, default=2)
    p.add_argument('--dropout', type=float, default=0.1)
    p.add_argument('--patience', type=int, default=30)
    p.add_argument('--train_frac', type=float, default=0.90)
    p.add_argument('--val_frac', type=float, default=0.10)
    p.add_argument('--out_dir', type=str, default='results_abs')
    return p.parse_args()


def load_pickle(path):
    with open(path, 'rb') as f:
        obj = pickle.load(f)
    if not isinstance(obj, dict):
        raise ValueError('Pickle must be dict with keys: samples, scaler, norm_cols')
    return obj['samples'], obj['scaler'], obj['norm_cols']


def choose_device():
    # Do NOT manually reject compute capability 12.0.
    # If torch.cuda.is_available() is True, try CUDA.
    if torch.cuda.is_available():
        print('CUDA available:', torch.cuda.get_device_name(0))
        print('Capability:', torch.cuda.get_device_capability(0))
        return torch.device('cuda')
    return torch.device('cpu')


def split_samples(samples, train_frac, val_frac):
    n = len(samples)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)

    train = samples[:n_train]
    val = samples[n_train:n_train+n_val]
    test = samples[n_train+n_val:]

    print(f'Split train={len(train)} val={len(val)} test={len(test)} total={n}')
    print(f'  train t: {train[0]["time"]:.3e} -> {train[-1]["time"]:.3e} s')
    if len(val):
        print(f'  val   t: {val[0]["time"]:.3e} -> {val[-1]["time"]:.3e} s')
    if len(test):
        print(f'  test  t: {test[0]["time"]:.3e} -> {test[-1]["time"]:.3e} s')
    return train, val, test


def to_pyg(samples, norm_cols, scaler):
    """
    Target is absolute next state:
      y[:,0] = log_count_next
      y[:,1] = log_mass_next

    No delta target.
    """
    data_list = []

    for i, s in enumerate(samples[:-1]):
        s_next = samples[i + 1]

        X_next_raw = s_next['X'].copy()
        X_next_raw[:, norm_cols] = scaler.inverse_transform(s_next['X'][:, norm_cols])

        y = np.stack([
            X_next_raw[:, LOG_COUNT_IDX],
            X_next_raw[:, LOG_MASS_IDX],
        ], axis=1)

        data_list.append(Data(
            x=torch.tensor(s['X'], dtype=torch.float),
            y=torch.tensor(y, dtype=torch.float),
            edge_index=torch.tensor(s['edge_index'], dtype=torch.long),
        ))

    return data_list


class EdgeConv(MessagePassing):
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
        return self.msg_mlp(torch.cat([x_i, x_j], dim=-1))

    def update(self, aggr_out, x):
        return self.update_mlp(torch.cat([x, aggr_out], dim=-1))


class SurrogateGNN(nn.Module):
    def __init__(self, in_features=17, hidden=64, n_layers=2, out=2, dropout=0.1):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(in_features, hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.convs = nn.ModuleList([
            EdgeConv(hidden, hidden, dropout=dropout) for _ in range(n_layers)
        ])
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.SiLU(),
            nn.Linear(hidden // 2, out),
        )

    def forward(self, x, edge_index):
        h = self.input_proj(x)
        for conv in self.convs:
            h = h + conv(h, edge_index)
        return self.head(h)


def weighted_mse(pred, target):
    w = 1.0 + target.abs()
    return (w * (pred - target) ** 2).mean()


def train_epoch(model, loader, optimizer, device):
    model.train()
    total = 0.0

    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        pred = model(batch.x, batch.edge_index)
        loss = weighted_mse(pred, batch.y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total += loss.item() * batch.num_graphs

    return total / len(loader.dataset)


@torch.no_grad()
def eval_epoch(model, loader, device):
    model.eval()
    total = 0.0

    for batch in loader:
        batch = batch.to(device)
        pred = model(batch.x, batch.edge_index)
        loss = weighted_mse(pred, batch.y)
        total += loss.item() * batch.num_graphs

    return total / len(loader.dataset)


def plot_training_curve(history, out_dir):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.semilogy(history['train'], label='train')
    ax.semilogy(history['val'], label='val')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Weighted MSE')
    ax.set_title('Training curve')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(Path(out_dir) / 'training_curve.png', dpi=150)
    plt.close()


def plot_dt_diagnostic(samples, out_dir):
    times = np.array([s['time'] for s in samples], dtype=float)
    dt = np.array([s.get('dt', 0.0) for s in samples], dtype=float)

    if np.all(dt == 0):
        dt = np.zeros_like(times)
        dt[1:] = np.diff(times)
        if len(dt) > 1:
            dt[0] = dt[1]

    mask = (times > 0) & (dt > 0)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.loglog(times[mask], dt[mask], lw=1.5)
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('dt [s]')
    ax.set_title('Raw sample dt schedule')
    ax.grid(True, which='both', alpha=0.3)
    plt.tight_layout()
    plt.savefig(Path(out_dir) / 'dt_vs_time_training_data.png', dpi=150)
    plt.close()

    print('Raw dt diagnostic:')
    print(f'  time range: {times.min():.3e} -> {times.max():.3e} s')
    print(f'  dt range:   {dt[dt>0].min():.3e} -> {dt.max():.3e} s')
    if len(dt) > 1000:
        print(f'  early mean dt: {dt[1:500].mean():.3e} s')
        print(f'  late mean dt:  {dt[-500:].mean():.3e} s')


def main():
    args = get_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = choose_device()
    print('Device:', device)

    print(f'\nLoading {args.samples}...')
    samples, scaler, norm_cols = load_pickle(args.samples)

    bin_labels = samples[0]['labels']
    n_features = samples[0]['X'].shape[1]
    print(f'Samples: {len(samples)}  nodes: {len(bin_labels)}  features: {n_features}')

    plot_dt_diagnostic(samples, out_dir)

    train_s, val_s, test_s = split_samples(samples, args.train_frac, args.val_frac)

    train_data = to_pyg(train_s, norm_cols, scaler)
    val_data = to_pyg(val_s, norm_cols, scaler)

    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=args.batch_size, shuffle=False)

    model = SurrogateGNN(
        in_features=n_features,
        hidden=args.hidden,
        n_layers=args.layers,
        out=2,
        dropout=args.dropout,
    ).to(device)

    print(model)
    print(f'Trainable params: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}')

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)

    best_val = float('inf')
    bad = 0
    history = {'train': [], 'val': [], 'lr': []}

    print(f'\n{"Epoch":>6} {"Train":>12} {"Val":>12} {"LR":>10} {"Time":>8}')
    print('-' * 55)

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr = train_epoch(model, train_loader, optimizer, device)
        va = eval_epoch(model, val_loader, device)
        scheduler.step(va)

        history['train'].append(tr)
        history['val'].append(va)
        history['lr'].append(optimizer.param_groups[0]['lr'])

        print(f'{epoch:6d} {tr:12.5f} {va:12.5f} {optimizer.param_groups[0]["lr"]:10.2e} {time.time()-t0:7.2f}s')

        if va < best_val:
            best_val = va
            bad = 0
            torch.save(model.state_dict(), out_dir / 'best_model.pt')
        else:
            bad += 1
            if bad >= args.patience:
                print(f'Early stopping at epoch {epoch}')
                break

    plot_training_curve(history, out_dir)

    meta = {
        'samples_path': args.samples,
        'n_features': n_features,
        'hidden': args.hidden,
        'layers': args.layers,
        'dropout': args.dropout,
        'bin_labels': bin_labels,
        'feature_names': FEATURE_NAMES,
        'target_type': 'absolute_next_log_count_log_mass_not_delta',
    }

    with open(out_dir / 'train_meta.pkl', 'wb') as f:
        pickle.dump(meta, f)

    print(f'\nSaved:')
    print(f'  {out_dir / "best_model.pt"}')
    print(f'  {out_dir / "train_meta.pkl"}')
    print('Done.')


if __name__ == '__main__':
    main()
