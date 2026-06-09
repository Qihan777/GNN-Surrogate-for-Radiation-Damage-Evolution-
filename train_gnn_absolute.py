"""
train_gnn_absolute.py
=====================
Train GNN on samples_combined.pkl.

The combined pkl contains samples from multiple temperature runs
(290K, 500K, 700K, 900K) concatenated in order, already normalised
with one unified scaler.

Split strategy — by run boundary, NOT by random shuffle:
  --train_end  : sample index where training ends (exclusive)
  --val_end    : sample index where validation ends (exclusive)
  Everything from val_end onwards is ignored (no test split here —
  test rollout is done separately in rollout_gnn_absolute.py).

Example: 4 runs of ~5549 samples each → 22196 total
  290K: 0     – 5549
  500K: 5549  – 11098
  700K: 11098 – 16647
  900K: 16647 – 22196

Train on 290+500+700, validate on 900:
  --train_end 16647 --val_end 22196

Run:
  python train_gnn_absolute.py --samples samples_combined.pkl --train_end 16647 --val_end 22196 --epochs 300 --lr 1e-3

No-edge baseline (pure per-node MLP, no message passing):
  python train_gnn_absolute.py --samples samples_combined.pkl --train_end 16647 --val_end 22196 --epochs 300 --lr 1e-3 --no_edges --out_dir results_abs_noedge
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


# ── Args ───────────────────────────────────────────────────────────────────

def get_args():
    p = argparse.ArgumentParser()
    p.add_argument('--samples',    type=str,   required=True,
                   help='Combined pkl, e.g. samples_combined.pkl')
    p.add_argument('--train_end',  type=int,   required=True,
                   help='Index where training set ends (exclusive). '
                        'E.g. for 290+500+700 runs of 5549 each: 16647')
    p.add_argument('--val_end',    type=int,   default=None,
                   help='Index where validation set ends (exclusive). '
                        'Default: end of file. E.g. 22196 for all 4 runs.')
    p.add_argument('--epochs',     type=int,   default=300)
    p.add_argument('--lr',         type=float, default=1e-3)
    p.add_argument('--batch_size', type=int,   default=32)
    p.add_argument('--hidden',     type=int,   default=64)
    p.add_argument('--layers',     type=int,   default=2)
    p.add_argument('--dropout',    type=float, default=0.1)
    p.add_argument('--patience',   type=int,   default=30)
    p.add_argument('--out_dir',    type=str,   default='results/abs')
    p.add_argument('--no_edges',   action='store_true',
                   help='Disable all message passing (pure per-node MLP baseline)')
    return p.parse_args()


# ── I/O ────────────────────────────────────────────────────────────────────

def load_pickle(path):
    with open(path, 'rb') as f:
        obj = pickle.load(f)
    if not isinstance(obj, dict):
        raise ValueError('Pickle must be dict with keys: samples, scaler, norm_cols')
    return obj['samples'], obj['scaler'], obj['norm_cols']


def choose_device():
    if torch.cuda.is_available():
        cap = torch.cuda.get_device_capability(0)
        print(f'GPU: {torch.cuda.get_device_name(0)}  capability {cap[0]}.{cap[1]}')
        return torch.device('cuda')
    return torch.device('cpu')


# ── Data ───────────────────────────────────────────────────────────────────

def split_samples(samples, train_end, val_end):
    n       = len(samples)
    val_end = val_end if val_end is not None else n
    train_s = samples[:train_end]
    val_s   = samples[train_end:val_end]
    print(f'Total: {n}  train: {len(train_s)}  val: {len(val_s)}')
    print(f'  train t: {train_s[0]["time"]:.3e} → {train_s[-1]["time"]:.3e} s')
    print(f'  val   t: {val_s[0]["time"]:.3e} → {val_s[-1]["time"]:.3e} s')
    # Show temperature ranges
    T_idx = FEATURE_NAMES.index('temperature')
    def get_T(s):
        from sklearn.preprocessing import StandardScaler
        # temperature is a scaled feature — just show raw from first node
        return s['X'][0, T_idx]
    print(f'  train T (normalised): {get_T(train_s[0]):.3f} → {get_T(train_s[-1]):.3f}')
    print(f'  val   T (normalised): {get_T(val_s[0]):.3f} → {get_T(val_s[-1]):.3f}')
    return train_s, val_s


def to_pyg(samples, norm_cols, scaler):
    """
    Target: absolute next state
      y[:,0] = log_count_next  (raw, un-normalised)
      y[:,1] = log_mass_next
    """
    data_list = []
    for i, s in enumerate(samples[:-1]):
        s_next     = samples[i + 1]
        X_next_raw = s_next['X'].copy()
        X_next_raw[:, norm_cols] = scaler.inverse_transform(s_next['X'][:, norm_cols])
        y = np.stack([
            X_next_raw[:, LOG_COUNT_IDX],
            X_next_raw[:, LOG_MASS_IDX],
        ], axis=1).astype(np.float32)
        data_list.append(Data(
            x          = torch.tensor(s['X'],          dtype=torch.float),
            y          = torch.tensor(y,               dtype=torch.float),
            edge_index = torch.tensor(s['edge_index'], dtype=torch.long),
        ))
    return data_list


# ── Model ──────────────────────────────────────────────────────────────────

class EdgeConv(MessagePassing):
    def __init__(self, in_ch, out_ch, dropout=0.1):
        super().__init__(aggr='mean')
        self.msg_mlp = nn.Sequential(
            nn.Linear(in_ch * 2, out_ch), nn.SiLU(),
            nn.Dropout(dropout), nn.Linear(out_ch, out_ch),
        )
        self.update_mlp = nn.Sequential(
            nn.Linear(in_ch + out_ch, out_ch), nn.SiLU(),
            nn.Dropout(dropout), nn.Linear(out_ch, out_ch),
        )
        self.norm = nn.LayerNorm(out_ch)

    def forward(self, x, edge_index):
        return self.norm(self.propagate(edge_index, x=x))

    def message(self, x_i, x_j):
        return self.msg_mlp(torch.cat([x_i, x_j], dim=-1))

    def update(self, aggr_out, x):
        return self.update_mlp(torch.cat([x, aggr_out], dim=-1))


class SurrogateGNN(nn.Module):
    def __init__(self, in_features=17, hidden=64, n_layers=2, out=2, dropout=0.1,
                 no_edges=False):
        super().__init__()
        self.no_edges = no_edges
        self.input_proj = nn.Sequential(
            nn.Linear(in_features, hidden), nn.SiLU(), nn.Dropout(dropout),
        )
        self.convs = nn.ModuleList([
            EdgeConv(hidden, hidden, dropout=dropout) for _ in range(n_layers)
        ]) if not no_edges else nn.ModuleList([])
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden // 2), nn.SiLU(),
            nn.Linear(hidden // 2, out),
        )

    def forward(self, x, edge_index):
        h = self.input_proj(x)
        for conv in self.convs:          # empty loop when no_edges=True
            h = h + conv(h, edge_index)
        return self.head(h)


# ── Loss / train / eval ────────────────────────────────────────────────────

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
        pred  = model(batch.x, batch.edge_index)
        loss  = weighted_mse(pred, batch.y)
        total += loss.item() * batch.num_graphs
    return total / len(loader.dataset)


def plot_training_curve(history, out_dir):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.semilogy(history['train'], label='train')
    ax.semilogy(history['val'],   label='val')
    ax.set_xlabel('Epoch'); ax.set_ylabel('Weighted MSE')
    ax.set_title('Training curve'); ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(Path(out_dir) / 'training_curve.png', dpi=150)
    plt.close()


# ── Main ───────────────────────────────────────────────────────────────────

def main():
    args    = get_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device  = choose_device()
    print('Device:', device)

    print(f'\nLoading {args.samples}...')
    samples, scaler, norm_cols = load_pickle(args.samples)
    bin_labels = samples[0]['labels']
    n_features = samples[0]['X'].shape[1]
    print(f'Total samples: {len(samples)}  bins: {len(bin_labels)}  features: {n_features}')

    train_s, val_s = split_samples(samples, args.train_end, args.val_end)

    train_data   = to_pyg(train_s, norm_cols, scaler)
    val_data     = to_pyg(val_s,   norm_cols, scaler)
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True)
    val_loader   = DataLoader(val_data,   batch_size=args.batch_size, shuffle=False)

    model = SurrogateGNN(
        in_features=n_features, hidden=args.hidden,
        n_layers=args.layers, out=2, dropout=args.dropout,
        no_edges=args.no_edges,
    ).to(device)
    print(f'Params: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}')
    if args.no_edges:
        print('  *** no_edges mode: message passing disabled (pure MLP) ***')

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)

    best_val = float('inf'); bad = 0
    history  = {'train': [], 'val': [], 'lr': []}

    print(f'\n{"Epoch":>6} {"Train":>12} {"Val":>12} {"LR":>10} {"Time":>8}')
    print('-' * 55)

    for epoch in range(1, args.epochs + 1):
        t0  = time.time()
        tr  = train_epoch(model, train_loader, optimizer, device)
        va  = eval_epoch(model,  val_loader,   device)
        scheduler.step(va)
        history['train'].append(tr)
        history['val'].append(va)
        lr  = optimizer.param_groups[0]['lr']
        history['lr'].append(lr)
        tag = '  ↓lr' if len(history['lr']) > 1 and lr < history['lr'][-2] else ''
        print(f'{epoch:6d} {tr:12.5f} {va:12.5f} {lr:10.2e} {time.time()-t0:7.2f}s{tag}')

        if va < best_val:
            best_val = va; bad = 0
            torch.save(model.state_dict(), out_dir / 'best_model.pt')
        else:
            bad += 1
            if bad >= args.patience:
                print(f'Early stopping at epoch {epoch}')
                break

    plot_training_curve(history, out_dir)

    meta = {
        'samples_path' : args.samples,
        'train_end'    : args.train_end,
        'val_end'      : args.val_end,
        'n_features'   : n_features,
        'hidden'       : args.hidden,
        'layers'       : args.layers,
        'dropout'      : args.dropout,
        'no_edges'     : args.no_edges,
        'bin_labels'   : bin_labels,
        'feature_names': FEATURE_NAMES,
        'norm_cols'    : norm_cols,
        'scaler'       : scaler,
        'target_type'  : 'absolute_next_log_count_log_mass',
    }
    with open(out_dir / 'train_meta.pkl', 'wb') as f:
        pickle.dump(meta, f)

    print(f'\nSaved: {out_dir}/best_model.pt')
    print(f'Saved: {out_dir}/train_meta.pkl')
    print(f'Best val loss: {best_val:.5f}')


if __name__ == '__main__':
    main()
