"""
rollout_gnn_absolute.py
=======================
Rollout for GNN trained on samples_combined.pkl.

Loads the unified scaler from train_meta.pkl.
Accepts samples_combined.pkl directly — extracts each temperature
run by index boundary, rolls out from the first snapshot of each run.

Split indices must match what was used in training:
  --run_boundaries  space-separated start indices of each run
                    e.g. 0 5549 11098 16647  for four runs of ~5549

Each run gets its own output subfolder named by temperature (K).

Schedules:
  raw   : use original KMC sample times and dt
  fixed : use constant dt (no future sample info used)

Run:
  python rollout_gnn_absolute.py --samples samples_combined.pkl --model_dir results_abs --run_boundaries 0 5549 11098 16647 --run_labels 290K 500K 700K 900K --schedule raw
"""

import argparse
import pickle
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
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


# ── Args ───────────────────────────────────────────────────────────────────

def get_args():
    p = argparse.ArgumentParser()
    p.add_argument('--samples',        type=str,   required=True,
                   help='samples_combined.pkl')
    p.add_argument('--model_dir',      type=str,   default='results/abs')
    p.add_argument('--run_boundaries', nargs='+',  type=int, required=True,
                   help='Start index of each run, e.g. 0 5549 11098 16647')
    p.add_argument('--run_labels',     nargs='+',  type=str, default=None,
                   help='Label for each run, e.g. 290K 500K 700K 900K')
    p.add_argument('--schedule',       type=str,   choices=['raw','fixed'], default='raw')
    p.add_argument('--fixed_dt',       type=float, default=0.01)
    p.add_argument('--t_end',          type=float, default=None)
    p.add_argument('--out_dir',        type=str,   default=None)
    p.add_argument('--plot_bins',      type=str,
                   default='SIA1,SIA2,SIA[11-14],V1,V2,V[11-14]')
    return p.parse_args()


# ── Device ─────────────────────────────────────────────────────────────────

def choose_device():
    if torch.cuda.is_available():
        cap = torch.cuda.get_device_capability(0)
        print(f'GPU: {torch.cuda.get_device_name(0)}  capability {cap[0]}.{cap[1]}')
        return torch.device('cuda')
    return torch.device('cpu')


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
        for conv in self.convs:
            h = h + conv(h, edge_index)
        return self.head(h)


# ── X helpers ──────────────────────────────────────────────────────────────

def inverse_X(X, scaler, norm_cols):
    Xr = X.copy()
    Xr[:, norm_cols] = scaler.inverse_transform(X[:, norm_cols])
    return Xr

def normalize_X(X_raw, scaler, norm_cols):
    X = X_raw.copy()
    X[:, norm_cols] = scaler.transform(X_raw[:, norm_cols])
    return X


# ── Schedules ──────────────────────────────────────────────────────────────

def make_raw_schedule(samples):
    times   = np.array([s['time'] for s in samples], dtype=float)
    dt      = np.zeros_like(times)
    dt[:-1] = np.diff(times)
    dt[-1]  = dt[-2] if len(dt) > 1 else 0.0
    return times, dt

def make_fixed_schedule(samples, fixed_dt, t_end):
    raw_times = np.array([s['time'] for s in samples], dtype=float)
    t0   = raw_times[0]
    tend = t_end if t_end is not None else raw_times[-1]
    times = np.arange(t0, tend + 0.5 * fixed_dt, fixed_dt)
    return times, np.full_like(times, fixed_dt)

def interpolate_truth(raw_times, raw_values, query_times):
    logv = np.log10(raw_values + 1.0)
    out  = np.zeros((len(query_times), raw_values.shape[1]))
    for j in range(raw_values.shape[1]):
        out[:, j] = 10 ** np.interp(query_times, raw_times, logv[:, j]) - 1.0
    return np.maximum(out, 0.0)

def interpolate_dpa(raw_times, raw_dpa, query_times):
    return np.interp(query_times, raw_times, raw_dpa)


# ── Ground truth ───────────────────────────────────────────────────────────

def get_raw_truth(samples, scaler, norm_cols):
    times  = np.array([s['time'] for s in samples], dtype=float)
    N      = samples[0]['X'].shape[0]
    counts = np.zeros((len(samples), N))
    masses = np.zeros((len(samples), N))
    dpa    = np.zeros(len(samples))
    for i, s in enumerate(samples):
        Xr        = inverse_X(s['X'], scaler, norm_cols)
        counts[i] = np.maximum(10 ** Xr[:, LOG_COUNT_IDX] - 1.0, 0.0)
        masses[i] = np.maximum(10 ** Xr[:, LOG_MASS_IDX]  - 1.0, 0.0)
        dpa[i]    = float(np.mean(Xr[:, DPA_IDX]))
    return times, counts, masses, dpa


# ── Rollout ────────────────────────────────────────────────────────────────

@torch.no_grad()
def rollout(model, samples, scaler, norm_cols, schedule, fixed_dt, t_end, device):
    model.eval()
    eps = 1e-30
    N   = samples[0]['X'].shape[0]

    raw_times, true_counts_raw, true_masses_raw, raw_dpa = \
        get_raw_truth(samples, scaler, norm_cols)

    if schedule == 'raw':
        times, dts   = make_raw_schedule(samples)
        true_counts  = true_counts_raw
        true_masses  = true_masses_raw
        dpa_schedule = raw_dpa
    else:
        times, dts   = make_fixed_schedule(samples, fixed_dt, t_end)
        true_counts  = interpolate_truth(raw_times, true_counts_raw, times)
        true_masses  = interpolate_truth(raw_times, true_masses_raw, times)
        dpa_schedule = interpolate_dpa(raw_times, raw_dpa, times)

    T           = len(times)
    pred_counts = np.zeros((T, N))
    pred_masses = np.zeros((T, N))

    X0_raw     = inverse_X(samples[0]['X'], scaler, norm_cols)
    counts     = np.maximum(10 ** X0_raw[:, LOG_COUNT_IDX] - 1.0, 0.0)
    masses     = np.maximum(10 ** X0_raw[:, LOG_MASS_IDX]  - 1.0, 0.0)
    X_template = X0_raw.copy()
    edge_index = torch.tensor(samples[0]['edge_index'], dtype=torch.long).to(device)

    for step in range(T):
        pred_counts[step] = counts
        pred_masses[step] = masses
        if step == T - 1:
            break

        Xr = X_template.copy()
        Xr[:, LOG_COUNT_IDX] = np.log10(counts + 1.0)
        Xr[:, LOG_MASS_IDX]  = np.log10(masses + 1.0)
        Xr[:, DPA_IDX]       = dpa_schedule[step]
        Xr[:, LOG_TIME_IDX]  = np.log10(max(times[step], eps))
        Xr[:, LOG_DT_IDX]    = np.log10(max(dts[step],   eps))

        X     = normalize_X(Xr, scaler, norm_cols)
        x_t   = torch.tensor(X, dtype=torch.float).to(device)
        y_hat = model(x_t, edge_index).cpu().numpy()

        # Clamp predictions before exponentiation to prevent overflow.
        # log_count and log_mass should not exceed ~8 (count=1e8) in practice.
        y_hat_c = np.clip(y_hat, -10.0, 8.0)
        counts = np.maximum(10 ** y_hat_c[:, 0] - 1.0, 0.0)
        masses = np.maximum(10 ** y_hat_c[:, 1] - 1.0, 0.0)

    return pred_counts, pred_masses, true_counts, true_masses, times


# ── Plotting ───────────────────────────────────────────────────────────────

def safe_name(label):
    return (label.replace('[','').replace(']','')
                 .replace('>','gt').replace('-','_'))

def plot_one(label, idx, pred_counts, true_counts, times, folder):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.semilogy(times, true_counts[:, idx] + 1e-1,
                'k-',  lw=2.0, label='KMC (smoothed)')
    ax.semilogy(times, pred_counts[:, idx] + 1e-1,
                'r--', lw=1.8, label='GNN rollout')
    ax.set_xlabel('Time [s]'); ax.set_ylabel('Count')
    ax.set_title(label); ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fname = Path(folder) / f'rollout_{safe_name(label)}.png'
    plt.savefig(fname, dpi=150)
    plt.close()
    return fname

def save_plots(pred_counts, true_counts, times, bin_labels, plot_bins, run_dir):
    run_dir = Path(run_dir)

    def subfolder(lbl):
        sp = 'SIA' if lbl.startswith('SIA') else 'V'
        gr = 'bins' if '[' in lbl else 'exact'
        return run_dir / sp / gr

    for lbl in bin_labels:
        subfolder(lbl).mkdir(parents=True, exist_ok=True)

    counts_per_folder = {}
    for idx, lbl in enumerate(bin_labels):
        folder = subfolder(lbl)
        plot_one(lbl, idx, pred_counts, true_counts, times, folder)
        k = str(folder)
        counts_per_folder[k] = counts_per_folder.get(k, 0) + 1

    print('  All bins saved:')
    for folder, n in sorted(counts_per_folder.items()):
        print(f'    {folder}  ({n} plots)')

    requested = [x.strip() for x in plot_bins.split(',') if x.strip()]
    print(f'  Quick-access ({run_dir}):')
    for lbl in requested:
        if lbl not in bin_labels:
            print(f'    warning: "{lbl}" not in bin_labels')
            continue
        idx   = bin_labels.index(lbl)
        fname = plot_one(lbl, idx, pred_counts, true_counts, times, run_dir)
        print(f'    {fname}')


# ── Main ───────────────────────────────────────────────────────────────────

def main():
    args      = get_args()
    model_dir = Path(args.model_dir)
    device    = choose_device()
    print('Device:', device)

    # Load model + unified scaler from training
    print(f'\nLoading model from {model_dir}...')
    with open(model_dir / 'train_meta.pkl', 'rb') as f:
        meta = pickle.load(f)

    scaler     = meta['scaler']
    norm_cols  = meta['norm_cols']
    bin_labels = meta['bin_labels']

    model = SurrogateGNN(
        in_features = meta['n_features'],
        hidden      = meta['hidden'],
        n_layers    = meta['layers'],
        out         = 2,
        dropout     = meta['dropout'],
        no_edges    = meta.get('no_edges', False),   # backward-compatible
    ).to(device)
    if meta.get('no_edges', False):
        print('  *** no_edges mode: message passing disabled (pure MLP) ***')
    model.load_state_dict(torch.load(model_dir / 'best_model.pt', map_location=device))
    model.eval()

    # Load combined pkl
    print(f'\nLoading {args.samples}...')
    with open(args.samples, 'rb') as f:
        obj = pickle.load(f)
    all_samples = obj['samples']
    print(f'Total samples: {len(all_samples)}')

    # Build run slices from boundaries
    boundaries = args.run_boundaries + [len(all_samples)]
    labels     = args.run_labels if args.run_labels else \
                 [f'run{i}' for i in range(len(args.run_boundaries))]

    out_base = Path(args.out_dir) if args.out_dir else \
               model_dir / f'rollout_{args.schedule}'
    out_base.mkdir(parents=True, exist_ok=True)

    for i, label in enumerate(labels):
        start = boundaries[i]
        end   = boundaries[i + 1]
        run_samples = all_samples[start:end]

        print(f'\n{"="*55}')
        print(f'Run: {label}  samples[{start}:{end}]  '
              f't={run_samples[0]["time"]:.2e}→{run_samples[-1]["time"]:.2e} s')

        pred_counts, pred_masses, true_counts, true_masses, times = rollout(
            model     = model,
            samples   = run_samples,
            scaler    = scaler,
            norm_cols = norm_cols,
            schedule  = args.schedule,
            fixed_dt  = args.fixed_dt,
            t_end     = args.t_end,
            device    = device,
        )

        run_dir = out_base / label
        run_dir.mkdir(parents=True, exist_ok=True)

        save_plots(pred_counts, true_counts, times,
                   bin_labels, args.plot_bins, run_dir)

        np.savez(
            run_dir / 'rollout_arrays.npz',
            pred_counts = pred_counts,
            pred_masses = pred_masses,
            true_counts = true_counts,
            true_masses = true_masses,
            times       = times,
            bin_labels  = np.array(bin_labels),
        )
        print(f'  Arrays: {run_dir / "rollout_arrays.npz"}')

    print('\nDone.')


if __name__ == '__main__':
    main()
