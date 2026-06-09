"""
rollout_gnn_absolute.py
=======================

Rollout only.

This version:
  - loads trained absolute-next-state GNN
  - supports two rollout schedules:

    1. raw:
       Use the original raw KMC sample times and dt.
       This reproduces the original trajectory, but the time schedule is known.

    2. fixed:
       Use constant dt, e.g. 0.01 s.
       This is closer to using the GNN like a simulator.
       It does NOT use future sample dt during rollout.

Important:
  This is still an absolute-target model, not delta.

Examples:
  python rollout_gnn_absolute.py --samples samples_900k_13.pkl --model_dir results_abs --schedule raw

  python rollout_gnn_absolute.py --samples samples_900k_13.pkl --model_dir results_abs --schedule fixed --fixed_dt 0.01 --t_end 93.0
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


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument('--samples', type=str, default='samples_900K.pkl')
    p.add_argument('--model_dir', type=str, default='results_abs')
    p.add_argument('--schedule', type=str, choices=['raw', 'fixed'], default='raw')
    p.add_argument('--fixed_dt', type=float, default=0.01)
    p.add_argument('--t_end', type=float, default=None)
    p.add_argument('--out_dir', type=str, default=None)
    p.add_argument('--plot_bins', type=str, default='SIA1,SIA2,SIA[11-14],V1,V2,V[11-14]')
    return p.parse_args()


def load_pickle(path):
    with open(path, 'rb') as f:
        obj = pickle.load(f)
    if not isinstance(obj, dict):
        raise ValueError('Pickle must be dict with keys: samples, scaler, norm_cols')
    return obj['samples'], obj['scaler'], obj['norm_cols']


def choose_device():
    if torch.cuda.is_available():
        print('CUDA available:', torch.cuda.get_device_name(0))
        print('Capability:', torch.cuda.get_device_capability(0))
        return torch.device('cuda')
    return torch.device('cpu')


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


def inverse_X(X, scaler, norm_cols):
    X_raw = X.copy()
    X_raw[:, norm_cols] = scaler.inverse_transform(X[:, norm_cols])
    return X_raw


def normalize_X(X_raw, scaler, norm_cols):
    X = X_raw.copy()
    X[:, norm_cols] = scaler.transform(X_raw[:, norm_cols])
    return X


def get_raw_truth(samples, scaler, norm_cols):
    times = np.array([s['time'] for s in samples], dtype=float)
    X0 = inverse_X(samples[0]['X'], scaler, norm_cols)
    N = X0.shape[0]

    counts = np.zeros((len(samples), N))
    masses = np.zeros((len(samples), N))
    dpa = np.zeros(len(samples))

    for i, s in enumerate(samples):
        X_raw = inverse_X(s['X'], scaler, norm_cols)
        counts[i] = np.maximum(10 ** X_raw[:, LOG_COUNT_IDX] - 1.0, 0.0)
        masses[i] = np.maximum(10 ** X_raw[:, LOG_MASS_IDX] - 1.0, 0.0)
        dpa[i] = float(np.mean(X_raw[:, DPA_IDX]))

    return times, counts, masses, dpa


def make_raw_schedule(samples):
    times = np.array([s['time'] for s in samples], dtype=float)
    dt = np.zeros_like(times)
    dt[:-1] = np.diff(times)
    dt[-1] = dt[-2] if len(dt) > 1 else 0.0
    return times, dt


def make_fixed_schedule(samples, fixed_dt, t_end):
    raw_times = np.array([s['time'] for s in samples], dtype=float)
    t0 = raw_times[0]
    if t_end is None:
        t_end = raw_times[-1]

    times = np.arange(t0, t_end + 0.5 * fixed_dt, fixed_dt)
    dt = np.full_like(times, fixed_dt, dtype=float)
    return times, dt


def interpolate_truth(raw_times, raw_values, query_times):
    """
    Interpolate ground-truth counts/masses to fixed rollout times.
    Uses log10(value+1) interpolation to avoid negative counts.
    """
    logv = np.log10(raw_values + 1.0)
    out = np.zeros((len(query_times), raw_values.shape[1]))

    for j in range(raw_values.shape[1]):
        out[:, j] = 10 ** np.interp(query_times, raw_times, logv[:, j]) - 1.0

    return np.maximum(out, 0.0)


def interpolate_dpa(raw_times, raw_dpa, query_times):
    return np.interp(query_times, raw_times, raw_dpa)


@torch.no_grad()
def rollout(model, samples, scaler, norm_cols, schedule, fixed_dt, t_end, device):
    """
    Absolute-state autoregressive rollout.

    For schedule='raw':
      Use original sample time and dt.

    For schedule='fixed':
      Use constant dt.
      No future sample dt is used.
      Static node features come from the first sample.
      dpa is interpolated from original data only as a known irradiation clock.
    """
    model.eval()

    bin_labels = samples[0]['labels']
    N = len(bin_labels)

    raw_times, true_counts_raw, true_masses_raw, raw_dpa = get_raw_truth(samples, scaler, norm_cols)

    if schedule == 'raw':
        times, dts = make_raw_schedule(samples)
        true_counts = true_counts_raw
        true_masses = true_masses_raw
        dpa_schedule = raw_dpa
    else:
        times, dts = make_fixed_schedule(samples, fixed_dt, t_end)
        true_counts = interpolate_truth(raw_times, true_counts_raw, times)
        true_masses = interpolate_truth(raw_times, true_masses_raw, times)
        dpa_schedule = interpolate_dpa(raw_times, raw_dpa, times)

    T = len(times)

    pred_counts = np.zeros((T, N))
    pred_masses = np.zeros((T, N))

    # Initial state from first raw sample
    X0_raw = inverse_X(samples[0]['X'], scaler, norm_cols)
    counts = np.maximum(10 ** X0_raw[:, LOG_COUNT_IDX] - 1.0, 0.0)
    masses = np.maximum(10 ** X0_raw[:, LOG_MASS_IDX] - 1.0, 0.0)

    # Use first sample as the static template: species identity, sizes, Em, Eb, mobility, etc.
    X_template_raw = X0_raw.copy()
    edge_index = torch.tensor(samples[0]['edge_index'], dtype=torch.long).to(device)

    eps = 1e-30

    for step in range(T):
        pred_counts[step] = counts
        pred_masses[step] = masses

        if step == T - 1:
            break

        t_now = times[step]
        dt_now = dts[step]

        X_raw = X_template_raw.copy()

        # Update dynamic state
        X_raw[:, LOG_COUNT_IDX] = np.log10(counts + 1.0)
        X_raw[:, LOG_MASS_IDX] = np.log10(masses + 1.0)

        # Update time features.
        # This is where schedule='fixed' differs from schedule='raw'.
        X_raw[:, DPA_IDX] = dpa_schedule[step]
        X_raw[:, LOG_TIME_IDX] = np.log10(max(t_now, eps))
        X_raw[:, LOG_DT_IDX] = np.log10(max(dt_now, eps))

        X = normalize_X(X_raw, scaler, norm_cols)

        x_t = torch.tensor(X, dtype=torch.float).to(device)
        y_hat = model(x_t, edge_index).cpu().numpy()

        # Absolute next state, not delta
        counts = np.maximum(10 ** y_hat[:, 0] - 1.0, 0.0)
        masses = np.maximum(10 ** y_hat[:, 1] - 1.0, 0.0)

    return pred_counts, pred_masses, true_counts, true_masses, times, bin_labels


def safe_name(label):
    return label.replace('[', '').replace(']', '').replace('>', 'gt').replace('-', '_')


def plot_one(label, idx, pred_counts, true_counts, times, out_dir):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.semilogy(times, true_counts[:, idx] + 1e-1, color='#bbbbbb', lw=1.5, label='KMC / interpolated KMC')
    ax.semilogy(times, pred_counts[:, idx] + 1e-1, 'r--', lw=1.8, label='GNN rollout')
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('Count')
    ax.set_title(label)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fname = Path(out_dir) / f'rollout_{safe_name(label)}.png'
    plt.savefig(fname, dpi=150)
    plt.close()
    return fname


def plot_rollout(pred_counts, true_counts, times, bin_labels, plot_bins, out_dir):
    """
    Save plots like old train_gnn.py:

        out_dir/
          SIA/
            exact/   SIA1, SIA2, ...
            bins/    SIA[11-14], ...
          V/
            exact/   V1, V2, ...
            bins/    V[11-14], ...
          rollout_SIA1.png, rollout_V1.png, ... quick-access selected bins
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def subfolder(label):
        if label.startswith('SIA'):
            species = 'SIA'
        elif label.startswith('V'):
            species = 'V'
        else:
            species = 'Other'

        group = 'bins' if '[' in label else 'exact'
        return out_dir / species / group

    # create folders
    for label in bin_labels:
        subfolder(label).mkdir(parents=True, exist_ok=True)

    # plot every bin into subfolders
    counts_per_folder = {}

    print('\nSaving all bin plots:')
    for idx, label in enumerate(bin_labels):
        folder = subfolder(label)
        fname = plot_one(label, idx, pred_counts, true_counts, times, folder)

        key = str(folder)
        counts_per_folder[key] = counts_per_folder.get(key, 0) + 1

    for folder, n in sorted(counts_per_folder.items()):
        print(f'  {folder}  ({n} plots)')

    # quick-access selected plots in top-level out_dir
    requested = [x.strip() for x in plot_bins.split(',') if x.strip()]

    print(f'\nSaving quick-access plots in {out_dir}:')
    for label in requested:
        if label not in bin_labels:
            print(f'  missing: {label}')
            continue

        idx = bin_labels.index(label)
        fname = plot_one(label, idx, pred_counts, true_counts, times, out_dir)
        print(f'  {fname}')


def plot_dt_schedule(times, out_dir):
    dt = np.diff(times)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(dt, lw=1.5)

    ax.set_xlabel('Rollout step')
    ax.set_ylabel('dt [s]')
    ax.set_title(f'dt used during rollout\nmean={dt.mean():.6f}')

    # force sensible y-range
    ax.set_ylim(dt.min()-0.01, dt.max()+0.01)

    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(Path(out_dir) / 'rollout_dt_by_step.png', dpi=150)
    plt.close()


def main():
    args = get_args()

    model_dir = Path(args.model_dir)
    out_dir = Path(args.out_dir) if args.out_dir is not None else model_dir / f'rollout_{args.schedule}'
    out_dir.mkdir(parents=True, exist_ok=True)

    device = choose_device()
    print('Device:', device)

    samples, scaler, norm_cols = load_pickle(args.samples)

    with open(model_dir / 'train_meta.pkl', 'rb') as f:
        meta = pickle.load(f)

    model = SurrogateGNN(
        in_features=meta['n_features'],
        hidden=meta['hidden'],
        n_layers=meta['layers'],
        out=2,
        dropout=meta['dropout'],
    ).to(device)

    model.load_state_dict(torch.load(model_dir / 'best_model.pt', map_location=device))

    print(f'Schedule: {args.schedule}')
    if args.schedule == 'fixed':
        print(f'Fixed dt: {args.fixed_dt:.3e} s')

    pred_counts, pred_masses, true_counts, true_masses, times, bin_labels = rollout(
        model=model,
        samples=samples,
        scaler=scaler,
        norm_cols=norm_cols,
        schedule=args.schedule,
        fixed_dt=args.fixed_dt,
        t_end=args.t_end,
        device=device,
    )

    plot_dt_schedule(times, out_dir)

    plot_rollout(
        pred_counts=pred_counts,
        true_counts=true_counts,
        times=times,
        bin_labels=bin_labels,
        plot_bins=args.plot_bins,
        out_dir=out_dir,
    )

    np.savez(
        out_dir / 'rollout_arrays.npz',
        pred_counts=pred_counts,
        pred_masses=pred_masses,
        true_counts=true_counts,
        true_masses=true_masses,
        times=times,
        bin_labels=np.array(bin_labels),
    )

    print(f'\nSaved rollout arrays: {out_dir / "rollout_arrays.npz"}')
    print('Done.')


if __name__ == '__main__':
    main()
