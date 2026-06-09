# GNN Surrogate — Multi-Temperature SCD

Predicts defect cluster concentrations (72 bins) autoregressively from KMC data across multiple temperatures.

## What's new vs single-temperature version

- **Multi-temperature data**: 290K + 500K + 900K + 700K combined into `samples_combined.pkl` with one unified scaler
- **700K as validation**: sits in the middle of the temperature range — model interpolates rather than extrapolates (using 900K as val caused val loss to explode from 0.2 → 130)
- **No-edge baseline**: `--no_edges` flag trains a pure per-node MLP for ablation comparison

## Run boundaries

```
290K: 0      – 1825
500K: 1825   – 3850
900K: 3850   – 9400
700K: 9400   – 18312   ← validation (unseen temperature)
```

## Commands

**Prepare data** — run `PrepareData2.ipynb` → `samples_combined.pkl`

**Train:**
```bash
python train_gnn_absolute.py --samples samples_combined.pkl --train_end 9400 --val_end 18312 --epochs 300 --lr 1e-3 --out_dir results/abs
python train_gnn_absolute.py --samples samples_combined.pkl --train_end 9400 --val_end 18312 --epochs 300 --lr 1e-3 --no_edges --out_dir results/abs_noedge
```

**Rollout:**
```bash
python rollout_gnn_absolute.py --samples samples_combined.pkl --model_dir results/abs --run_boundaries 0 1825 3850 9400 --run_labels 290K 500K 900K 700K --schedule raw
python rollout_gnn_absolute.py --samples samples_combined.pkl --model_dir results/abs --run_boundaries 0 1825 3850 9400 --run_labels 290K 500K 900K 700K --schedule fixed
```

## Output structure

```
results/
  abs/             best_model.pt  train_meta.pkl  training_curve.png
    rollout_raw/   290K/  500K/  900K/  700K/
    rollout_fixed/ 290K/  500K/  900K/  700K/
  abs_noedge/      (same structure)
```

Each temperature subfolder contains `SIA/exact/`, `SIA/bins/`, `V/exact/`, `V/bins/`, quick-access plots, and `rollout_arrays.npz`.

## Results

| Model | Best val loss |
|-------|--------------|
| GNN (edges) | 0.136 |
| MLP (no edges) | 0.180 |
