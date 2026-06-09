# GNN Surrogate for SCD Cluster Dynamics (Public Version)

Graph Neural Network surrogate for defect cluster concentration evolution in irradiated tungsten, trained on Stochastic Cluster Dynamics (KMC) data.

## Files

| File | Purpose |
|------|---------|
| `PrepareData2.ipynb` | Parse `species.out` → 72-bin graph samples → `.pkl` |
| `train_gnn_absolute.py` | Train GNN or MLP baseline on combined pkl |
| `rollout_gnn_absolute.py` | Autoregressive rollout per temperature run |

## Quick start

```bash
# Train (290K+500K+900K → train, 700K → val)
python train_gnn_absolute.py --samples samples_combined.pkl --train_end 9400 --val_end 18312 --epochs 300 --lr 1e-3 --out_dir results/abs

# Rollout
python rollout_gnn_absolute.py --samples samples_combined.pkl --model_dir results/abs --run_boundaries 0 1825 3850 9400 --run_labels 290K 500K 900K 700K --schedule raw
```

## Requirements

`torch` `torch-geometric` `numpy` `scipy` `scikit-learn` `matplotlib`
