# Reproduce the BRIG-GNN experiments

1. Open a terminal in `experiments`. Set up a Python environment with CUDA-enabled PyTorch and matching torchvision. Run `python -m pip install -r requirements.txt`.
2. Download the HAM10000 archive, binary lesion masks, and optional PH2 archive from `docs/DATASET_LINKS.md`. Place them in this directory's `data` folder as `ham10000.zip`, `masks.zip`, and `ph2.zip`.
3. Run the commands below in order. Torchvision downloads its pretrained ResNet weights on first use. The training path requires a CUDA GPU and sufficient storage for data and fold checkpoints.

```text
python prepare_folds.py
python precache.py
python -u run_folds.py --mask-controls
python -u summarize.py
python -u run_fusion.py
python -u run_cnn_control.py
python -u external_ph2.py
```

Final reports appear under `runs/summary`, `runs/fusion`, `runs/cnn_control`, and `runs/external`. Aggregate outputs are under `results`. The grouped folds and threshold selection are documented in the paper. `external_ph2.py` is optional for the primary HAM10000 experiments.
