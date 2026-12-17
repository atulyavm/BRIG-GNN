# Reproduce the BRIG-GNN experiments

1. Open a terminal in `experiments`. Create a Python environment. The reported runs used Python 3.14.2, PyTorch 2.10.0+cu128 and torchvision 0.25.0+cu128. Install compatible [PyTorch and torchvision](https://pytorch.org/get-started/locally/) for your hardware, then run `python -m pip install -r requirements.txt`. CUDA is required for full training. The single-image demo can use CPU builds.
2. Follow the [dataset guide](DATASET_LINKS.md) to prepare `data/ham10000.zip` and `data/masks.zip`. Prepare `data/ph2.zip` only for the optional PH2 benchmark. The original split Dataverse downloads need to be assembled as described in the guide.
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

Final reports appear under `runs/summary`, `runs/fusion`, `runs/cnn_control`, and `runs/external`. Aggregate reference metrics are available in the repository `results` directory. The grouped folds and threshold selection are documented in the paper. `external_ph2.py` is optional for the primary HAM10000 experiments.

## Reviewer analyses

After the primary runs reproduce the five folds, run `python -u run_reviewer_controls.py` from `experiments` to fit the widened, shuffled-relation and mask-source controls. Run `python reviewer_statistics.py` to recompute held-out intervals and generate aggregate fold records. `reviewer_supplement.py` takes the statistics JSON and an output PDF path. The public repository includes aggregate records.

## Three-seed study

Run the original fold commands first. Then use the same manifests to retrain both additional schedules from the experiments directory.

```text
python -u run_folds.py --seed-offset 1000 --output-root runs/three_seed/offset1000 --save-validation --graph-models gat typed typed_inv --image-models resnet18 efficientnet_b0
python -u run_folds.py --seed-offset 2000 --output-root runs/three_seed/offset2000 --save-validation --graph-models gat typed typed_inv --image-models resnet18 efficientnet_b0
python summarize_three_seeds.py
```

The summary validates fold assignments, computes fusion weights from inner-validation probabilities, and scores the saved outer predictions. Each seed offset uses a separate checkpoint folder.

## Extended graph controls and contour evaluation

After the original controls and both repeat schedules above, run the following from the experiments directory using the same data cache.

```text
python run_reviewer_controls.py --offset 1000
python run_reviewer_controls.py --offset 2000
python summarize_controls.py
python boundary_metrics.py
```

Each repeat fits eight models per fold. These include the augmented typed model without consistency training, widened attention, shuffled edge types, three untyped models with augmentation and consistency, and two typed models with alternative mask features. The initial schedule reuses its original augmented and mask models. Keep the offset folders separate. The trainer skips finished model JSON files. Use fresh output folders when changing the protocol.

The expert and zero-mask variants retrain graph heads. They retain the same superpixels, appearance features and background interventions protected by predicted masks within a fold and schedule. Zeroing mask features assigns all edges the context type. The shuffled model uses a fixed permutation seed per fold. Training uses natural logarithms for JS loss and evaluation uses base two for JS drift.

The controls summary checks fold assignments, unique test coverage, labels and probabilities. Macro-F1 is computed on pooled out-of-fold predictions. The same 1,000 bootstrap draws resample intact lesion groups within each fold across all schedules. The reported intervals describe the average paired difference conditional on the fitted models. They do not estimate uncertainty across future training seeds. Comparisons are exploratory with no multiplicity correction.

Boundary evaluation uses one held-out prediction per image per schedule at 128 by 128 pixels. We subtract a 3 by 3 square erosion with zero padding to get the inner contour. Boundary F1 uses the harmonic mean of bidirectional contour match fractions within two pixels (Euclidean). HD95 is the larger of the two directional 95th percentiles of nearest contour distances in pixels. Both metrics are averaged over images. A single empty contour gets F1 zero, two empty contours get F1 one, and HD95 is undefined for either case. The counts are included in the output. These are image-space distances with no physical calibration.

Outputs are runs/controls_summary.json and runs/boundary.json. Only aggregate files are published.
