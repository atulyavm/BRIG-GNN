# BRIG-GNN

BRIG-GNN studies whether lesion-boundary information improves superpixel graph classification of dermoscopic images. The experiment uses U-Net masks, frozen ResNet-18 features, SLIC superpixels, six graph relation types, and Gradient × Input attribution.

## Main findings

Across three training seed schedules on the same five lesion-grouped HAM10000 folds, typed attention led untyped attention by +3.98, +0.12, and +0.25 percentage points in pooled macro-F1 (mean +1.45). Standalone BRIG-GNN trailed ResNet-18 by 12.23 points on average. CNN–GNN trailed CNN–CNN by 1.68 points on average, and both rankings held in all three schedules.

Across the three schedules, the mean typed advantage was −0.18 points against widened untyped attention and +0.87 points against shuffled edge labels. Both paired 95% intervals included zero. The independent effect of boundary labels remains uncertain.

See the [three-seed results](results/three_seed_summary.json) and [reproduction commands](docs/EXECUTION.md#three-seed-study).

## Run the experiments

Use CUDA-enabled PyTorch and matching torchvision. From the repository root, follow the [execution guide](docs/EXECUTION.md) and [dataset links](docs/DATASET_LINKS.md). Aggregate metrics and their interpretation are available under [results](results/README.md). The optional fold-1 inference script expects trained checkpoints in `experiments/demo_checkpoints/`.

[Hugging Face Space](https://huggingface.co/spaces/Atulyaaa/BRIG-GNN-Skin-Cancer-Detection)

Educational research prototype. Clinical performance has not been established.

## Extended controls on the same five folds

Each schedule covers 10,015 held-out images. Values are differences in pooled seven-class macro-F1, in percentage points. Positive values favor the first model. The paired 95% intervals condition on the three fitted schedules and use the same lesion resamples across schedules.

| Comparison | Initial | +1000 | +2000 | Mean | 95% interval |
|---|---:|---:|---:|---:|---:|
| Typed vs untyped before augmentation | +3.98 | +0.12 | +0.25 | +1.45 | +0.30 to +2.62 |
| Typed vs widened untyped | +1.12 | −1.39 | −0.26 | −0.18 | −1.30 to +0.96 |
| Typed vs shuffled labels | +1.65 | −0.81 | +1.77 | +0.87 | −0.15 to +1.93 |
| Full BRIG-GNN vs untyped with identical augmentation and consistency | −0.51 | +1.10 | +2.17 | +0.92 | −0.15 to +1.96 |
| Expert vs predicted mask features in BRIG-GNN | +1.79 | +2.83 | −0.17 | +1.48 | +0.21 to +2.70 |
| Zero vs predicted mask features in BRIG-GNN | +0.47 | −0.47 | −1.95 | −0.65 | −1.75 to +0.46 |

The original typed comparison changes parameter count. Widening the baseline removes the average advantage. The shuffled and fully augmented comparisons remain inconclusive. Expert masks helped on average in this exploratory analysis, with one reversal. This comparison changes node descriptors and edge labels together and requires annotations unavailable in the demo.

### Held-out segmentation at 128 × 128

| Offset | Dice | IoU | Boundary F1 within 2 px | Mean HD95 in px | Undefined HD95 |
|---|---:|---:|---:|---:|---:|
| 0 | 0.8672 | 0.7903 | 0.6418 | 15.93 | 3 |
| 1000 | 0.8754 | 0.8026 | 0.6667 | 14.34 | 7 |
| 2000 | 0.8716 | 0.7959 | 0.6505 | 15.64 | 4 |

The mean across schedules was 65.30% boundary F1 and 15.31 px HD95. Empty contours are excluded only from HD95. See [methods and commands](docs/EXECUTION.md#extended-graph-controls-and-contour-evaluation), [all contrasts](results/controls_summary.json) and [fold-level contour metrics](results/boundary.json).
