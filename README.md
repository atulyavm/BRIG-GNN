# BRIG-GNN

BRIG-GNN studies whether lesion-boundary information improves superpixel graph classification of dermoscopic images. The experiment uses U-Net masks, frozen ResNet-18 features, SLIC superpixels, six graph relation types, and Gradient × Input attribution.

## Main findings

Across three training seed schedules on the same five lesion-grouped HAM10000 folds, typed attention led untyped attention by +3.98, +0.12, and +0.25 percentage points in pooled macro-F1 (mean +1.45). Standalone BRIG-GNN trailed ResNet-18 by 12.23 points on average. CNN–GNN trailed CNN–CNN by 1.68 points on average, and both rankings held in all three schedules.

The parameter-matched and shuffled-label controls from the original schedule had paired intervals that included zero. The independent effect of boundary labels remains uncertain.

See the [three-seed results](results/three_seed_summary.json) and [reproduction commands](docs/EXECUTION.md#three-seed-study).

## Run the experiments

Use CUDA-enabled PyTorch and matching torchvision. From the repository root, follow the [execution guide](docs/EXECUTION.md) and [dataset links](docs/DATASET_LINKS.md). Aggregate metrics and their interpretation are available under [results](results/README.md). The optional fold-1 inference script expects trained checkpoints in `experiments/demo_checkpoints/`.

[Hugging Face Space](https://huggingface.co/spaces/Atulyaaa/BRIG-GNN-Skin-Cancer-Detection)

Educational research prototype. Clinical performance has not been established.
