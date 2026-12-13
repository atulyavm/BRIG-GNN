# BRIG-GNN

BRIG-GNN studies whether lesion-boundary information improves superpixel graph classification of dermoscopic images. The experiment uses U-Net masks, frozen ResNet-18 features, SLIC superpixels, six graph relation types, and Gradient × Input attribution.

## Main findings

On five lesion-grouped HAM10000 folds, typed attention improved pooled macro-F1 by 3.98 percentage points over untyped attention (paired 95% CI +2.03 to +5.94). Pooled macro-F1 was 63.71% for ResNet-18, 65.05% for CNN–GNN and 67.15% for the matched CNN–CNN ensemble.

## Run the experiments

Use CUDA-enabled PyTorch and matching torchvision. From the repository root, follow the [execution guide](docs/EXECUTION.md) and [dataset links](docs/DATASET_LINKS.md). Aggregate metrics and their interpretation are available under [results](results/README.md). The optional fold-1 inference script expects trained checkpoints in `experiments/demo_checkpoints/`.

[Hugging Face Space](https://huggingface.co/spaces/Atulyaaa/BRIG-GNN-Skin-Cancer-Detection)

Educational research prototype. Clinical performance has not been established.
