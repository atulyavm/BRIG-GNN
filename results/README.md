# Results and evidence

| Held-out HAM10000 comparison | Result |
|---|---|
| Typed minus untyped graph attention | +3.98 points macro-F1, paired 95% CI +2.03 to +5.94 |
| CNN–GNN minus ResNet-18 | +1.34 points, paired 95% CI +0.14 to +2.51 |
| CNN–GNN minus CNN–CNN | −2.10 points, paired 95% CI −3.72 to −0.62 |
| Fold segmenters | Mean Dice 0.867 and IoU 0.790 |

**Pooled macro-F1** was 50.77% for standalone BRIG-GNN, 63.71% for ResNet-18, 65.05% for CNN–GNN, and 67.15% for CNN–CNN. The typed-ablation result applies within the graph pipeline. The ensemble result favors the tested image-only blend. Background augmentation accounted for most of the measured reduction in prediction drift under the specified synthetic perturbation.

The `Figures` folder contains the evidence plots and saved held-out visual outputs from the paper. The attribution displays characterize the model response. The HTML or PNG interface capture, if present, is a separate demonstration artifact. The JSON files preserve the saved model metrics and paired contrasts. Use the accompanying CSVs to inspect per-image predictions and the sanitized fold manifests to check the split.
