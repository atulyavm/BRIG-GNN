# Results and evidence

| Initial schedule on HAM10000 | Result |
|---|---|
| Typed minus untyped graph attention | +3.98 points macro-F1, paired 95% CI +2.03 to +5.94 |
| CNN–GNN minus ResNet-18 | +1.34 points, paired 95% CI +0.14 to +2.51 |
| CNN–GNN minus CNN–CNN | −2.10 points, paired 95% CI −3.72 to −0.62 |
| Fold segmenters | Mean Dice 0.867 and IoU 0.790 |

**Pooled macro-F1** was 50.77% for standalone BRIG-GNN, 63.71% for ResNet-18, 65.05% for CNN–GNN, and 67.15% for CNN–CNN. The typed-ablation result applies within the graph pipeline. The ensemble result favors the tested image-only blend. Background augmentation accounted for most of the measured reduction in prediction drift under the specified synthetic perturbation.


## Evidence for the four research questions

The initial schedule uses seeds 42 through 46. The repeats add 1000 and 2000 to those seeds. All schedules use the same five lesion-grouped folds.

- **RQ1, edge labels.** [Class-wise scores](summary/summary.json) include precision, recall and F1 for all seven classes. [Matched controls](controls_summary.json) show a mean difference of +0.92 macro-F1 points for the full model versus its untyped counterpart, with a paired 95% interval of −0.15 to +1.96 points. The independent benefit of edge labels remains uncertain.
- **RQ2, stability and attribution.** Initial prediction drift fell from 0.0459 to 0.0100 bits with background augmentation and to 0.0095 with consistency training. [Attribution results](review_statistics.json) give deletion and insertion AUC differences of −0.088 and +0.060 relative to random ordering. [Contour evaluation](boundary.json) gives mean boundary F1 of 65.30% within two pixels and mean HD95 of 15.31 pixels.
- **RQ3, melanoma.** At the 90% validation sensitivity target, BRIG-GNN detected six fewer melanomas and generated 386 more false positives than ResNet-18 on HAM10000. On [PH2](external/ph2_metrics.json), the graph detected 35 of 40 melanomas and misclassified 70 of 160 nevi. ResNet-18 detected 34 and misclassified 30.
- **RQ4, fusion.** Initial weights are in the [CNN–GNN](fusion/summary.json) and [CNN–CNN](cnn_control/summary.json) files. The [three-schedule summary](three_seed_summary.json) contains the repeat weights. CNN–GNN averaged 1.68 macro-F1 points below CNN–CNN. At the initial 90% target CNN–GNN produced 243 more false positives than CNN–CNN.

## Reproduction and demo

Follow the [execution guide](../docs/EXECUTION.md). The course archive includes fold manifests, prediction records, figures and fold-1 demo checkpoints. The public repository provides code and aggregate results. The hosted demo uses a separate checkpoint. Its single-image scores can differ from the local demo and should not be interpreted as cross-validation results.
