# Defense experiment results

Generated from saved artifacts. Pending means no result was available; it is not a zero score. Existing aggregate results remain in reports/metrics.json.

| Run | Status | Rank-1 | Rank-5 | Macro-F1 | ROC AUC | EER |
| --- | --- | --- | --- | --- | --- | --- |
| mobilefacenet | Pending | - | - | - | - | - |
| resnet18 | Pending | - | - | - | - | - |
| no_margin_warmup | Pending | - | - | - | - | - |

## Comparison qualifications

ResNet18 uses ImageNet initialization and full fine-tuning with ArcFace. It is a transfer-learning baseline, not a pure backbone-only ablation. Both backbones use the same aligned 112 x 112 inputs and pixel normalization.

A margin-warmup ablation requires identical settings except margin_warmup_steps. Compare final recognition metrics; first-epoch training losses use different objectives.

## Research conclusions

Do not claim improvement from pending experiments. A comparison requires matched images, partitions, gallery selection, and a documented training budget. Report multiple seeds separately; do not treat correlated query images as independent.

No new result proves that a cohort was untouched by development. Establish that procedurally before running the final evaluation. Tracking and end-to-end video performance remain outside this report.
