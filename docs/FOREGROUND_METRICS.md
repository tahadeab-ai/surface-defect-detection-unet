# Foreground pixel evaluation contract

New training runs use `pixel_micro_v1_strict_gt_0.5_zero_undefined`.
Training and validation accumulate integer confusion counts over the pixels
actually observed, then calculate ratios once:

| Ground truth / prediction | Background | Defect |
| --- | ---: | ---: |
| Background | TN | FP |
| Defect | FN | TP |

- IoU = TP / (TP + FP + FN)
- Dice = 2 TP / (2 TP + FP + FN)
- Precision = TP / (TP + FP)
- Recall = TP / (TP + FN)

An undefined denominator is reported as **0**, not a perfect foreground
score. A correctly background-only collection has TN > 0 and all four
foreground scores equal to 0; this does not mean background classification
failed. No observed pixels raises an error rather than producing an
evaluation score or checkpoint candidate. Ratios have no epsilon smoothing.
Nonfinite logits, nonbinary targets and mismatched domains are rejected.

The comparison remains strict `sigmoid(logits) > 0.5`, using the logits'
existing sigmoid dtype. A logit of exactly 0 is background. These are raw
network-resolution pixel metrics. Inference uses a non-strict threshold
after resizing and additional morphology and contour processing; results
are not interchangeable. No inference behavior changes here.

For fixed predictions, micro scores are batch-partition and order invariant,
including a smaller final batch. These are not image-macro or mean-batch
scores. Training predictions come from the batches actually processed, not
a fixed model snapshot; optimizer steps, sampling and dropped batches may
change the observed collection. Loss remains an arithmetic mean of batch
losses and is not claimed to be partition invariant.

Training and validation return tuple order and arity are unchanged, but
foreground metrics now use the global micro definition. Validation Dice
still controls best checkpoint selection and configured ReduceLROnPlateau,
now using the new aggregation. Future `training_history.json` and saved
checkpoints record `foreground_metric_version` alongside existing keys.
The legacy `compute_batch_metrics` helper retains previous smoothed behavior
for compatibility and explicit smoke checks, not new epoch selection.

Existing reports, checkpoints, README tables, figures and notebooks are not
recalculated or modified. Historical values cannot retrospectively be
interpreted as this new contract. Synthetic CPU masks do not establish model
accuracy, inference quality or production acceptance.
