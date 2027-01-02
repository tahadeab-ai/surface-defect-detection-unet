# Pixel-mask dataset admission

The regular training entry point never generates missing data or treats a missing
annotation as a clean surface. Supply a dataset that you have permission to use
and independently verify its label provenance before training. The existing
archived results are not reproduced or changed by this contract.

## Supported input layouts

Preferred mirrored layout (the relative parent and stem must match exactly):

```text
data/raw/
  images/class_a/sample.jpg
  images/class_b/sample.png
  masks/class_a/sample.png
  masks/class_b/sample.png
```

Legacy flat layout (same directory, explicit suffix):

```text
data/raw/class_a/sample.jpg
data/raw/class_a/sample_mask.png
```

Each image has exactly one corresponding lossless PNG or BMP mask. Pixel
masks must decode to an unchanged single-channel uint8 array with the same
height and width as the original decoded image, and use either binary 0/1
or 0/255 values throughout; all-zero, full-foreground and mixed foreground/
background binary arrays are valid. Color/alpha masks, 16-bit masks, JPEG
masks, mismatched dimensions, unsupported values, corrupt images, incomplete
pairs and ambiguous image/mask stems are refused. The decoder does not
implicitly threshold a grayscale annotation, resize an incompatible mask,
or fill in a missing annotation.

If either top-level `images/` or `masks/` exists, both must exist and those
roots define the canonical pairing namespace. Only PNG/BMP mask files may
occupy the masks/ tree; keep metadata and other label types outside it.
Unsupported flat names resembling `_mask.*` are also refused, not ignored.
Do not mix canonical and legacy flat layouts in one source tree. When canonical
roots exist, recognizable legacy `_mask.*` or `_mask` names outside `masks/`
(including `images/`) are reserved and rejected, even with unsupported
extensions; ordinary canonical image stems must not use that reserved suffix.
Other non-mask metadata outside the mask root is not a training label. Legacy flat masks require the exact
`_mask` suffix. The raw and processed directory must be separate; split
lists are returned in memory and no raw or processed data are created or
overwritten by admission.

The explicit dataset list constructor preserves caller pair order rather than
independently sorting images and masks. Unlabelled inference mode returns no
ground-truth mask and cannot be used as labelled validation data. Any custom
labelled geometric transform must maintain aligned binary target and finite RGB
tensor dimensions. Unlabelled transform output is not part of this training gate.

## Weak annotations and synthetic fixtures

Pascal VOC bounding-box XML is **weak localization**, not pixel segmentation
ground truth. It is not an automatic training fallback. The standalone
rasterizer requires an explicit existing annotation and valid one-based
inclusive boxes and image dimensions. Exactly one direct size and each
coordinate, exactly one direct bounding box per object, and no misplaced or
duplicate elements are accepted. A valid annotation with zero direct objects
is explicitly empty. Familiar VOC metadata (folder, filename, path, segmented,
source/owner metadata, depth, name, pose, truncated, difficult, and occluded)
is ignored only as single allowed leaf fields in their expected positions;
unknown/embedded structures and attributes are refused. RLE is also a standalone explicit
mask utility with checked ranges and complete run pairs. Any converted
label set must carry its own documented origin and labeling protocol.

Only the explicit `python -m src.train --smoke-test` path generates a
small, deterministic temporary CPU fixture to test shape, binary masks,
and known synthetic metric arithmetic. It never runs model training,
never writes benchmark plots or checkpoints, and its values are not
industrial accuracy evidence. The regular training path fails when
no real pairs are supplied.

## Remaining reproducibility limits

The split currently uses a local seeded per-image permutation and requires
nonempty train/validation/test subsets. This does not prove source-family,
near-duplicate, temporal, or collection-site separation. Dataset/version/
license/group manifests, split hashing, audit of calibrated thresholds,
and actual locked-test benchmark reproduction require a separate phase.
No production QA claims follow from structural admission alone.
