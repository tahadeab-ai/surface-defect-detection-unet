"""Dataset Module for Industrial Surface Defect Semantic Segmentation.

Handles paired image and mask loading, CLAHE preprocessing for industrial lighting
normalization, synchronized spatial Albumentations transforms, deterministic rasterization
for RLE/XML bounding boxes, and dataset splitting.
"""

from __future__ import annotations

import logging
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

try:
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
    HAS_ALBUMENTATIONS = True
except ImportError:
    HAS_ALBUMENTATIONS = False

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def rasterize_rle_mask(rle_string: str, height: int, width: int) -> np.ndarray:
    """Rasterize Run-Length Encoded (RLE) string into a binary 2D numpy mask.

    Args:
        rle_string: Pairs of start pixel (1-indexed) and run length separated by space.
        height: Target image height in pixels.
        width: Target image width in pixels.

    Returns:
        np.ndarray: Binary mask array of shape (height, width), uint8 (0 or 1).
    """
    if height <= 0 or width <= 0 or not isinstance(rle_string, str):
        raise ValueError("RLE requires positive dimensions and an explicit string.")
    size = height * width
    mask = np.zeros(size, dtype=np.uint8)
    fields = rle_string.split()
    if len(fields) % 2:
        raise ValueError("RLE requires complete start/length pairs.")
    previous_end = 0
    for i in range(0, len(fields), 2):
        try:
            start, length = int(fields[i]), int(fields[i + 1])
        except ValueError as exc:
            raise ValueError("RLE coordinates must be integers.") from exc
        end = start - 1 + length
        if start < 1 or length < 1 or start - 1 < previous_end or end > size:
            raise ValueError("RLE run is invalid, overlapping, or out of bounds.")
        mask[start - 1:end] = 1
        previous_end = end
    return mask.reshape((height, width), order="F")


def rasterize_bbox_xml(xml_path: str, height: int, width: int) -> np.ndarray:
    """Rasterize explicit weak Pascal VOC boxes (one-based inclusive coordinates).

    This utility is not pixel ground truth and is never an automatic training fallback.
    An explicit valid annotation with no objects represents an empty box mask.
    """
    if height <= 0 or width <= 0:
        raise ValueError("Annotation dimensions must be positive.")
    root = ET.parse(xml_path).getroot()
    if root.tag != "annotation":
        raise ValueError("Malformed VOC annotation.")

    def children(node, required, optional=(), repeated=()):
        # Container grammar is explicit; ignored metadata cannot conceal
        # nested objects, bounding boxes, coordinates, or duplicate fields.
        if node.attrib or (node.text or "").strip():
            raise ValueError("Unsupported VOC container structure.")
        allowed = set(required) | set(optional) | set(repeated)
        groups = {tag: [] for tag in allowed}
        for child in node:
            if child.tag not in allowed or (child.tail or "").strip():
                raise ValueError("Unsupported or misplaced VOC annotation element.")
            groups[child.tag].append(child)
        if any(len(groups[tag]) != 1 for tag in required) or any(len(groups[tag]) > 1 for tag in optional):
            raise ValueError("Missing or duplicate VOC annotation field.")
        return groups

    def leaf(node):
        if node.attrib or len(node):
            raise ValueError("Unsupported nested VOC annotation field.")
        return node.text or ""

    def metadata(groups, tags):
        for tag in tags:
            for node in groups[tag]:
                leaf(node)

    root_metadata = ("folder", "filename", "path", "segmented")
    fields = children(root, ("size",), root_metadata + ("source", "owner"), ("object",))
    metadata(fields, root_metadata)
    for tag, allowed in (
        ("source", ("database", "annotation", "image", "flickrid")),
        ("owner", ("flickrid", "name")),
    ):
        for node in fields[tag]:
            metadata(children(node, (), allowed), allowed)

    dimensions = children(fields["size"][0], ("width", "height"), ("depth",))
    metadata(dimensions, ("depth",))
    try:
        if int(leaf(dimensions["width"][0])) != width or int(leaf(dimensions["height"][0])) != height:
            raise ValueError("VOC annotation dimensions do not match the image.")
    except ValueError as exc:
        raise ValueError("Invalid or mismatched VOC annotation dimensions.") from exc
    mask = np.zeros((height, width), dtype=np.uint8)
    object_metadata = ("name", "pose", "truncated", "difficult", "occluded")
    coordinates = ("xmin", "ymin", "xmax", "ymax")
    for obj in fields["object"]:
        obj_fields = children(obj, ("bndbox",), object_metadata)
        metadata(obj_fields, object_metadata)
        box_fields = children(obj_fields["bndbox"][0], coordinates)
        try:
            xmin, ymin, xmax, ymax = (int(leaf(box_fields[key][0])) for key in coordinates)
        except ValueError as exc:
            raise ValueError("VOC bounding box coordinates must be integers.") from exc
        if not (1 <= xmin <= xmax <= width and 1 <= ymin <= ymax <= height):
            raise ValueError("VOC bounding box is invalid or out of bounds.")
        mask[ymin - 1:ymax, xmin - 1:xmax] = 1
    return mask


_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
_MASK_EXTENSIONS = {".png", ".bmp"}


def _read_rgb(path: str) -> np.ndarray:
    image = cv2.imread(path, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None or image.ndim != 3 or image.shape[2] != 3 or not image.size:
        raise ValueError(f"Unreadable surface image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _read_pixel_mask(path: str, height: int, width: int) -> np.ndarray:
    if Path(path).suffix.lower() not in _MASK_EXTENSIONS:
        raise ValueError("Training requires a lossless pixel mask, not weak bounding-box labels.")
    suffix = Path(path).suffix.lower()
    with open(path, "rb") as source:
        header = source.read(8)
    if (suffix == ".png" and header != b"\x89PNG\r\n\x1a\n") or (suffix == ".bmp" and header[:2] != b"BM"):
        raise ValueError(f"Mask file signature does not match its lossless format: {path}")
    raw = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if raw is None or raw.dtype != np.uint8 or raw.ndim != 2 or raw.shape != (height, width):
        raise ValueError(f"Unreadable or incompatible single-channel uint8 mask: {path}")
    values = set(np.unique(raw).tolist())
    if not (values <= {0, 1} or values <= {0, 255}):
        raise ValueError(f"Mask must use exactly one binary encoding (0/1 or 0/255): {path}")
    return (raw != 0).astype(np.uint8)


def _pair_identity(image: Path, mask: Path) -> bool:
    # Legacy flat convention: matching suffix in the same directory.
    if image.parent == mask.parent:
        return mask.stem == image.stem + "_mask"
    # Canonical convention: mirrored relative parent and stem under sibling
    # images/ and masks/ directories. This distinguishes repeated class stems.
    for image_root in image.parents:
        if image_root.name != "images":
            continue
        mask_root = image_root.with_name("masks")
        if mask_root in mask.parents:
            return image.relative_to(image_root).with_suffix("") == mask.relative_to(mask_root).with_suffix("")
    return False


def get_training_transforms(image_size: Tuple[int, int] = (256, 256)) -> Any:
    """Construct Albumentations augmentation pipeline for training with CLAHE and spatial transforms.

    Args:
        image_size: Target (height, width) tuple.

    Returns:
        Albumentations Compose transform.
    """
    if not HAS_ALBUMENTATIONS:
        raise ImportError("albumentations is required for transforms. Run: pip install albumentations")

    return A.Compose([
        A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=1.0),
        A.Resize(height=image_size[0], width=image_size[1], interpolation=cv2.INTER_LINEAR),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.ShiftScaleRotate(
            shift_limit=0.0625,
            scale_limit=0.10,
            rotate_limit=15,
            border_mode=cv2.BORDER_REFLECT,
            p=0.5
        ),
        A.OneOf([
            A.ElasticTransform(alpha=1, sigma=50, alpha_affine=50, p=0.5),
            A.GridDistortion(num_steps=5, distort_limit=0.3, p=0.5),
        ], p=0.3),
        A.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
            max_pixel_value=255.0
        ),
        ToTensorV2(),
    ])


def get_validation_transforms(image_size: Tuple[int, int] = (256, 256)) -> Any:
    """Construct the historical validation/inference preprocessing pipeline.

    A scalar CLAHE clip_limit=2.0 samples a value in [1, 2]; this legacy
    pipeline is intentionally preserved and is not per-call deterministic.

    Args:
        image_size: Target (height, width) tuple.

    Returns:
        Albumentations Compose transform.
    """
    if not HAS_ALBUMENTATIONS:
        raise ImportError("albumentations is required for transforms. Run: pip install albumentations")

    return A.Compose([
        A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=1.0),
        A.Resize(height=image_size[0], width=image_size[1], interpolation=cv2.INTER_LINEAR),
        A.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
            max_pixel_value=255.0
        ),
        ToTensorV2(),
    ])


def _require_fixed_evaluation_runtime() -> None:
    if not HAS_ALBUMENTATIONS:
        raise ImportError("Albumentations 2.0.8 is required for the fixed evaluation profile.")
    if A.__version__ != "2.0.8":
        raise ValueError("Fixed evaluation profile requires Albumentations 2.0.8.")


@dataclass(frozen=True)
class _FixedEvaluationTransform:
    """Immutable parameters; build a new fixed transform for each RGB input."""

    image_size: Tuple[int, int]

    def __call__(
        self, *, image: np.ndarray, mask: Optional[np.ndarray] = None
    ) -> Dict[str, Any]:
        _require_fixed_evaluation_runtime()
        if (
            not isinstance(image, np.ndarray)
            or image.dtype != np.uint8
            or image.ndim != 3
            or image.shape[2] != 3
            or not image.shape[0]
            or not image.shape[1]
        ):
            raise ValueError("Fixed evaluation requires a non-empty RGB uint8 image.")
        if mask is not None and (
            not isinstance(mask, np.ndarray)
            or mask.dtype != np.uint8
            or mask.ndim != 2
            or mask.shape != image.shape[:2]
            or not ((mask == 0) | (mask == 1)).all()
        ):
            raise ValueError("Fixed evaluation requires an aligned binary uint8 mask (0/1).")

        # The version-qualified profile has no sampled image parameters. A
        # fresh per-call Compose also avoids sharing transform params/RNG
        # state across interleaved or concurrent callers.
        transform = A.Compose([
            A.CLAHE(clip_limit=(2.0, 2.0), tile_grid_size=(8, 8), p=1.0),
            A.Resize(
                height=self.image_size[0],
                width=self.image_size[1],
                interpolation=cv2.INTER_LINEAR,
                mask_interpolation=cv2.INTER_NEAREST,
                area_for_downscale=None,
                p=1.0,
            ),
            A.Normalize(
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225),
                max_pixel_value=255.0,
                p=1.0,
            ),
            ToTensorV2(p=1.0),
        ], p=1.0, strict=True, seed=0)
        if mask is None:
            return transform(image=image)
        return transform(image=image, mask=mask)


def get_fixed_evaluation_transforms(image_size: Tuple[int, int] = (256, 256)) -> _FixedEvaluationTransform:
    """Opt-in eval-clahe2-lab-rgb-v1 profile (Albumentations 2.0.8 only).

    The profile fixes the CLAHE parameter at 2.0 rather than sampling the
    historical scalar range. Parity is for the same decoded RGB uint8 array,
    target size and qualified runtime, not encoded-file decoding or EXIF
    orientation. Labelled dataset decoding and existing defaults are unchanged.
    """
    _require_fixed_evaluation_runtime()
    if (
        not isinstance(image_size, (tuple, list))
        or len(image_size) != 2
        or any(type(size) is not int or size <= 0 for size in image_size)
    ):
        raise ValueError("Fixed evaluation target size must contain two positive integers.")
    return _FixedEvaluationTransform(tuple(image_size))


class SurfaceDefectDataset(Dataset):
    """PyTorch Dataset for Industrial Surface Defect Semantic Segmentation.

    Loads paired industrial surface images and binary defect masks (0=background, 1=defect),
    applies synchronized CLAHE and geometric augmentations, and returns normalized tensors.
    """

    def __init__(
        self,
        image_paths: List[str],
        mask_paths: Optional[List[str]] = None,
        transform: Optional[Callable] = None,
        is_test: bool = False,
    ) -> None:
        """Initialize the SurfaceDefectDataset.

        Args:
            image_paths: List of absolute or relative filepaths to industrial surface images.
            mask_paths: Explicit positional list of paired lossless pixel masks for labelled data.
            transform: Albumentations Compose pipeline.
            is_test: Explicit unlabelled inference mode; returns no mask, never evaluation data.
        """
        # Preserve the explicit pair order; independent sorting can corrupt labels.
        self.image_paths = [str(Path(path).resolve(strict=True)) for path in image_paths]
        self.mask_paths = [str(Path(path).resolve(strict=True)) for path in mask_paths] if mask_paths is not None else None
        self.transform = transform
        self.is_test = is_test

        if not self.image_paths or len(set(self.image_paths)) != len(self.image_paths):
            raise ValueError("Dataset requires nonempty, unique image paths.")
        if self.is_test:
            if self.mask_paths is not None:
                raise ValueError("Unlabelled inference mode does not accept ground-truth masks.")
        elif self.mask_paths is None or len(self.image_paths) != len(self.mask_paths):
            raise ValueError("Every labelled image requires one explicit paired pixel mask.")
        else:
            if len(set(self.mask_paths)) != len(self.mask_paths) or set(self.image_paths) & set(self.mask_paths):
                raise ValueError("Image and mask paths must be unique and disjoint.")
            for image_path, mask_path in zip(self.image_paths, self.mask_paths):
                if not _pair_identity(Path(image_path), Path(mask_path)):
                    raise ValueError("Image and mask paths do not match the supported pair layout.")

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        img_path = self.image_paths[idx]

        image = _read_rgb(img_path)
        h, w = image.shape[:2]
        if self.is_test:
            # Unlabelled inference has no ground truth; do not manufacture a
            # negative mask that could be mistaken for evaluation data.
            if self.transform is not None:
                image_tensor = self.transform(image=image)["image"]
            else:
                image_tensor = torch.from_numpy(image.astype(np.float32).transpose(2, 0, 1) / 255.0).float()
            return {"image": image_tensor, "image_path": img_path}

        mask = _read_pixel_mask(self.mask_paths[idx], h, w)
        if self.transform is not None:
            augmented = self.transform(image=image, mask=mask)
            image_tensor = augmented["image"]
            mask_tensor = augmented["mask"]
            if not isinstance(mask_tensor, torch.Tensor):
                mask_tensor = torch.from_numpy(mask_tensor)
        else:
            image_tensor = torch.from_numpy(image.astype(np.float32).transpose(2, 0, 1) / 255.0).float()
            mask_tensor = torch.from_numpy(mask)

        if (not isinstance(image_tensor, torch.Tensor) or image_tensor.ndim != 3
                or not image_tensor.is_floating_point() or not image_tensor.numel()
                or image_tensor.shape[0] != 3 or not torch.isfinite(image_tensor).all()
                or mask_tensor.ndim != 2 or mask_tensor.shape != image_tensor.shape[-2:]
                or not ((mask_tensor == 0) | (mask_tensor == 1)).all()):
            raise ValueError("Transformed image and mask must be aligned finite RGB and binary tensors.")
        return {"image": image_tensor, "mask": mask_tensor.unsqueeze(0).float(), "image_path": img_path}


def prepare_dataset_splits(
    data_dir: str,
    output_dir: str,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Dict[str, Tuple[List[str], List[str]]]:
    """Require complete one-to-one pixel-mask pairs and split deterministically.

    Supported layouts are mirrored relative stems under sibling images/ and
    masks/ roots, or legacy same-directory <stem>_mask lossless files. No
    synthetic generation, XML fallback, ambiguous match, or missing label is
    permitted. This function returns in-memory path lists; output_dir is
    retained for caller compatibility and no files are written there.
    """
    source = Path(data_dir).resolve(strict=True)
    if not source.is_dir():
        raise ValueError("Dataset source must be a directory.")
    destination = Path(output_dir).resolve()
    if destination == source or source in destination.parents:
        raise ValueError("Processed output must be outside the raw dataset tree.")
    ratios = (train_ratio, val_ratio, test_ratio)
    if not all(math.isfinite(x) and 0 < x < 1 for x in ratios) or not math.isclose(sum(ratios), 1.0, abs_tol=1e-9):
        raise ValueError("Dataset split ratios must be positive and sum to one.")

    image_root, mask_root = source / "images", source / "masks"
    images: Dict[Path, Path] = {}
    masks: Dict[Path, Path] = {}

    def add(index: Dict[Path, Path], key: Path, file: Path) -> None:
        if key in index:
            raise ValueError(f"Ambiguous dataset pair key: {key}")
        # Don't let aliases redirect a structural match to a different file.
        if file.resolve(strict=True) != file or not file.is_file():
            raise ValueError("Dataset files must be regular non-aliased paths.")
        index[key] = file

    def is_legacy_mask_name(path: Path) -> bool:
        return "_mask." in path.name.lower() or path.stem.lower().endswith("_mask")

    if image_root.exists() or mask_root.exists():
        if not image_root.is_dir() or not mask_root.is_dir():
            raise ValueError("Canonical dataset requires both images/ and masks/ directories.")
        # The source root is the only scan boundary. A recognizable legacy
        # mask-like file outside masks/ indicates a mixed/ambiguous layout,
        # even if it is in images/ or has an unsupported label extension.
        for path in source.rglob("*"):
            if mask_root not in path.parents and not path.is_dir() and is_legacy_mask_name(path):
                raise ValueError("Legacy pixel-mask candidate outside canonical masks directory.")
        for path in sorted(image_root.rglob("*")):
            if path.is_file() and path.suffix.lower() in _IMAGE_EXTENSIONS:
                add(images, path.relative_to(image_root).with_suffix(""), path)
        for path in sorted(mask_root.rglob("*")):
            if path.is_dir():
                continue
            # Every file inside this dedicated annotation namespace is
            # a candidate; no unsupported label type can disappear silently.
            if path.suffix.lower() not in _MASK_EXTENSIONS:
                raise ValueError("Unsupported file in pixel-mask directory.")
            add(masks, path.relative_to(mask_root).with_suffix(""), path)
    else:
        for path in sorted(source.rglob("*")):
            if path.is_dir():
                continue
            key = path.relative_to(source).with_suffix("")
            # Inspect mask-like names before filtering supported image
            # extensions, including unsupported .xml/.gif and extra suffixes.
            if is_legacy_mask_name(path):
                if (not path.stem.endswith("_mask") or len(path.stem) <= 5
                        or path.suffix.lower() not in _MASK_EXTENSIONS):
                    raise ValueError("Unsupported or ambiguous flat pixel-mask file.")
                add(masks, key.with_name(key.name[:-5]), path)
            elif path.suffix.lower() in _IMAGE_EXTENSIONS:
                add(images, key, path)

    if not images or images.keys() != masks.keys():
        raise ValueError("Dataset requires complete one-to-one image/pixel-mask pairs; missing or orphan labels are not allowed.")

    paired_images: List[str] = []
    paired_masks: List[str] = []
    for key in sorted(images):
        image_path, mask_path = str(images[key]), str(masks[key])
        # Validate every pair before splitting or beginning training, including
        # the held-out subset. No real data is copied or generated.
        image = _read_rgb(image_path)
        _read_pixel_mask(mask_path, *image.shape[:2])
        paired_images.append(image_path)
        paired_masks.append(mask_path)

    num_total = len(paired_images)
    # Match the historical seeded permutation without mutating global NumPy RNG.
    indices = np.random.RandomState(seed).permutation(num_total)
    train_end = int(train_ratio * num_total)
    val_end = train_end + int(val_ratio * num_total)
    if not (0 < train_end < val_end < num_total):
        raise ValueError("Dataset is too small for nonempty train, validation and test splits.")

    return {
        name: ([paired_images[i] for i in selected], [paired_masks[i] for i in selected])
        for name, selected in (("train", indices[:train_end]), ("val", indices[train_end:val_end]), ("test", indices[val_end:]))
    }
