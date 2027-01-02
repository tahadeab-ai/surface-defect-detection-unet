"""Real OpenCV/NumPy/CPU tensor tests on temporary synthetic pixel fixtures only."""
from pathlib import Path
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import pytest
import torch

from src.dataset import SurfaceDefectDataset, prepare_dataset_splits, rasterize_bbox_xml, rasterize_rle_mask


def _write(path, array):
    path.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(path), array)
    return str(path)


def _pixel_pair(root, stem, value=255, *, flat=False):
    image = np.full((8, 12, 3), 120, dtype=np.uint8)
    mask = np.zeros((8, 12), dtype=np.uint8)
    mask[1:3, 2:5] = value
    if flat:
        return _write(root / (stem + ".png"), image), _write(root / (stem + "_mask.png"), mask)
    return _write(root / "images" / (stem + ".png"), image), _write(root / "masks" / (stem + ".png"), mask)


def _valid_root(root, flat=False):
    pairs = [_pixel_pair(root, f"class_{i % 2}/sample_{i // 2}", 1 if i % 2 else 255, flat=flat)
             for i in range(10)]
    return pairs


def _split(root, **kwargs):
    return prepare_dataset_splits(str(root), str(root.parent / "processed"), **kwargs)


@pytest.mark.parametrize("flat", [False, True])
def test_actual_complete_layout_and_local_deterministic_split(tmp_path, flat):
    root = tmp_path / "raw"
    expected = set(_valid_root(root, flat))
    np.random.seed(77)
    before = np.random.get_state()
    splits = _split(root, train_ratio=0.6, val_ratio=0.2, test_ratio=0.2)
    after = np.random.get_state()
    assert before[0] == after[0] and np.array_equal(before[1], after[1]) and before[2:] == after[2:]
    assert splits == _split(root, train_ratio=0.6, val_ratio=0.2, test_ratio=0.2)
    assert [len(splits[name][0]) for name in ["train", "val", "test"]] == [6, 2, 2]
    all_pairs = [pair for images, masks in splits.values() for pair in zip(images, masks)]
    assert len(all_pairs) == len(set(all_pairs)) == 10
    assert set(all_pairs) == expected
    assert not (tmp_path / "processed").exists()


def test_explicit_pair_order_kept_and_repeated_class_stem_disambiguated(tmp_path):
    a = _pixel_pair(tmp_path, "one/same", 1)
    b = _pixel_pair(tmp_path, "two/same", 255)
    # Different foreground region proves mask identity, not just a matching basename.
    mask = np.zeros((8, 12), dtype=np.uint8)
    mask[4:6, 0:2] = 255
    assert cv2.imwrite(b[1], mask)
    dataset = SurfaceDefectDataset([b[0], a[0]], [b[1], a[1]])
    assert dataset[0]["image_path"] == b[0]
    assert dataset[1]["image_path"] == a[0]
    assert dataset[0]["mask"][0, 4, 0] == 1 and dataset[0]["mask"].sum() == 4
    assert dataset[1]["mask"][0, 1, 2] == 1 and dataset[1]["mask"].sum() == 6
    with pytest.raises(ValueError, match="match"):
        SurfaceDefectDataset([b[0], a[0]], [a[1], b[1]])


@pytest.mark.parametrize("value", [0, 1, 255])
def test_exact_binary_png_encodings_preserve_foreground(tmp_path, value):
    image, mask = _pixel_pair(tmp_path, "sample", value)
    item = SurfaceDefectDataset([image], [mask])[0]
    assert item["image"].dtype == torch.float32 and item["image"].shape == (3, 8, 12)
    assert item["mask"].dtype == torch.float32 and item["mask"].shape == (1, 8, 12)
    assert item["mask"].sum() == (6 if value else 0)
    assert ((item["mask"] == 0) | (item["mask"] == 1)).all()


def test_binary_bmp_mask_is_supported(tmp_path):
    image, png = _pixel_pair(tmp_path, "sample")
    bmp = Path(png).with_suffix(".bmp")
    assert cv2.imwrite(str(bmp), cv2.imread(png, cv2.IMREAD_UNCHANGED))
    assert SurfaceDefectDataset([image], [str(bmp)])[0]["mask"].sum() == 6


@pytest.mark.parametrize("kind", ["missing", "orphan", "ambiguous_image", "ambiguous_mask", "xml_only"])
def test_real_preflight_rejects_missing_or_ambiguous_labels(tmp_path, kind):
    root = tmp_path / "raw"
    pairs = _valid_root(root)
    image, mask = map(Path, pairs[-1])
    if kind == "missing":
        mask.unlink()
    elif kind == "orphan":
        image.unlink()
    elif kind == "ambiguous_image":
        _write(image.with_suffix(".bmp"), cv2.imread(str(image)))
    elif kind == "ambiguous_mask":
        _write(mask.with_suffix(".bmp"), cv2.imread(str(mask), cv2.IMREAD_UNCHANGED))
    else:
        mask.unlink()
        annotation = root / "annotations" / "sample_4.xml"
        annotation.parent.mkdir()
        annotation.write_text("<annotation/>", encoding="utf-8")
    with pytest.raises(ValueError, match="Ambiguous|one-to-one"):
        _split(root)
    assert not (tmp_path / "processed").exists()


@pytest.mark.parametrize("kind", ["wrong_size", "rgb", "uint16", "gray", "mixed_binary", "corrupt", "disguised"])
def test_real_mask_preflight_and_loading_refuse_bad_pixel_data(tmp_path, kind):
    root = tmp_path / "raw"
    pairs = _valid_root(root)
    image, mask = pairs[-1]
    if kind == "corrupt":
        Path(mask).write_bytes(b"\x89PNG\r\n\x1a\n" + b"not an image")
    elif kind == "disguised":
        Path(mask).write_bytes(b"not png")
    else:
        pixels = {
            "wrong_size": np.zeros((7, 12), dtype=np.uint8),
            "rgb": np.zeros((8, 12, 3), dtype=np.uint8),
            "uint16": np.zeros((8, 12), dtype=np.uint16),
            "gray": np.full((8, 12), 127, dtype=np.uint8),
            "mixed_binary": np.resize(np.array([0, 1, 255], dtype=np.uint8), (8, 12)),
        }[kind]
        assert cv2.imwrite(mask, pixels)
    with pytest.raises(ValueError, match="mask|Mask"):
        _split(root)
    with pytest.raises(ValueError, match="mask|Mask"):
        SurfaceDefectDataset([image], [mask])[0]


def test_empty_raw_dataset_cannot_generate_fallback_or_output(tmp_path):
    root = tmp_path / "raw"
    root.mkdir()
    with pytest.raises(ValueError, match="one-to-one"):
        _split(root)
    assert not list(root.iterdir()) and not (tmp_path / "processed").exists()


def test_unreadable_image_is_refused_before_split(tmp_path):
    root = tmp_path / "raw"
    image, _ = _valid_root(root)[-1]
    Path(image).write_bytes(b"not an image")
    with pytest.raises(ValueError, match="Unreadable surface image"):
        _split(root)


def test_training_missing_labels_and_unlabelled_mode_are_distinct(tmp_path):
    image, mask = _pixel_pair(tmp_path, "sample")
    with pytest.raises(ValueError, match="explicit paired"):
        SurfaceDefectDataset([image])
    with pytest.raises(ValueError, match="does not accept"):
        SurfaceDefectDataset([image], [mask], is_test=True)
    item = SurfaceDefectDataset([image], is_test=True)[0]
    assert set(item) == {"image", "image_path"}


def test_duplicate_explicit_paths_rejected(tmp_path):
    image, mask = _pixel_pair(tmp_path, "sample")
    with pytest.raises(ValueError, match="unique"):
        SurfaceDefectDataset([image, image], [mask, mask])


def test_invalid_transformed_mask_refused(tmp_path):
    image, mask = _pixel_pair(tmp_path, "sample")
    dataset = SurfaceDefectDataset(
        [image], [mask], transform=lambda **_: {"image": torch.zeros(3, 8, 12), "mask": np.full((8, 12), 0.5)}
    )
    with pytest.raises(ValueError, match="binary"):
        dataset[0]


def test_small_dataset_cannot_return_empty_validation_split(tmp_path):
    root = tmp_path / "raw"
    _pixel_pair(root, "sample")
    with pytest.raises(ValueError, match="too small"):
        _split(root)


@pytest.mark.parametrize("rle", ["2", "0 1", "2 0", "5 3", "1 3 3 1", "x 2"])
def test_rle_malformed_runs_fail_closed(rle):
    with pytest.raises(ValueError):
        rasterize_rle_mask(rle, 2, 3)


def test_explicit_rle_empty_and_valid_column_major():
    assert not rasterize_rle_mask("", 2, 3).any()
    assert np.array_equal(rasterize_rle_mask("2 2", 2, 3), [[0, 1, 0], [1, 0, 0]])


@pytest.mark.parametrize("content", [
    "<annotation>",
    "<annotation><size><width>12</width><height>7</height></size></annotation>",
    "<annotation><size><width>12</width><height>8</height></size><object/></annotation>",
    "<annotation><size><width>12</width><height>8</height></size><object><bndbox><xmin>0</xmin><ymin>1</ymin><xmax>3</xmax><ymax>2</ymax></bndbox></object></annotation>",
])
def test_weak_xml_utility_rejects_malformed_annotation(tmp_path, content):
    path = tmp_path / "annotation.xml"
    path.write_text(content, encoding="utf-8")
    with pytest.raises((ValueError, ET.ParseError)):
        rasterize_bbox_xml(str(path), 8, 12)


def test_weak_xml_utility_requires_file_and_rasterizes_explicit_one_based_box(tmp_path):
    path = tmp_path / "annotation.xml"
    with pytest.raises(FileNotFoundError):
        rasterize_bbox_xml(str(path), 8, 12)
    path.write_text(
        "<annotation><size><width>12</width><height>8</height></size><object><bndbox>"
        "<xmin>1</xmin><ymin>2</ymin><xmax>3</xmax><ymax>3</ymax>"
        "</bndbox></object></annotation>", encoding="utf-8"
    )
    mask = rasterize_bbox_xml(str(path), 8, 12)
    expected = np.zeros((8, 12), dtype=np.uint8)
    expected[1:3, 0:3] = 1
    assert np.array_equal(mask, expected)



@pytest.mark.parametrize("flat,name", [
    (False, "unused.gif"), (False, "unused.xml"),
    (True, "unused_mask.gif"), (True, "unused_mask.xml"),
    (True, "unused_mask.extra.png"),
])
def test_unsupported_annotation_candidate_never_silently_disappears(tmp_path, flat, name):
    root = tmp_path / "raw"
    _valid_root(root, flat)
    candidate = root / name if flat else root / "masks" / name
    candidate.write_bytes(b"unexpected annotation")
    with pytest.raises(ValueError, match="Unsupported"):
        _split(root)


_VOC_SIZE = "<size><width>12</width><height>8</height></size>"
_VOC_BOX = "<bndbox><xmin>1</xmin><ymin>2</ymin><xmax>3</xmax><ymax>3</ymax></bndbox>"


@pytest.mark.parametrize("elements", [
    _VOC_SIZE + "<objects><object>" + _VOC_BOX + "</object></objects>",
    _VOC_SIZE + _VOC_SIZE,
    _VOC_SIZE + _VOC_BOX,
    _VOC_SIZE + "<object>" + _VOC_BOX + _VOC_BOX + "</object>",
    _VOC_SIZE + "<object>" + _VOC_BOX.replace("<xmin>1</xmin>", "<xmin>1</xmin><xmin>2</xmin>") + "</object>",
    _VOC_SIZE.replace("<width>12</width>", "<width>12</width><width>12</width>"),
    _VOC_SIZE + "<source><database><object>" + _VOC_BOX + "</object></database></source>",
    _VOC_SIZE + "<object>" + _VOC_BOX + "<name><bndbox/></name></object>",
])
def test_weak_xml_misplaced_and_duplicate_elements_are_refused(tmp_path, elements):
    path = tmp_path / "annotation.xml"
    path.write_text("<annotation>" + elements + "</annotation>", encoding="utf-8")
    with pytest.raises(ValueError, match="VOC"):
        rasterize_bbox_xml(str(path), 8, 12)


def test_weak_xml_explicit_empty_annotation_with_harmless_metadata(tmp_path):
    path = tmp_path / "annotation.xml"
    path.write_text(
        "<annotation><folder>example</folder><filename>sample.png</filename>"
        "<source><database>example</database></source><owner><name>example</name></owner>"
        "<size><width>12</width><height>8</height><depth>3</depth></size>"
        "<segmented>0</segmented></annotation>", encoding="utf-8"
    )
    result = rasterize_bbox_xml(str(path), 8, 12)
    assert result.shape == (8, 12) and not result.any()



@pytest.mark.parametrize("relative", [
    "extra_mask.xml",
    "nested/extra_mask.gif",
    "images/class_0/extra_mask.xml",
])
def test_canonical_layout_rejects_legacy_mask_candidates_outside_masks(tmp_path, relative):
    root = tmp_path / "raw"
    _valid_root(root)
    candidate = root / relative
    candidate.parent.mkdir(parents=True, exist_ok=True)
    candidate.write_bytes(b"unsupported legacy annotation")
    with pytest.raises(ValueError, match="Legacy pixel-mask candidate"):
        _split(root)


def test_canonical_layout_rejects_complete_mixed_flat_pair(tmp_path):
    root = tmp_path / "raw"
    _valid_root(root)
    _pixel_pair(root, "extra", flat=True)
    with pytest.raises(ValueError, match="Legacy pixel-mask candidate"):
        _split(root)


def test_canonical_images_cannot_use_reserved_legacy_mask_like_names(tmp_path):
    root = tmp_path / "raw"
    _valid_root(root)
    _pixel_pair(root, "class_0/extra_mask")
    with pytest.raises(ValueError, match="Legacy pixel-mask candidate"):
        _split(root)


def test_canonical_layout_ignores_non_mask_metadata_outside_masks(tmp_path):
    root = tmp_path / "raw"
    pairs = set(_valid_root(root))
    metadata_path = root / "metadata" / "README.txt"
    metadata_path.parent.mkdir()
    metadata_path.write_text("Dataset description only.", encoding="utf-8")
    weak_path = root / "annotations" / "sample.xml"
    weak_path.parent.mkdir()
    weak_path.write_text("<annotation/>", encoding="utf-8")
    splits = _split(root)
    assert {pair for images, masks in splits.values() for pair in zip(images, masks)} == pairs
