"""Check dataset-specific encodings, masks, frame identity and group boundaries."""
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from stablebridge.stereo_datasets import center_crop_bounds, discover_stereo_pairs, load_stereo_pair


def write_png(path: Path, values: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(values).save(path)


def write_kitti(training: Path, sample: str) -> None:
    left = np.full((2, 3, 3), (12, 34, 56), dtype=np.uint8)
    right = np.full_like(left, (65, 43, 21))
    raw = np.array([[0, 1, 256], [320, 2560, 65535]], dtype=np.uint16)
    for directory, data in (("image_2", left), ("image_3", right), ("disp_occ_0", raw)):
        write_png(training / directory / f"{sample}_10.png", data)


def test_kitti_time_ten_units_and_sparse_labels(tmp_path):
    training = tmp_path / "training"
    write_kitti(training, "000010")
    write_png(training / "image_2" / "000010_11.png", np.zeros((2, 3, 3), dtype=np.uint8))
    pair, = discover_stereo_pairs("kitti2015", tmp_path)
    assert (pair.sample_id, pair.scene) == ("000010_10", "pair:000010")
    left, right, disp, valid = load_stereo_pair(pair)
    np.testing.assert_array_equal(left[0, 0], [12, 34, 56])
    np.testing.assert_array_equal(right[0, 0], [65, 43, 21])
    assert disp.dtype == np.float32 and valid.dtype == bool
    np.testing.assert_array_equal(disp, [[0, 1 / 256, 1], [1.25, 10, 65535 / 256]])
    np.testing.assert_array_equal(valid, [[False, True, True], [True, True, True]])


def test_kitti_devkit_drive_grouping_with_blank_lines(tmp_path):
    for index in range(4):
        write_kitti(tmp_path / "training", f"{index:06d}")
    mapping = tmp_path / "devkit/mapping/train_mapping.txt"
    mapping.parent.mkdir(parents=True)
    mapping.write_text("2011_09_26 2011_09_26_drive_0009_sync 12\n\n"
                       "2011_09_26 2011_09_26_drive_0009_sync 15\n"
                       "2011_09_26 2011_09_26_drive_0010_sync 1\n")
    pairs = discover_stereo_pairs("kitti2015", tmp_path / "training")
    assert [p.sample_id for p in pairs] == ["000000_10", "000002_10", "000003_10"]
    assert pairs[0].scene == pairs[1].scene == "drive:2011_09_26_drive_0009_sync"
    assert pairs[2].scene != pairs[0].scene


def write_sintel(training: Path) -> Path:
    rel = Path("alley_1/frame_0001.png")
    for i, directory in enumerate(("clean_left", "clean_right", "final_left", "final_right")):
        write_png(training / directory / rel, np.full((2, 3, 3), 10 + i, dtype=np.uint8))
    disp = np.array([[[0, 0, 0], [1, 32, 128], [255, 255, 255]],
                     [[0, 1, 0], [0, 0, 1], [2, 0, 0]]], dtype=np.uint8)
    write_png(training / "disparities" / rel, disp)
    write_png(training / "occlusions" / rel, np.array([[0, 0, 255], [0, 0, 255]], dtype=np.uint8))
    write_png(training / "outofframe" / rel, np.array([[0, 0, 0], [0, 255, 255]], dtype=np.uint8))
    return rel


def test_sintel_left_reference_encoding_visibility_and_render_groups(tmp_path):
    training = tmp_path / "training"
    write_sintel(training)
    clean, final = discover_stereo_pairs("sintel", tmp_path)
    assert clean.sample_id == "clean/alley_1/frame_0001"
    assert final.sample_id == "final/alley_1/frame_0001"
    assert clean.scene == final.scene == "alley_1"
    assert clean.disparity == final.disparity
    assert [final] == discover_stereo_pairs("sintel", training, sintel_passes=("final",))
    left, right, disparity, valid = load_stereo_pair(final)
    assert left[0, 0, 0] == 12 and right[0, 0, 0] == 13
    assert disparity.dtype == np.float32 and valid.dtype == bool
    np.testing.assert_array_equal(disparity, [[0, 4.5078125, 1024 - 1 / 16384],
                                               [1 / 64, 1 / 16384, 8]])
    np.testing.assert_array_equal(valid, [[True, True, False], [True, False, False]])


def test_sintel_missing_and_misaligned_masks(tmp_path):
    training = tmp_path / "training"
    rel = write_sintel(training)
    clean, _ = discover_stereo_pairs("sintel", tmp_path)
    mask = training / "outofframe" / rel
    write_png(mask, np.zeros((1, 3), dtype=np.uint8))
    with pytest.raises(ValueError, match="mask size mismatch"):
        load_stereo_pair(clean)
    mask.unlink()
    with pytest.raises(FileNotFoundError, match="outofframe"):
        discover_stereo_pairs("sintel", tmp_path)


def test_center_crop_keeps_native_geometry():
    assert center_crop_bounds((375, 1242, 3)) == (11, 269)
    assert center_crop_bounds((436, 1024)) == (42, 160)
    with pytest.raises(ValueError, match="outside image"):
        center_crop_bounds((351, 1242))
