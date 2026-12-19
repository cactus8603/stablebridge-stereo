"""Read left-reference training pairs from KITTI 2015 and MPI Sintel Stereo."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class StereoPair:
    dataset: str
    sample_id: str
    scene: str
    pass_name: str
    left: Path
    right: Path
    disparity: Path
    occlusions: Path | None = None
    outofframe: Path | None = None


def center_crop_bounds(shape: tuple[int, ...], crop: tuple[int, int] = (352, 704)) -> tuple[int, int]:
    """Return the common native-resolution crop origin for RGB, disparity and masks."""
    height, width = shape[:2]
    crop_height, crop_width = crop
    if not (0 < crop_height <= height and 0 < crop_width <= width):
        raise ValueError(f"Crop {crop} is outside image {(height, width)}")
    return (height - crop_height) // 2, (width - crop_width) // 2


def _kitti_pairs(training: Path, mapping: Path | None) -> list[StereoPair]:
    if mapping is None:
        for folder in ("devkit/mapping", "mapping"):
            candidate = training.parent / folder / "train_mapping.txt"
            if candidate.is_file():
                mapping = candidate
                break
    # The official devkit indexes this file by zero-based image ID, including
    # empty lines for scenes without an identified public raw drive.
    drives = mapping.read_text().splitlines() if mapping is not None else None
    pairs = []
    for left in sorted((training / "image_2").glob("*_10.png")):
        image_id = left.stem.removesuffix("_10")
        if not re.fullmatch(r"[0-9]{6}", image_id):
            raise ValueError(f"Unexpected KITTI frame name: {left.name}")
        scene = f"pair:{image_id}"
        if drives is not None:
            index = int(image_id)
            if index >= len(drives):
                raise ValueError(f"No mapping row for KITTI pair {image_id} in {mapping}")
            fields = drives[index].split()
            if not fields:
                continue
            if len(fields) != 3 or not fields[2].isdigit():
                raise ValueError(f"Malformed KITTI raw-drive mapping for {image_id}: {drives[index]}")
            date, drive, _ = fields
            if drive.isdigit():
                drive = f"{date}_drive_{int(drive):04d}_sync"
            if not re.fullmatch(r"[0-9]{4}_[0-9]{2}_[0-9]{2}_drive_[0-9]{4}_sync", drive) or not drive.startswith(date + "_"):
                raise ValueError(f"Unrecognized raw drive for KITTI pair {image_id}: {drive}")
            scene = f"drive:{drive}"
        pairs.append(StereoPair("kitti2015", left.stem, scene, "native", left,
                                training / "image_3" / left.name, training / "disp_occ_0" / left.name))
    return pairs


def discover_stereo_pairs(
    dataset: str,
    root: Path,
    *,
    sintel_passes: tuple[str, ...] = ("clean", "final"),
    kitti_mapping: Path | None = None,
) -> list[StereoPair]:
    """Read an extracted dataset root or its training directory.

    When the KITTI devkit mapping is available, only identifiable drives enter
    the manifest. Otherwise the split unit is the published frame-pair ID.
    Sintel frames and rendering passes of the same sequence share a scene ID.
    """
    root = Path(root)
    training = root / "training" if (root / "training").is_dir() else root
    if dataset in {"kitti", "kitti2015"}:
        pairs = _kitti_pairs(training, Path(kitti_mapping) if kitti_mapping else None)
    elif dataset == "sintel":
        if not sintel_passes or len(set(sintel_passes)) != len(sintel_passes) or set(sintel_passes) - {"clean", "final"}:
            raise ValueError("sintel_passes must contain clean and/or final exactly once each")
        pairs = []
        for name in sintel_passes:
            left_root = training / f"{name}_left"
            left_paths = sorted(left_root.glob("*/frame_*.png"))
            if not left_paths:
                raise FileNotFoundError(f"No Sintel Stereo {name} left frames in {left_root}")
            for left in left_paths:
                rel = left.relative_to(left_root)
                pairs.append(StereoPair("sintel", f"{name}/{rel.with_suffix('').as_posix()}",
                                        rel.parent.name, name, left, training / f"{name}_right" / rel,
                                        training / "disparities" / rel, training / "occlusions" / rel,
                                        training / "outofframe" / rel))
    else:
        raise ValueError(f"Unknown stereo dataset: {dataset}")
    if not pairs:
        raise FileNotFoundError(f"No eligible {dataset} training pairs under {training}")
    for pair in pairs:
        for path in (pair.right, pair.disparity, pair.occlusions, pair.outofframe):
            if path is not None and not path.is_file():
                raise FileNotFoundError(f"Missing file for {pair.sample_id}: {path}")
    return pairs


def _rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.array(image.convert("RGB"))


def load_stereo_pair(pair: StereoPair) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load native uint8 RGB, positive left-minus-right disparity in pixels, and a bool mask.

    KITTI uses every nonzero encoded label in disp_occ_0. Sintel uses visible
    pixels only, excluding both official occlusion and out-of-frame masks.
    """
    left, right = _rgb(pair.left), _rgb(pair.right)
    with Image.open(pair.disparity) as image:
        if pair.dataset == "kitti2015":
            if image.mode not in ("I", "I;16", "I;16B", "I;16L"):
                raise ValueError(f"Expected 16-bit KITTI disparity PNG: {pair.disparity}")
            raw = np.asarray(image)
            disparity = raw.astype(np.float32) / 256
            valid = raw != 0
        elif pair.dataset == "sintel":
            if image.mode != "RGB":
                raise ValueError(f"Expected RGB-encoded Sintel disparity PNG: {pair.disparity}")
            channels = np.asarray(image, dtype=np.float32)
            disparity = 4 * channels[..., 0] + channels[..., 1] / 64 + channels[..., 2] / 16384
            valid = np.ones(disparity.shape, dtype=bool)
            for path in (pair.occlusions, pair.outofframe):
                if path is None:
                    raise ValueError(f"Missing Sintel visibility mask for {pair.sample_id}")
                with Image.open(path) as mask:
                    if mask.size != image.size:
                        raise ValueError(f"Visibility mask size mismatch for {pair.sample_id}: {path}")
                    valid &= np.asarray(mask.convert("L")) == 0
        else:
            raise ValueError(f"Unknown stereo dataset: {pair.dataset}")
    if left.shape != right.shape or left.shape[:2] != disparity.shape:
        raise ValueError(f"RGB/disparity size mismatch for {pair.sample_id}")
    return left, right, disparity, valid
