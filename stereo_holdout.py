"""Write the labeled test-pair manifest for the same group split used during selector fitting."""
import argparse
import csv
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from stablebridge.paths import writable_output
from stablebridge.stereo_datasets import discover_stereo_pairs
from stablebridge.stereo_experiment import split_groups


def write_holdout(dataset, root, output, split_seed=17, kitti_mapping=None):
    root = root.resolve()
    pairs = discover_stereo_pairs(dataset, root, kitti_mapping=kitti_mapping)
    test = split_groups(np.asarray([p.scene for p in pairs]), split_seed)["test"]
    fields = ("scene", "pass_name", "sample_id", "left", "right", "disparity", "occlusions", "outofframe")
    output = writable_output(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=output.parent, newline="", delete=False) as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for i in test:
            pair = pairs[i]
            row = {field: getattr(pair, field) for field in fields}
            writer.writerow({k: v.relative_to(root) if isinstance(v, Path) else v for k, v in row.items()})
    Path(handle.name).replace(output)
    print(f"{len(test)} test pairs from {len({pairs[i].scene for i in test})} groups: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("kitti2015", "sintel"), required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--kitti-mapping", type=Path)
    parser.add_argument("--split-seed", type=int, default=17)
    write_holdout(**vars(parser.parse_args()))
