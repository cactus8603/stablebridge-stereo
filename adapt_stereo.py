"""Fit and evaluate a separate StableBridge selector on KITTI 2015 or Sintel Stereo."""
import argparse
from pathlib import Path

from stablebridge.paths import checkpoint_path
from stablebridge.stereo_experiment import run_experiment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=("kitti2015", "sintel"))
    parser.add_argument("--data", required=True, type=Path, help="Prepared single-dataset feature archive")
    parser.add_argument("--evidence", type=Path, default=checkpoint_path("fixed-evidence.pt"))
    parser.add_argument("--spring-bundle", type=Path,
                        help="Compare frozen Spring heads and threshold on the same test crops")
    parser.add_argument("--output", type=Path, required=True, help="New dataset-specific model directory")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--init-spring", type=Path, help="Initialize corresponding heads from a verified Spring manifest; defaults to 20 epochs")
    parser.add_argument("--split-seed", type=int, default=17)
    args = parser.parse_args()
    run_experiment(**vars(args))


if __name__ == "__main__":
    main()
