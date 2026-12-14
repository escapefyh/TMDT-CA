"""Train and score one held-out split from caller-supplied feature tables."""
import argparse
from pathlib import Path

import numpy as np

from model import DualTree, SEEDS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="NPZ with x_train, y_train, x_test")
    parser.add_argument("output", type=Path, help="Output NPZ")
    parser.add_argument("--kind", choices=SEEDS, required=True)
    parser.add_argument("--split", type=int, default=1)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.split < 1 or args.threads < 1:
        parser.error("--split and --threads must be positive")
    if args.input.resolve() == args.output.resolve():
        parser.error("input and output paths must differ")
    seed = SEEDS[args.kind] + 100*(args.split-1)
    with np.load(args.input, allow_pickle=False) as data:
        model = DualTree().fit(data["x_train"], data["y_train"], seed, args.threads)
        x_test = data["x_test"]
        result = {"score": model.score(x_test)}
        if {"x_validation", "y_validation"} <= set(data.files):
            model.calibrate(data["x_validation"], data["y_validation"])
            result["probability"] = model.calibrated_probability(x_test)
            result["label"] = model.classify(x_test)
    np.savez_compressed(args.output, **result)


if __name__ == "__main__":
    main()
