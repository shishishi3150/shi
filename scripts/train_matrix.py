"""Run the official five conditions over a shared, explicit training seed list."""

import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from usv_env.config import TEAM_PRESETS


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--runs-root")
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
    budget = parser.add_mutually_exclusive_group(required=True)
    budget.add_argument("--steps", type=int)
    budget.add_argument("--episodes", type=int)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args(argv)
    if min(args.seeds) < 0 or len(args.seeds) != len(set(args.seeds)):
        parser.error("use distinct nonnegative training seeds")
    unit, count = ("--steps", args.steps) if args.steps is not None else ("--episodes", args.episodes)
    if count <= 0:
        parser.error("training budget must be positive")
    for seed in args.seeds:
        for group in TEAM_PRESETS:
            command = [sys.executable, "-m", "scripts.train", "--config", args.config,
                       "--experiment", group, "--seed", str(seed),
                       "--device", args.device, unit, str(count)]
            if args.runs_root:
                command.extend(["--runs-root", args.runs_root])
            if args.prepare_only:
                command.append("--prepare-only")
            subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
