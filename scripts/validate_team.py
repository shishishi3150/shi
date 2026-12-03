"""Reproduce a short five-group training, held-out evaluation and deployment check."""

import argparse
import csv
from itertools import product
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from zipfile import ZipFile

import numpy as np
import torch

from matd3.checkpoint import load_policy
from usv_env.config import ROOT, TEAM_PRESETS, assemble_team
from usv_env.geometry import wrap_angle
from usv_env.reachable_vo import get_projector


STEPS = 36
EVAL_SEED = 2_000_000

BUNDLE_CHECK = """
from pathlib import Path
import numpy as np
from matd3.deploy import TeamDeployment
from usv_env.environment import FormationEnv
from usv_env.team_observation import from_environment
import matd3

assert Path(matd3.__file__).is_relative_to(Path.cwd())
deployment = TeamDeployment("policy.pt")
env = FormationEnv(deployment.policy.runtime_config)
deployment.reset()
obs, _ = env.reset(seed=17)
for _ in range(4):
    raw = deployment.policy.act(obs)
    from_bundle = deployment.act(from_environment(env))
    np.testing.assert_array_equal(from_bundle.raw, raw)
    obs, state, reward, done, _ = env.step(raw)
    np.testing.assert_array_equal(from_bundle.executed, env.last_executed_actions)
    assert all(np.isfinite(x).all() for x in (obs, state, reward, env.last_executed_actions))
    assert not done
env.close()
print("Four actions match the physical environment, including causal estimates after reset.")
"""


def run(logs, name, *args, cwd=ROOT, sdl_dummy=False, inline=False):
    command = [sys.executable, "-c" if inline else "-m", *map(str, args)]
    child = os.environ.copy()
    child["PYTHONIOENCODING"] = "utf-8"
    if inline:
        child.pop("PYTHONPATH", None)
    if sdl_dummy:
        child.update(SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy")
    log = logs / f"{name}.log"
    started = time.perf_counter()
    with log.open("wb") as stream:
        result = subprocess.run(command, cwd=cwd, env=child, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"{name} exited with code {result.returncode}. See {log}")
    return dict(command=command, cwd=str(cwd), log=str(log), seconds=time.perf_counter() - started)


def train_smoke(group, device, path, logs, commands):
    key = f"{group}_{device}"
    commands[f"train_{key}"] = run(
        logs, f"train_{key}", "scripts.train", "--experiment", group, "--seed", "0", "--device", device,
        "--smoke", "--steps", STEPS, "--smoke-episode-limit", "12", "--output", path,
        "--eval-every", "24", "--eval-episodes", "1", "--eval-trace-episodes", "0", "--diagnostic-every", "1",
    )
    manifest = json.loads((path / "run_manifest.json").read_text(encoding="utf-8"))
    runtime = manifest["runtime"]
    architecture = manifest["team_architecture"]
    with (path / "updates.csv").open(encoding="utf-8-sig", newline="") as stream:
        updates = list(csv.DictReader(stream))
    with (path / "train.csv").open(encoding="utf-8-sig", newline="") as stream:
        episodes = list(csv.DictReader(stream))
    if not updates or not episodes or runtime["update_count"] < 2 or manifest["online_steps"] != STEPS:
        raise RuntimeError(f"{key} did not complete the requested learner smoke")
    scalars = [float(value) for row in updates for value in row.values() if value != ""]
    if not all(map(math.isfinite, scalars)):
        raise FloatingPointError(f"{key} produced a nonfinite learner diagnostic")
    for filename in ("latest.pt", "best.pt"):
        saved, _ = load_policy(path / filename, "cpu", legacy=False)
        assert saved.runtime_config["revision"]["experiment"] == group
    totals = manifest["diagnostic_totals"]
    if bool(totals["i1_target_vo_time_s"]) != bool(TEAM_PRESETS[group][0]):
        raise RuntimeError(f"target safety path differs from the {group} mask")
    return dict(path=str(path), experiment=group, environment_steps=manifest["online_steps"],
                collector_episodes=len(episodes), runtime=runtime, architecture=architecture,
                diagnostics=totals, source_code_hash=manifest["source_code_hash"])


def sampled_maneuvers():
    """Measure brake and 90 degree turn bounds on a stated initial-state grid."""
    projector = get_projector(assemble_team(experiment="Full", device="cpu"))
    dt = projector.dt
    results = {}
    for role, (name, model) in enumerate(zip(("USV", "AUV"), projector.models)):
        limits = projector.models_data[-1][role]
        u_min, u_max, v_max, r_max, brake, torque = limits
        states = list(product(sorted({u_min, 0., u_max}), (-v_max, 0., v_max), (-r_max, 0., r_max)))
        brake_steps, turn_steps = [], []
        for u, v, r in states:
            initial = np.array([27.5, 27.5, u, v, r, 0.])
            q = initial.copy()
            for step in range(121):
                if abs(q[2]) <= .02 or np.signbit(q[2]) != np.signbit(u):
                    brake_steps.append(step)
                    break
                moment = np.clip(-q[4] * model.mass_matrix[2, 2] / dt, -torque, torque)
                q, _ = projector.predict_step(role, q, [-math.copysign(brake, u), moment])
            for direction in (-1., 1.):
                q, travelled = initial.copy(), 0.
                for step in range(1, 121):
                    following, _ = projector.predict_step(role, q, [0., direction * torque])
                    travelled += float(wrap_angle(following[-1] - q[-1]))
                    q = following
                    if direction * travelled >= math.pi / 2.:
                        turn_steps.append(step)
                        break
        results[name] = dict(
            initial_states=len(states), brake_cases_completed=len(brake_steps),
            turn_cases_completed=len(turn_steps), max_surge_brake_s=max(brake_steps, default=0) * dt,
            max_turn_90_degrees_s=max(turn_steps, default=0) * dt,
            initial_limits=limits.tolist(), disturbance="calm water",
        )
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="new directory outside the formal runs tree")
    parser.add_argument("--cuda", action="store_true", help="also execute Base and Full learner smokes on CUDA")
    args = parser.parse_args(argv)
    root = args.output.resolve()
    if root.exists() and any(root.iterdir()):
        parser.error("select an empty validation directory")
    if args.cuda and not torch.cuda.is_available():
        parser.error("CUDA was requested but PyTorch cannot access a CUDA device")
    logs = root / "logs"
    logs.mkdir(parents=True)
    torch.set_num_threads(1)
    runs, commands = {}, {}
    for group in TEAM_PRESETS:
        runs[f"{group}_cpu"] = train_smoke(group, "cpu", root / "cpu" / group / "seed0", logs, commands)
    for group in ("Base", "Full") if args.cuda else ():
        runs[f"{group}_cuda"] = train_smoke(group, "cuda", root / "cuda" / group / "seed0", logs, commands)
    signatures = {(json.dumps(row["architecture"]["hashes"], sort_keys=True), row["source_code_hash"])
                  for row in runs.values()}
    if len(signatures) != 1:
        raise RuntimeError("training groups did not use one common set of content hashes")

    evaluation_directories = []
    for group in TEAM_PRESETS:
        model = Path(runs[f"{group}_cpu"]["path"]) / "best.pt"
        csv_file = root / "held_out" / f"{group}.csv"
        commands[f"evaluate_{group}"] = run(
            logs, f"evaluate_{group}", "scripts.evaluate", "--checkpoint", model, "--device", "cpu",
            "--episodes", "1", "--base-seed", EVAL_SEED, "--trace-episodes", "0", "--output", csv_file,
        )
        evaluation_directories.append(csv_file.with_suffix(""))
    commands["comparison"] = run(
        logs, "comparison", "scripts.export_comparison", "--runs", *evaluation_directories,
        "--output", root / "comparison", "--allow-smoke",
    )
    commands["plot"] = run(
        logs, "plot", "scripts.quxian", "--runs-root", root / "cpu", "--output-dir", root / "smoke_plots",
    )
    commands["visualize"] = run(
        logs, "visualize", "scripts.visualize", "--checkpoint", Path(runs["Full_cpu"]["path"]) / "latest.pt",
        "--max-steps", "3", "--speed", "8", sdl_dummy=True,
    )
    commands["scene_preview"] = run(
        logs, "scene_preview", "scripts.visualize", "--preview", "--experiment", "Base", "--headless",
    )
    for group in ("Full", "Base"):
        bundle_path = root / f"{group}.zip"
        commands[f"export_{group}"] = run(logs, f"export_{group}", "scripts.export_policy", "--checkpoint",
                                         Path(runs[f"{group}_cpu"]["path"]) / "latest.pt", "--output", bundle_path)
        bundle_dir = root / f"bundle_{group}"
        with ZipFile(bundle_path) as bundle:
            bundle.extractall(bundle_dir)
        commands[f"deployment_{group}"] = run(logs, f"deployment_{group}", BUNDLE_CHECK, cwd=bundle_dir, inline=True)

    report = dict(purpose="implementation_smoke", held_out_seed=EVAL_SEED, runs=runs,
                  maneuver_samples=sampled_maneuvers(), cuda_checked=args.cuda, commands=commands)
    destination = root / "implementation_report.json"
    destination.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(destination)


if __name__ == "__main__":
    main()
