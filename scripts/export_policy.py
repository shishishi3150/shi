"""Export a runnable team inference bundle or copy an explicit legacy policy."""

import argparse
import json
from pathlib import Path
import sys
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from matd3.checkpoint import InferencePolicy, atomic_save, read


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--legacy", action="store_true", help="copy a historical v4 actor-only policy")
    args = parser.parse_args(argv)
    output = Path(args.output)
    if output.exists():
        parser.error("output already exists")
    payload = read(args.checkpoint, legacy=args.legacy)
    InferencePolicy(payload, "cpu")
    if args.legacy:
        atomic_save(payload, output)
        print(f"Saved historical actor-only policy: {output}")
        return
    if output.suffix.lower() != ".zip":
        parser.error("team deployment bundles use a .zip output")
    config = payload["runtime_config"]
    from usv_env.team_observation import TeamLayout
    schema = TeamLayout(config).schema
    description = dict(
        checkpoint="policy.pt", api="matd3.deploy.TeamDeployment",
        input_contract="usv_env.team_observation.Measurements",
        mechanism_version=config["revision"]["mechanism_version"],
        switches=config["mechanisms"], observation_schema=schema,
        safety_backend="reachable_vo_numba_cpu" if config["mechanisms"]["reachable_vo"] else "identity",
        action_units=["surge_force_N", "yaw_moment_Nm"],
    )
    instructions = (
        "Install requirements.txt with the project Python environment.\n"
        "Create matd3.deploy.TeamDeployment('policy.pt') and call reset() for every episode.\n"
        "Call act(Measurements(...)) once per control step. Apply DeploymentAction.executed directly\n"
        "for the lanes flagged controlled in diagnostics. Uncontrolled lanes contain placeholders.\n"
        "Measurements are current per-vessel telemetry, receiver-local target positions in metres,\n"
        "delivered teammate packets, masks, simulation time and the previous executed physical actions.\n"
        "The Actor consumes only local rows. The I1 coordinator requires current joint self telemetry\n"
        "and uses static charts and causal target-motion estimates. Pass command_available if teammate\n"
        "command channels are missing. I1 then reserves their speed-bounded reachable discs.\n"
        "Inspect fallback and final_feasible before using the modeled safety label.\n"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, "x", compression=ZIP_DEFLATED) as bundle:
        bundle.write(args.checkpoint, "policy.pt")
        bundle.writestr("deployment.json", json.dumps(description, ensure_ascii=False, indent=2))
        bundle.writestr("DEPLOY.txt", instructions)
        bundle.write(ROOT / "requirements.txt", "requirements.txt")
        for package in ("matd3", "usv_env"):
            for path in sorted((ROOT / package).glob("*.py")):
                bundle.write(path, path.relative_to(ROOT).as_posix())
    print(f"Saved team deployment bundle: {output}")


if __name__ == "__main__":
    main()
