"""Assemble the current task while keeping one config and output boundary."""
from copy import deepcopy
from pathlib import Path
import hashlib
import json
import math
import os
import yaml

ROOT = Path(__file__).resolve().parents[1]
TASK_CONTRACT = "cooperative_dual_ring_formation"
VERSION = "cooperative_six_vessel_los_v4"  # legacy actor-only payloads
TEAM_VERSION = "cooperative_six_vessel_team_v1"
TEAM_MECHANISM_VERSION = "reachable_vo_low_rank_anchored_v1"
TEAM_PRESETS = {
    "Base": (0, 0, 0),
    "Full": (1, 1, 1),
    "w_o_I1": (0, 1, 1),
    "w_o_I2": (1, 0, 1),
    "w_o_I3": (1, 1, 0),
}
PRESETS = {
    "Base": (0, 0, 0), "Full": (1, 1, 1),
    "w_o_I1": (0, 1, 1), "w_o_I2": (1, 0, 1), "w_o_I3": (1, 1, 0),
    "I1_only": (1, 0, 0), "I2_only": (0, 1, 0), "I3_only": (0, 0, 1),
    "Random_History": (1, 1, 1), "No_State_Matching": (1, 1, 1),
    "No_Safety_Screening": (1, 1, 1), "Hard_Max": (1, 1, 1),
}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def named_seed(seed, namespace, index=0):
    return int(digest([int(seed), namespace, int(index)])[:8], 16)


def strict_merge(base, patch, prefix=""):
    if not isinstance(patch, dict): raise ValueError(f"{prefix} must be a mapping")
    for key, value in patch.items():
        name = f"{prefix}.{key}".strip(".")
        if key not in base: raise ValueError(f"unknown override: {name}")
        if isinstance(base[key], dict): strict_merge(base[key], value, name)
        else: base[key] = deepcopy(value)


def finite_tree(value, path="config"):
    if isinstance(value, dict):
        for k, v in value.items(): finite_tree(v, path + "." + k)
    elif isinstance(value, (list, tuple)):
        for v in value: finite_tree(v, path)
    elif isinstance(value, float) and not math.isfinite(value): raise ValueError(f"{path} contains NaN/Inf")


def is_team(cfg):
    return cfg["revision"].get("mechanism_version") == TEAM_MECHANISM_VERSION


def assemble(path=None, experiment="Base", seed=0, device=None):
    """Assemble the legacy configuration for diagnostics and historical policies."""
    return _assemble(path, experiment, seed, device, team=False)


def assemble_team(path=None, experiment="Base", seed=0, device=None):
    """Assemble a condition from the official five-group matrix."""
    return _assemble(path, experiment, seed, device, team=True)


def _assemble(path, experiment, seed, device, *, team):
    source = Path(path or ROOT / "configs/default.yaml").resolve()
    spec = yaml.safe_load(source.read_text(encoding="utf-8-sig"))
    if not isinstance(spec, dict) or set(spec) - {"template", "components", "overrides", "evaluation"}:
        raise ValueError("unsupported config keys; historical policies require their original source")
    template = (source.parent / spec["template"]).resolve()
    cfg = yaml.safe_load(template.read_text(encoding="utf-8-sig"))
    presets = TEAM_PRESETS if team else PRESETS
    if experiment not in presets:
        raise ValueError(f"unknown {'team' if team else 'legacy'} experiment: {experiment}")
    if team:
        common = yaml.safe_load((ROOT / "configs/team_mechanisms.yaml").read_text(encoding="utf-8-sig"))
        cfg.update({name: common[name] for name in ("policy", "i1", "i2", "i3")})
        cfg["reward"].update(common["reward"])
    strict_merge(cfg, spec.get("overrides", {}))
    components = {"history_length": 1}
    strict_merge(components, spec.get("components", {}))
    i1, i2, i3 = presets[experiment]
    version = TEAM_VERSION if team else VERSION
    cfg["revision"] = dict(version=version, experiment=experiment, mask=f"{i1}{i2}{i3}",
                           encoder="typed_peer_set" if team else "mlp", **components)
    cfg["experiment"] = {"name": experiment}
    if team:
        from .team_observation import TEAM_OBSERVATION_VERSION
        cfg["revision"]["mechanism_version"] = TEAM_MECHANISM_VERSION
        cfg["critic"] = {"head_mode": "team_scalar"}
        cfg["mechanisms"] = {"reachable_vo": bool(i1), "low_rank_policy": bool(i2),
                             "anchored_critic": bool(i3)}
        cfg["schema"] = {"observation_version": TEAM_OBSERVATION_VERSION, "replay_version": 20,
                         "checkpoint_version": version}
    else:
        from .history import OBSERVATION_VERSION
        cfg["critic"] = {"head_mode": "individual_multihead"}
        cfg["mechanisms"] = {"safety_projection": bool(i1), "peer_delay_compensation": bool(i2),
                             "joint_action_enhancement": bool(i3)}
        cfg["i3"]["variant"] = {"Random_History": "random_history", "No_State_Matching": "no_state_matching",
                                "No_Safety_Screening": "no_safety_screening",
                                "Hard_Max": "hard_max"}.get(experiment, "conservative")
        cfg["schema"] = {"observation_version": OBSERVATION_VERSION, "replay_version": 19,
                         "checkpoint_version": version}
    cfg["training"].update(seed=int(seed), device=device or cfg["training"].get("device", "auto"))
    cfg["scenario"]["seed"] = int(seed)
    cfg["evaluation"] = {"interval_steps": 100000, "episodes": 30, "base_seed": 1000000,
                         "test_episodes": 100, "test_base_seed": 2000000}
    strict_merge(cfg["evaluation"], spec.get("evaluation", {}))
    cfg["provenance"] = {"task_file": os.path.relpath(source, ROOT).replace("\\", "/"),
                         "template": os.path.relpath(template, ROOT).replace("\\", "/"), "code_version": version}
    validate(cfg)
    refresh_hashes(cfg)
    return cfg


def validate(cfg, allow_auto=False):
    finite_tree(cfg)
    if cfg["task"]["contract"] != TASK_CONTRACT: raise ValueError("wrong task contract")
    task, env = cfg["task"], cfg["env"]
    if (any(not 0 < task[f"{role}_radius_tolerance_m"] < task[f"{role}_radius_m"]
            for role in ("usv", "auv"))
            or task["usv_radius_m"] <= task["auv_radius_m"]
            or not 0 < task["minimum_hull_margin_m"] < task["auv_radius_m"]
            or not 120 <= task["maximum_angle_gap_degrees"] < 180
            or task["success_hold_seconds"] <= 0
            or not 0 < task["arrival_valid_fraction"] <= 1):
        raise ValueError("invalid dual-ring formation criteria")
    if (env["num_surface_blue"], env["num_submarines"]) != (3, 3):
        raise ValueError("task requires 3 USV + 3 AUV")
    if cfg['ship'].get('allow_reverse') is not False:
        raise ValueError('current task forbids reverse motion for every vessel: ship.allow_reverse must be false; historical tasks require their original source')
    if env["world_size"] != [55., 55.] or (env["dt"], env["max_steps"]) != (.30, 600):
        raise ValueError("fixed benchmark requires 55x55 m and 600 control steps at dt=.30 s")
    reef_names = set()
    for reef in cfg["reefs"]:
        if len(reef["center"]) != 2 or reef["radius"] <= 0 or reef["name"] in reef_names:
            raise ValueError("invalid or duplicate reef")
        reef_names.add(reef["name"])
    if cfg["replay_buffer"]["save_in_checkpoint"] is not False: raise ValueError("replay persistence is disabled")
    if cfg["revision"]["experiment"] != cfg["experiment"]["name"]: raise ValueError("experiment identity mismatch")
    for key in ("batch_size", "n_step_return", "policy_delay", "torch_num_threads"):
        if type(cfg["training"][key]) is not int or cfg["training"][key] <= 0: raise ValueError(f"invalid {key}")
    if not 0 < cfg["training"]["gamma"] < 1: raise ValueError("invalid gamma")
    from .reward import validate_settings
    validate_settings(cfg['reward'])
    if is_team(cfg):
        _validate_team(cfg)
    else:
        _validate_legacy(cfg)
    from .communication import CommunicationNetwork
    from .scene_config import validate_scene
    validate_scene(cfg)
    CommunicationNetwork(env["num_surface_blue"] + env["num_submarines"],
                         cfg["communication"], 0)


def _validate_team(cfg):
    revision = cfg["revision"]
    group = revision["experiment"]
    switches = cfg["mechanisms"]
    names = ("reachable_vo", "low_rank_policy", "anchored_critic")
    expected = dict(zip(names, map(bool, TEAM_PRESETS.get(group, ()))))
    if (not expected or switches != expected or any(type(switches[name]) is not bool for name in names)
            or revision["mask"] != "".join(map(str, TEAM_PRESETS[group]))
            or revision["version"] != TEAM_VERSION or revision["encoder"] != "typed_peer_set"
            or revision["history_length"] != 1 or cfg["critic"]["head_mode"] != "team_scalar"):
        raise ValueError("invalid five-group team contract")
    from .reward import TEAM_SCHEME
    if cfg["reward"].get("scheme") != TEAM_SCHEME:
        raise ValueError("all five groups require the common corrected reward")
    i1, i2, i3 = (cfg[key] for key in ("i1", "i2", "i3"))
    if (i1["method"], i2["method"], i3["method"]) != (
        "reachable_vo_joint_v1", "task_conditioned_low_rank_v1", "anchored_hierarchical_team_v1"
    ):
        raise ValueError("incompatible team mechanism versions")
    if (i1["horizon_seconds"] < cfg["env"]["dt"]
            or not math.isclose(i1["horizon_seconds"] / cfg["env"]["dt"],
                                round(i1["horizon_seconds"] / cfg["env"]["dt"]))):
        raise ValueError("I1 horizon must be a positive number of control intervals")
    integer_keys = ((i1, ("grid_levels", "coordination_passes", "max_candidate_evaluations")),
                    (i2, ("rank", "hyper_width")), (i3, ("rank", "context_width", "branch_width")),
                    (cfg["policy"], ("peer_width",)))
    if any(type(group[key]) is not int or group[key] <= 0 for group, keys in integer_keys for key in keys):
        raise ValueError("invalid team search or network width")
    if i1["grid_levels"] < 3 or i1["grid_levels"] % 2 != 1:
        raise ValueError("I1 grid requires at least three odd-numbered levels")
    if any(i1[key] < 0 for key in ("physical_margin_m", "measurement_margin_m", "wave_margin_m",
                                   "lead_unmeasured_margin_m", "internalization_weight")):
        raise ValueError("invalid I1 margins or loss weight")
    if i1["intervention_threshold"] <= 0 or i2["alpha"] <= 0:
        raise ValueError("invalid intervention threshold or low-rank scale")
    if (set(i3["anchor"]) != {"usv", "auv"}
            or any(len(row) != 2 or any(abs(value) > 1 for value in row) for row in i3["anchor"].values())):
        raise ValueError("I3 requires one normalized F/M anchor per role")
    for widths in (cfg["training"]["hidden_sizes"], i3["mlp_widths"]):
        if len(widths) != 2 or any(type(w) is not int or w <= 0 for w in widths):
            raise ValueError("team actor and MLP critic require two positive hidden widths")
    if cfg["ship"]["dynamics"]["internal_substeps"] != cfg["ship"]["submarine_dynamics"]["internal_substeps"]:
        raise ValueError("joint reachable VO requires aligned role integration substeps")


def _validate_legacy(cfg):
    revision = cfg['revision']
    if (revision.get('encoder') != 'mlp' or type(revision.get('history_length')) is not int
            or revision['history_length'] != 1
            or {'gru_hidden', 'critic_gru_hidden'} & set(revision)):
        raise ValueError('current backbone requires a single-frame MLP without recurrent/GRU components; historical policies require their original source')
    compensation = cfg["mechanisms"].get("peer_delay_compensation", False)
    if type(compensation) is not bool:
        raise ValueError("peer_delay_compensation must be boolean")
    i2 = cfg.get("i2")
    if i2 is not None:
        horizon = i2.get("max_prediction_seconds")
        if type(horizon) not in (int, float) or horizon <= 0:
            raise ValueError("i2.max_prediction_seconds must be positive")
    elif compensation:
        raise ValueError("peer_delay_compensation requires i2 settings")
    safety=cfg['i1']
    from .vo_guidance import METHOD
    if safety.get('method') != METHOD:
        raise ValueError('incompatible I1 method; historical policies require their original source')
    if {'horizon_steps','backup_steps','stop_speed_mps','stop_yaw_rate_rps','candidate_levels'} & set(safety):
        raise ValueError('historical predictive I1 settings cannot be mixed with VO')
    for key in ('margin_m','uncertainty_margin_m'):
        if safety[key]<0:raise ValueError(f'invalid i1.{key}')
    for key in ('activation_distance_m','velocity_epsilon_mps','course_speed_floor_mps',
                'usv_course_gain','auv_course_gain','usv_response_time_s','auv_response_time_s'):
        if safety[key]<=0:raise ValueError(f'invalid i1.{key}')
    for key in ('safety_angle_deg','turning_margin_deg'):
        if not 0<safety[key]<45:raise ValueError(f'invalid i1.{key}')
    if cfg['i3'].get('return_scale',1.)<=0: raise ValueError('i3.return_scale must be positive')
    if cfg['i3']['advantage_clip'] < 0 or not 0 <= cfg['i3']['enhancement_weight'] <= 1:
        raise ValueError('invalid conservative history enhancement bounds')


def refresh_hashes(cfg):
    if is_team(cfg):
        return _refresh_team_hashes(cfg)
    from .history import schema_for_counts
    schema = schema_for_counts(cfg["env"]["num_surface_blue"] + cfg["env"]["num_submarines"], len(cfg["reefs"]))
    from .observation import critic_state_dim
    window_steps = math.ceil(cfg["task"]["success_hold_seconds"] / cfg["env"]["dt"])
    state_dim = critic_state_dim(schema.agent_count, schema.reef_count, window_steps)
    cfg["observation_schema"] = dict(version=schema.version, fields=list(schema.fields), base_obs=schema.base_dim,
        frame_dim=schema.frame_dim, valid_frame_index=schema.base_dim, actor_dim=schema.frame_dim*cfg["revision"]["history_length"],
        critic_dim=state_dim, critic_arrival_window_steps=window_steps,
        age_unit="seconds", physical_time_unit="seconds")
    scenario = {k: v for k, v in cfg["scenario"].items() if k != "seed"}
    task = {k: cfg[k] for k in ("task", "env", "ship", "wave", "communication", "depth", "reefs", "reference")}
    task["scenario"] = scenario
    if "i2" in cfg:
        task["i2"] = cfg["i2"]
    # Reward geometry reads the task's role-specific radius bands.
    radius_bands = {role: [cfg["task"][f"{role}_radius_m"], cfg["task"][f"{role}_radius_tolerance_m"]]
                    for role in ("usv", "auv")}
    reward_identity = dict(parameters=cfg['reward'], gamma=cfg['training']['gamma'], radius_bands=radius_bands)
    cfg["hashes"] = dict(task=digest(task), reward=digest(reward_identity),
        observation=digest({"actor": schema.hash, "critic": ["formation_arrival_v2", state_dim, window_steps]}),
        i1=digest(cfg['i1']),
        architecture=digest({"backbone": {k: cfg["revision"].get(k) for k in ("encoder","history_length","gru_hidden","critic_gru_hidden")},
            "actor": {"mode": "shared_backbone_independent_policy_heads", "input_dim": schema.base_dim,
                      "surface_heads": cfg["env"]["num_surface_blue"],
                      "submarine_heads": cfg["env"]["num_submarines"]},
            "critic": {**cfg["critic"], "state_dim": state_dim}, "hidden_sizes": cfg["training"]["hidden_sizes"],
            "activation": cfg["training"]["activation"]}))
    return cfg["hashes"]


def _refresh_team_hashes(cfg):
    from .team_observation import TeamLayout
    layout = TeamLayout(cfg)
    cfg["observation_schema"] = layout.schema
    scene = {key: cfg[key] for key in ("task", "env", "ship", "wave", "communication", "depth", "reefs", "reference")}
    scene["scenario"] = {key: value for key, value in cfg["scenario"].items() if key != "seed"}
    action = {"units": ["surge_force_N", "yaw_moment_Nm"], "limits": layout.limits.tolist()}
    bands = {role: [cfg["task"][f"{role}_radius_m"], cfg["task"][f"{role}_radius_tolerance_m"]]
             for role in ("usv", "auv")}
    cfg["hashes"] = dict(
        task=digest(scene),
        reward=digest({"parameters": cfg["reward"], "gamma": cfg["training"]["gamma"], "radius_bands": bands}),
        observation=digest(layout.schema),
        action=digest(action),
        schema=digest(cfg["schema"]),
        i1=digest(cfg["i1"]),
        architecture=digest({"version": TEAM_MECHANISM_VERSION, "policy": cfg["policy"],
                             "i2": cfg["i2"], "i3": cfg["i3"], "critic": cfg["critic"],
                             "widths": cfg["training"]["hidden_sizes"], "activation": cfg["training"]["activation"]}),
    )
    return cfg["hashes"]


def code_hash():
    files = [p for folder in ("usv_env", "matd3", "scripts") for p in sorted((ROOT/folder).glob("*.py"))]
    files.append(ROOT/"usv_env"/"vo_batch.cu")
    return digest({str(p.relative_to(ROOT)).replace("\\", "/"): hashlib.sha256(p.read_bytes()).hexdigest() for p in files})


def run_directory(runs_root, experiment, seed, *, team=False):
    presets = TEAM_PRESETS if team else PRESETS
    if experiment not in presets or type(seed) is not int or seed < 0:
        raise ValueError("invalid run identity")
    assembly = assemble_team if team else assemble
    return Path(runs_root or ROOT / assembly()["outputs"]["root"]).expanduser().resolve() / experiment / f"seed{seed}"


load_revision = assemble
