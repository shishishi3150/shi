"""Atomic inference policies and version-separated Actor warm starts."""
from copy import deepcopy
from pathlib import Path
import os
import random
import uuid

import numpy as np
import torch

from usv_env.config import TASK_CONTRACT, TEAM_VERSION, VERSION, is_team, validate, refresh_hashes
from .networks import make_actor

POLICY_FORMAT = "shi_actor_policy"


def _encode(value):
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            raise TypeError("object arrays are not allowed in a policy")
        return {"__ndarray__": torch.from_numpy(np.ascontiguousarray(value).copy().view(np.uint8).reshape(-1)),
                "dtype": value.dtype.str, "shape": list(value.shape)}
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: _encode(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_encode(item) for item in value)
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"unsupported policy value: {type(value)}")


def _decode(value):
    if isinstance(value, dict):
        if "__ndarray__" in value:
            dtype = np.dtype(value["dtype"])
            if dtype.hasobject:
                raise ValueError("object arrays are not allowed in a policy")
            return np.frombuffer(value["__ndarray__"].cpu().numpy().tobytes(), dtype=dtype).reshape(value["shape"]).copy()
        return {key: _decode(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_decode(item) for item in value)
    return value


def atomic_save(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        torch.save(_encode(payload), temporary)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def read(path, *, legacy=None):
    """Read and validate the small policy payload; historical task formats fail explicitly."""
    raw = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(raw, dict) or raw.get("format") != POLICY_FORMAT:
        raise ValueError("historical or unsupported checkpoint format; retrain for the current LOS scene")
    payload = _decode(raw)
    version = payload.get("schema")
    if payload.get("task_contract") != TASK_CONTRACT or version not in (VERSION, TEAM_VERSION):
        raise ValueError("historical policy task contract or observation schema differs; use its original source or retrain")
    team = version == TEAM_VERSION
    if legacy is not None and legacy == team:
        mode = "omit --legacy" if team else "pass --legacy to view this historical policy"
        raise ValueError(f"policy mechanism version differs from the requested entry point; {mode}")
    expected = {"format", "schema", "task_contract", "runtime_config", "actors", "limits", "cruise", "global_env_steps", "metadata"}
    if team:
        expected.add("actor_targets")
    if set(payload) != expected:
        raise ValueError("policy payload contains unsupported or missing fields")
    config = payload["runtime_config"]
    if team != is_team(config) or config["revision"]["version"] != version:
        raise ValueError("policy mechanism version does not match its runtime configuration")
    validate(config)
    stored_hashes = deepcopy(config["hashes"])
    if refresh_hashes(config) != stored_hashes:
        raise ValueError("task/reward/schema/architecture hash mismatch")
    return payload


def global_rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_global_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def save_policy(agent, path, metadata=None):
    config = deepcopy(agent.runtime_config)
    team = is_team(config)
    actors = [{key: value.detach().cpu() for key, value in actor.state_dict().items()} for actor in agent.actors]
    payload = dict(format=POLICY_FORMAT, schema=TEAM_VERSION if team else VERSION, task_contract=TASK_CONTRACT,
                   runtime_config=config, actors=actors, limits=agent.limits, cruise=agent.cruise,
                   global_env_steps=agent.global_env_steps, metadata=metadata or {})
    if team:
        payload["actor_targets"] = [
            {key: value.detach().cpu() for key, value in actor.state_dict().items()} for actor in agent.actor_targets
        ]
    atomic_save(payload, path)


class InferencePolicy:
    def __init__(self, payload, device="cpu"):
        self.runtime_config = deepcopy(payload["runtime_config"])
        config = self.runtime_config
        if device in (None, "auto"):
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.num_surface = int(config["env"]["num_surface_blue"])
        self.num_agents = self.num_surface + int(config["env"]["num_submarines"])
        self.obs_dim = config["observation_schema"]["actor_dim"]
        self.global_env_steps = int(payload["global_env_steps"])
        self.limits, self.cruise = np.asarray(payload["limits"], np.float32), np.asarray(payload["cruise"], np.float32)
        if self.limits.shape != (self.num_agents, 2) or self.cruise.shape != self.limits.shape:
            raise ValueError("policy physical action dimensions differ from the saved task")
        if not np.isfinite(self.limits).all() or not np.isfinite(self.cruise).all() or np.any(self.limits <= 0):
            raise ValueError("policy physical action values must be finite with positive limits")
        if len(payload["actors"]) != 2:
            raise ValueError("policy requires one actor module for each friendly role")
        builder = make_actor
        if is_team(config):
            from .team_networks import make_team_actor
            builder = make_team_actor
            if len(payload["actor_targets"]) != 2:
                raise ValueError("team policy requires both Actor target modules")
        self.actors = [builder(config, self.limits[index], self.cruise[index], role).to(self.device)
                       for index, role in ((0, "surface"), (self.num_surface, "submarine"))]
        for i, (actor, state) in enumerate(zip(self.actors, payload["actors"])):
            try:
                if is_team(config):
                    actor.load_state_dict(payload["actor_targets"][i], strict=True)
                actor.load_state_dict(state, strict=True)
            except RuntimeError as error:
                raise ValueError("historical or incompatible policy network dimensions; retrain for the current LOS scene") from error
            actor.eval()
        self.surface_actor, self.submarine_actor = self.actors

    def act(self, obs, explore=False):
        if explore:
            raise ValueError("deployment policy has no exploration")
        observation = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        if observation.shape != (self.num_agents, self.obs_dim) or not torch.isfinite(observation).all():
            raise ValueError("policy observation differs from the saved current-frame schema")
        with torch.no_grad():
            surface = self.surface_actor(observation[:self.num_surface])
            submarine = self.submarine_actor(observation[self.num_surface:])
            actions = torch.cat((surface, submarine), 0)
        return np.clip(actions.cpu().numpy(), -self.limits, self.limits).astype(np.float32)


def load_policy(path, device="cpu", *, legacy=None):
    payload = read(path, legacy=legacy)
    return InferencePolicy(payload, device), payload
