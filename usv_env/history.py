"""Receiver-local frame schema with a shared reference point and delivered peer state."""
from dataclasses import dataclass
from collections import deque
from functools import cached_property, lru_cache
import hashlib
import json
import numpy as np

OBSERVATION_VERSION = "cooperative_reference_peer_reefs_v2"


@dataclass(frozen=True)
class ObservationSchema:
    agent_count: int
    reef_count: int
    version: str = OBSERVATION_VERSION
    base_fields: tuple = ("active", "surface", "submarine", "surge", "sway", "yaw_rate", "heading_sin", "heading_cos",
        "reference_x", "reference_y")
    peer_fields: tuple = ("active", "surface", "surfaced", "x", "y", "vx", "vy", "fresh", "age_seconds")
    @cached_property
    def context_fields(self):
        return (("boundary_left", "boundary_right", "boundary_bottom", "boundary_top")
                + tuple(f"reef_{i}_{field}" for i in range(self.reef_count)
                        for field in ("x", "y", "clearance"))
                + ("previous_surge", "previous_yaw", "remaining_time"))

    @cached_property
    def fields(self):
        peers = self.agent_count - 1
        return (self.base_fields + tuple(f"peer_{i}.{name}" for i in range(peers) for name in self.peer_fields)
                + self.context_fields + ("time_seconds",)
                + tuple(f"receiver_{i}" for i in range(self.agent_count))
                + tuple(f"peer_{i}.message_valid" for i in range(peers))
                + tuple(f"peer_{i}.sender_id" for i in range(peers)))

    @cached_property
    def field_indices(self): return {name: i for i, name in enumerate(self.fields)}

    def index(self, name):
        try: return self.field_indices[name]
        except KeyError: raise ValueError(f'{name!r} is not in observation schema') from None
    @property
    def base_dim(self): return len(self.fields)
    @property
    def sensor_dim(self): return len(self.base_fields) + (self.agent_count-1)*len(self.peer_fields) + len(self.context_fields)
    @property
    def frame_dim(self): return self.base_dim + 1
    @property
    def hash(self): return hashlib.sha256(json.dumps([self.version, self.fields, "frame_valid"]).encode()).hexdigest()
    def peer(self, index):
        start = self.index(f"peer_{index}.active")
        return slice(start, start + len(self.peer_fields))


@lru_cache(maxsize=16)
def schema_for_counts(agent_count, reef_count):
    if not 2 <= int(agent_count) <= 6: raise ValueError("supported agent counts: 2..6")
    return ObservationSchema(agent_count=int(agent_count), reef_count=int(reef_count))


class HistoryEnv:
    """Local frame adapter; current production uses one frame without memory.

    The historical class name and explicit multi-frame utility remain for
    schema/safety diagnostics. Current training config rejects history > 1.
    """
    def __init__(self, env, history_length=1, episode_limit=None):
        self.env, self.history_length = env, int(history_length)
        self.episode_limit = episode_limit
        self.frames = deque(maxlen=self.history_length)
        self.preencoded = getattr(env, "team_layout", None) is not None
        self.schema = env.team_layout if self.preencoded else env.observation_schema
        self.frame_dim = self.schema.actor_dim if self.preencoded else self.schema.frame_dim
        self.observation_dim = self.frame_dim * self.history_length

    def __getattr__(self, name):
        env = self.__dict__.get("env")
        if env is None: raise AttributeError(name)
        return getattr(env, name)

    @property
    def observation_schema(self): return self.schema

    def _push(self, original):
        if self.preencoded:
            self.frames.append(original)
            return self.current_observation()
        schema, count = self.schema, self.env.num_friendly
        frame = np.zeros((count, schema.frame_dim), np.float32)
        frame[:, :schema.sensor_dim] = original
        frame[:, schema.index("time_seconds")] = self.step_count * self.dt
        for receiver in range(count):
            frame[receiver, schema.index(f"receiver_{receiver}")] = 1.
            for block, sender in enumerate(i for i in range(count) if i != receiver):
                packet = self.communication.cache.get((receiver, sender))
                frame[receiver, schema.index(f"peer_{block}.sender_id")] = sender / max(count - 1, 1)
                frame[receiver, schema.index(f"peer_{block}.message_valid")] = float(packet is not None)
                if packet is None: frame[receiver, schema.peer(block)] = 0.
                else: frame[receiver, schema.index(f"peer_{block}.age_seconds")] = max(0, self.step_count - packet.send_step) * self.dt
        frame[:, -1] = 1.
        if not np.isfinite(frame).all(): raise ValueError("nonfinite observation")
        self.frames.append(frame)
        return self.current_observation()

    def current_observation(self):
        return np.stack(tuple(self.frames), axis=1).reshape(self.env.num_friendly, -1).copy()

    def reset(self, *args, **kwargs):
        obs, state = self.env.reset(*args, **kwargs)
        self.frames.clear()
        self.frames.extend(np.zeros((self.env.num_friendly, self.frame_dim), np.float32) for _ in range(self.history_length - 1))
        return self._push(obs), state

    def step(self, actions):
        obs, state, reward, done, info = self.env.step(actions)
        history = self._push(obs)
        if not done and self.episode_limit is not None and self.step_count >= self.episode_limit:
            done = True
            info.terminated, info.truncated, info.timeout = False, True, False
            info.terminal_reason = ""
            info.reward_terms.update(terminated=False, truncated=True, timeout_flag=False, bootstrap_mask=1.)
            self.env._episode_done = True
        if done:
            info.terminal_observation, info.terminal_state = history.copy(), state.copy()
        return history, state, reward, done, info

    def fork(self):
        from copy import deepcopy
        return deepcopy(self)

    def close(self): self.env.close()
