"""Five-group type-shared MATD3 with a scalar team objective."""

from copy import deepcopy
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from usv_env.config import is_team, named_seed, validate
from usv_env.team_observation import TeamLayout
from .agent import _batch_metric_scalars, _metric_float, frozen, nominal_actions
from .replay_buffer import ReplayBuffer
from .team_networks import make_team_actor, make_team_critic


TEAM_UPDATE_METRICS = (
    "team_q1", "team_q2", "team_critic_loss", "team_critic_grad_norm", "team_td_abs", "mean_target",
    "target_bootstrapped_rows", "exploration_noise", "team_actor_loss", "task_actor_loss",
    "usv_actor_grad_norm", "auv_actor_grad_norm", "i1_internalization_loss", "i1_internalization_grad_norm",
    "i1_internalization_samples", "i1_target_vo_time_s", "i1_actor_vo_time_s",
    "i1_target_intervention", "i1_actor_intervention", "i1_target_fallback", "i1_actor_fallback",
    "i1_target_feasible", "i1_actor_feasible", "i1_target_projection_norm", "i1_actor_projection_norm",
    "i1_target_candidates", "i1_actor_candidates",
    "i2_usv_delta_weight_norm", "i2_auv_delta_weight_norm", "i2_usv_coefficient_abs",
    "i2_auv_coefficient_abs", "i2_usv_same_type_action_std", "i2_auv_same_type_action_std",
    "i3_base_abs", "i3_singles_abs", "i3_pairs_abs", "i3_triples_abs", "i3_cross_abs",
    "i3_gated_cross_abs", "i3_eta",
)


def internalization_loss(raw, safe, limits, active, intervention, feasible, fallback):
    mask = active & intervention & feasible[:, None] & ~fallback[:, None]
    per_vessel = ((raw - safe.detach()) / limits).square().mean(dim=-1)
    count = mask.sum()
    return (per_vessel * mask).sum() / count.clamp_min(1), count


class TeamAgent:
    def __init__(self, env, config):
        validate(config)
        if not is_team(config):
            raise ValueError("team learner requires the formal experiment configuration")
        self.runtime_config = deepcopy(config)
        training = config["training"]
        self.device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                                   if training["device"] == "auto" else training["device"])
        self.layout = TeamLayout(config)
        self.num_surface, self.num_agents = self.layout.surface_count, self.layout.agents
        self.obs_dim, self.state_dim = self.layout.actor_dim, self.layout.critic_dim
        if (env.observation_dim, env.critic_state_dim) != (self.obs_dim, self.state_dim):
            raise ValueError("environment and team learner dimensions differ")
        self.limits = np.asarray(env.agent_action_limits, dtype=np.float32).copy()
        if not np.array_equal(self.limits, self.layout.limits):
            raise ValueError("environment and team learner actuator limits differ")
        self.limits_tensor = self.tensor(self.limits)
        self.cruise = nominal_actions(env)
        self.role_slices = (slice(0, self.num_surface), slice(self.num_surface, self.num_agents))
        self.actors = [make_team_actor(config, self.limits[i], self.cruise[i], role).to(self.device)
                       for role, i in (("surface", 0), ("submarine", self.num_surface))]
        self.surface_actor, self.submarine_actor = self.actors
        self.actor_targets = [deepcopy(actor).requires_grad_(False).eval() for actor in self.actors]
        self.critics = [make_team_critic(config, self.state_dim, self.limits, twin).to(self.device) for twin in (0, 1)]
        self.critic_targets = [deepcopy(critic).requires_grad_(False).eval() for critic in self.critics]
        self.actor_optimizers = [torch.optim.Adam(actor.parameters(), lr=training["actor_lr"]) for actor in self.actors]
        self.critic_parameters = tuple(p for critic in self.critics for p in critic.parameters())
        self.critic_optimizer = torch.optim.Adam(self.critic_parameters, lr=training["critic_lr"])
        self.replay = ReplayBuffer(
            config["replay_buffer"]["capacity"], self.num_agents, self.obs_dim, self.state_dim, 2,
            seed=named_seed(training["seed"], "replay"), n_step_return=training["n_step_return"],
            gamma=training["gamma"], surface_count=self.num_surface, safety_context_dim=self.layout.safety_context_dim,
        )
        self.exploration_rng = np.random.default_rng(named_seed(training["seed"], "exploration"))
        self.target_rng = torch.Generator(device=self.device).manual_seed(named_seed(training["seed"], "target_noise"))
        self.global_env_steps = self.update_steps = self.actor_updates = self.episodes_completed = 0
        self.i1_enabled = config["mechanisms"]["reachable_vo"]
        self.i3_enabled = config["mechanisms"]["anchored_critic"]
        self.projector = None
        self.i1_backend = "numba_cpu" if self.i1_enabled else "identity"
        self.eager_only = True
        self.last_target = self.last_sample_indices = None

    def tensor(self, value):
        return torch.as_tensor(value, dtype=torch.float32, device=self.device)

    def sigma(self):
        training = self.runtime_config["training"]
        fraction = np.clip((self.global_env_steps - training["random_warmup_env_steps"])
                           / training["exploration_decay_steps"], 0, 1)
        return training["exploration_noise_start"] + fraction * (
            training["exploration_noise_end"] - training["exploration_noise_start"])

    def random_actions(self):
        if self.exploration_rng.random() < .5:
            raw = self.exploration_rng.uniform(-1., 1., self.cruise.shape)
        else:
            raw = np.clip(self.cruise + self.exploration_rng.normal(0., .20, self.cruise.shape), -1., 1.)
        return (raw * self.limits).astype(np.float32)

    def joint_normalized(self, obs, *, targets=False):
        actors = self.actor_targets if targets else self.actors
        return torch.cat([actor.normalized(obs[:, group]) for actor, group in zip(actors, self.role_slices)], dim=1)

    def act(self, obs, explore=False):
        observations = np.asarray(obs, dtype=np.float32)
        if observations.shape != (self.num_agents, self.obs_dim) or not np.isfinite(observations).all():
            raise ValueError("invalid team policy observation")
        with torch.no_grad():
            normalized = self.joint_normalized(self.tensor(observations)[None])[0].cpu().numpy()
        if explore:
            normalized += self.exploration_rng.normal(0., self.sigma(), normalized.shape)
        return (np.clip(normalized, -1., 1.) * self.limits).astype(np.float32)

    def add_transition(self, obs, state, actions, rewards, next_obs, next_state, info, active=None, next_active=None,
                       current_context=None, next_context=None, nominal_actions=None):
        mask = np.ones(self.num_agents, np.float32) if active is None else np.asarray(active, np.float32)
        if next_active is not None and not np.array_equal(mask, next_active):
            raise ValueError("team replay requires fixed activity within an episode")
        if info.terminal_observation is not None:
            next_obs = info.terminal_observation
        if info.terminal_state is not None:
            next_state = info.terminal_state
        detail = info.safety_diagnostics
        changes = detail.get("projection_norm", np.zeros(self.num_agents))
        intervention = detail.get("intervention", np.zeros(self.num_agents))
        projection = np.array([*changes, *intervention, bool(detail.get("final_feasible", False)),
                               bool(detail.get("fallback", False)), detail.get("candidate_evaluations", 0),
                               detail.get("minimum_predicted_clearance_m", 0.)], dtype=np.float32)
        self.replay.add(
            obs, state, actions, rewards, next_obs, next_state, terminated=info.terminated,
            truncated=info.truncated, timeout=info.timeout, terminal_reason=info.terminal_reason,
            agent_active_mask=mask, surface_active=mask[:self.num_surface], nominal_action=nominal_actions,
            downstream_reward=float(np.mean(rewards * mask)),
            safety_context=current_context["safety_context"], next_safety_context=next_context["safety_context"],
            projection=projection,
        )
        self.global_env_steps += 1

    def _project(self, context, actions):
        if self.projector is None:
            from usv_env.reachable_vo import get_projector
            self.projector = get_projector(self.runtime_config)
        result = self.projector.project_batch(context, actions.detach().cpu().numpy())
        if not np.isfinite(result.actions).all() or not np.isfinite(result.changes).all():
            raise FloatingPointError("reachable VO returned nonfinite actions or intervention labels")
        return self.tensor(result.actions), result

    def _projection_metrics(self, result, prefix):
        labels = ("vo_time_s", "intervention", "fallback", "feasible", "projection_norm", "candidates")
        if result is None:
            return {f"i1_{prefix}_{label}": 0. for label in labels}
        values = (result.seconds,
                  np.mean(result.changes > self.runtime_config["i1"]["intervention_threshold"]),
                  np.mean(result.fallback), np.mean(result.feasible), np.mean(result.changes), np.mean(result.candidates))
        return {f"i1_{prefix}_{label}": float(value) for label, value in zip(labels, values)}

    @torch.no_grad()
    def targets(self, sample):
        training = self.runtime_config["training"]
        target = self.tensor(sample["team_returns"]).clone()
        batch = len(target)
        if (target.shape != (batch, 1) or sample["bootstrap_masks"].shape != (batch, 1)
                or sample["bootstrap_discounts"].shape != (batch, 1)):
            raise ValueError("team returns, bootstrap masks and discounts must be [B,1]")
        rows = np.flatnonzero(sample["bootstrap_masks"][:, 0] > 0.)
        projection = None
        if len(rows):
            endpoint = self.tensor(sample["next_obs"][rows])
            states = self.tensor(sample["next_states"][rows])
            raw = self.joint_normalized(endpoint, targets=True)
            noise = training["target_policy_noise"] * torch.randn(
                raw.shape, device=self.device, generator=self.target_rng)
            normalized = (raw + noise.clamp(-training["target_noise_clip"], training["target_noise_clip"])).clamp(-1., 1.)
            commands = normalized * self.limits_tensor * endpoint[..., :1]
            if self.i1_enabled:
                commands, projection = self._project(sample["next_safety_contexts"][rows], commands)
            values = torch.minimum(*(critic(states, commands) for critic in self.critic_targets))
            if values.shape != (len(rows), 1):
                raise ValueError("target twins must return team scalars")
            indices = torch.as_tensor(rows, device=self.device)
            target[indices] += self.tensor(sample["bootstrap_discounts"][rows]) * values
        return target, dict(target_bootstrapped_rows=len(rows), **self._projection_metrics(projection, "target"))

    def _critic_step(self, state, action, target):
        training = self.runtime_config["training"]
        metrics = {}
        if self.i3_enabled:
            parts = self.critics[0].components(state, action)
            q1 = self.critics[0].total(parts)
            for name, value in parts.items():
                metrics["i3_" + name + ("" if name == "eta" else "_abs")] = _metric_float(value.abs().mean())
        else:
            q1 = self.critics[0](state, action)
        q2 = self.critics[1](state, action)
        if q1.shape != target.shape or q2.shape != target.shape or target.shape != (len(state), 1):
            raise ValueError("team Critic outputs and target must be [B,1]")
        errors = (q1 - target, q2 - target)
        loss = (F.smooth_l1_loss(q1, target) + F.smooth_l1_loss(q2, target)
                if training["use_huber_loss"] else sum(error.square().mean() for error in errors))
        self.critic_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad = nn.utils.clip_grad_norm_(self.critic_parameters, training["grad_clip_norm"], error_if_nonfinite=True)
        self.critic_optimizer.step()
        return dict(**metrics, team_q1=_metric_float(q1.mean()), team_q2=_metric_float(q2.mean()),
                    team_critic_loss=_metric_float(loss), team_critic_grad_norm=_metric_float(grad),
                    team_td_abs=_metric_float((errors[0].abs().mean() + errors[1].abs().mean()) / 2.))

    def _actor_step(self, obs, state, sample):
        training = self.runtime_config["training"]
        active = self.tensor(sample["agent_active_mask"]) > .5
        normalized = self.joint_normalized(obs)
        raw = normalized * self.limits_tensor * active[..., None]
        projection = None
        labels, supervision = 0, raw.new_zeros(())
        if self.i1_enabled:
            safe, projection = self._project(sample["safety_contexts"], raw)
            threshold = self.runtime_config["i1"]["intervention_threshold"]
            supervision, labels = internalization_loss(
                raw, safe, self.limits_tensor, active,
                self.tensor(projection.changes) > threshold,
                self.tensor(projection.feasible) > .5, self.tensor(projection.fallback) > .5,
            )
            action = raw + (safe - raw).detach()
        else:
            action = raw
        actors = tuple(p for actor in self.actors for p in actor.parameters())
        if self.i1_enabled and bool(labels):
            int_grad = torch.autograd.grad(supervision, actors, retain_graph=True, allow_unused=True)
            int_norm = torch.stack([g.detach().norm() for g in int_grad if g is not None]).norm()
        else:
            int_norm = raw.new_zeros(())
        for optimizer in self.actor_optimizers:
            optimizer.zero_grad(set_to_none=True)
        with frozen([self.critics[0]]):
            task_loss = -self.critics[0](state, action).mean()
            loss = task_loss + self.runtime_config["i1"]["internalization_weight"] * supervision
            loss.backward()
        metrics = dict(
            **self._projection_metrics(projection, "actor"), team_actor_loss=_metric_float(loss.detach()),
            task_actor_loss=_metric_float(task_loss.detach()),
            i1_internalization_loss=_metric_float(supervision.detach()),
            i1_internalization_grad_norm=_metric_float(int_norm),
            i1_internalization_samples=int(labels),
        )
        for role, actor, optimizer, group in zip(("usv", "auv"), self.actors, self.actor_optimizers, self.role_slices):
            norm = nn.utils.clip_grad_norm_(actor.parameters(), training["grad_clip_norm"], error_if_nonfinite=True)
            metrics[role + "_actor_grad_norm"] = _metric_float(norm)
            if actor.adapter is not None:
                with torch.no_grad():
                    coefficient, weight_norm = actor.adapter.statistics(obs[:, group, self.layout.task_slice])
                    metrics[f"i2_{role}_coefficient_abs"] = _metric_float(coefficient)
                    metrics[f"i2_{role}_delta_weight_norm"] = _metric_float(weight_norm)
                    deviation = normalized[:, group].std(dim=1, unbiased=False).mean()
                    metrics[f"i2_{role}_same_type_action_std"] = _metric_float(deviation)
            optimizer.step()
        with torch.no_grad():
            for current, target in zip(self.actors + self.critics, self.actor_targets + self.critic_targets):
                for parameter, delayed in zip(current.parameters(), target.parameters()):
                    delayed.lerp_(parameter, training["tau"])
        self.actor_updates += 1
        return metrics

    @_batch_metric_scalars
    def update(self):
        started = time.perf_counter()
        training = self.runtime_config["training"]
        if len(self.replay) < training["batch_size"]:
            return None
        sample = self.replay.sample_uniform(training["batch_size"], for_update=True)
        self.last_sample_indices = sample["indices"]
        obs, state, action = (self.tensor(sample[key]) for key in ("obs", "states", "actions"))
        target, metrics = self.targets(sample)
        self.last_target = target.detach()
        metrics["mean_target"] = _metric_float(target.mean())
        metrics["exploration_noise"] = self.sigma()
        metrics.update(self._critic_step(state, action, target))
        self.update_steps += 1
        if self.update_steps % training["policy_delay"] == 0:
            metrics.update(self._actor_step(obs, state, sample))
        metrics["team_update_seconds"] = time.perf_counter() - started
        return metrics
