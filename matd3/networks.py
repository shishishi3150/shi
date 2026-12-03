"""Current-frame actors and independent centralized feedforward twin critics."""
from collections.abc import Callable
import math

import torch
from torch import nn

from usv_env.history import schema_for_counts


def _activation_factory(name: str) -> Callable[[], nn.Module]:
    factories = {"relu": nn.ReLU, "elu": nn.ELU, "tanh": nn.Tanh}
    normalized = str(name).strip().lower()
    if normalized not in factories:
        raise ValueError(f"unsupported network activation: {name}")
    return factories[normalized]


def mlp_backbone(input_dim: int, hidden_sizes: list[int], *, activation: str) -> nn.Sequential:
    activation_factory = _activation_factory(activation)
    layers = []
    last = int(input_dim)
    for hidden in hidden_sizes:
        linear = nn.Linear(last, int(hidden))
        nn.init.orthogonal_(linear.weight, gain=math.sqrt(2.0))
        nn.init.zeros_(linear.bias)
        layers.extend((linear, activation_factory()))
        last = int(hidden)
    return nn.Sequential(*layers)


def mlp(input_dim: int, hidden_sizes: list[int], output_dim: int, *,
        activation: str = "relu", output_gain: float = 1.0, output_bias: float = 0.0) -> nn.Sequential:
    net = mlp_backbone(input_dim, hidden_sizes, activation=activation)
    output = nn.Linear(hidden_sizes[-1] if hidden_sizes else input_dim, output_dim)
    nn.init.orthogonal_(output.weight, gain=float(output_gain))
    nn.init.constant_(output.bias, float(output_bias))
    net.append(output)
    return net


class Actor(nn.Module):
    def __init__(self, cfg, limits, cruise, *, heads=1):
        super().__init__()
        training = cfg["training"]
        count = int(cfg["env"]["num_surface_blue"]) + int(cfg["env"]["num_submarines"])
        self.schema = schema_for_counts(count, len(cfg["reefs"]))
        self.num_heads = int(heads)
        if self.num_heads < 1:
            raise ValueError("actor requires at least one policy head")
        self.net = mlp_backbone(self.schema.base_dim, training["hidden_sizes"],
                                activation=training["activation"])
        feature_dim = training["hidden_sizes"][-1] if training["hidden_sizes"] else self.schema.base_dim
        self.heads = nn.ModuleList()
        self.register_buffer("action_limit", torch.as_tensor(limits, dtype=torch.float32).clone())
        normalized_cruise = torch.as_tensor(cruise, dtype=torch.float32)
        if normalized_cruise.shape != (2,) or not (normalized_cruise.abs() < 1).all():
            raise ValueError("cruise action must have two normalized values strictly within actuator bounds")
        for _ in range(self.num_heads):
            head = nn.Linear(feature_dim, 2)
            nn.init.orthogonal_(head.weight, gain=float(training["actor_output_gain"]))
            with torch.no_grad():
                head.bias.copy_(torch.atanh(normalized_cruise))
            self.heads.append(head)

    def normalized(self, obs, head=None):
        """Apply each head to its own local frame along the penultimate (vessel) axis."""
        if obs.ndim not in (2, 3) or obs.shape[-1] != self.schema.frame_dim:
            raise ValueError("actor requires one current local observation frame")
        # The final frame-valid marker is transport metadata, not a feature.
        features = self.net(obs[..., :self.schema.base_dim])
        if head is not None or self.num_heads == 1:
            index = 0 if head is None else head
            if type(index) is not int or not 0 <= index < self.num_heads:
                raise ValueError(f"actor head must be an integer in [0, {self.num_heads})")
            return torch.tanh(self.heads[index](features))
        if obs.shape[-2] != self.num_heads:
            raise ValueError("actor requires one local frame per policy head in deployment order")
        logits = [layer(features.select(-2, index)) for index, layer in enumerate(self.heads)]
        return torch.tanh(torch.stack(logits, dim=-2))

    def forward(self, obs, head=None):
        return self.normalized(obs, head=head) * self.action_limit


class Critic(nn.Module):
    def __init__(self, cfg, state_dim, limits, heads):
        super().__init__()
        self.num_agents = int(cfg["env"]["num_surface_blue"]) + int(cfg["env"]["num_submarines"])
        self.state_dim = int(state_dim)
        training = cfg["training"]
        self.net = mlp(self.state_dim + 2 * self.num_agents,
                       training["hidden_sizes"], heads, activation=training["activation"],
                       output_gain=training["critic_output_gain"], output_bias=training.get("critic_output_bias", 0.0))
        self.register_buffer("limits", torch.as_tensor(limits, dtype=torch.float32).clone())

    def forward(self, state, actions, observation=None):
        # observation is accepted for the common training/oracle interface;
        # the centralized MLP conditions only on current state and joint action.
        batch = state.shape[0]
        if actions.shape != (batch, self.num_agents, 2) or state.shape != (batch, self.state_dim):
            raise ValueError("critic requires the full friendly joint action and matching global state")
        inputs = torch.cat((state, (actions / self.limits).reshape(batch, -1)), -1)
        return self.net(inputs)


def make_actor(cfg, limits, cruise, role):
    from usv_env.config import named_seed
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(named_seed(cfg["training"]["seed"], "actor:" + role))
        count_key = {"surface": "num_surface_blue", "submarine": "num_submarines"}[role]
        return Actor(cfg, limits, cruise, heads=cfg["env"][count_key])
