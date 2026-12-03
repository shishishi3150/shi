"""Type-shared single-head policies and the two scalar team Critic structures."""

import torch
from torch import nn
from torch.nn import functional as F

from usv_env.config import named_seed
from usv_env.team_observation import PEER_FIELDS, TASK_FIELDS, TeamLayout
from .networks import mlp, mlp_backbone


class LowRankAdapter(nn.Module):
    def __init__(self, inputs, outputs, settings, activation):
        super().__init__()
        rank = settings["rank"]
        self.alpha = settings["alpha"]
        self.u = nn.Parameter(torch.empty(outputs, rank))
        self.v = nn.Parameter(torch.empty(rank, inputs))
        nn.init.normal_(self.u, std=.05)
        nn.init.normal_(self.v, std=.05)
        self.hyper = mlp(len(TASK_FIELDS), [settings["hyper_width"]], rank, activation=activation)
        nn.init.zeros_(self.hyper[-1].weight)
        nn.init.zeros_(self.hyper[-1].bias)

    def coefficients(self, z):
        return torch.tanh(self.hyper(z))

    def forward(self, features, z):
        return self.alpha * F.linear(F.linear(features, self.v) * self.coefficients(z), self.u)

    def statistics(self, z):
        coefficients = self.coefficients(z)
        gram = (self.u.T @ self.u) * (self.v @ self.v.T)
        frobenius = self.alpha * ((coefficients @ gram * coefficients).sum(dim=-1).clamp_min(0.)).sqrt()
        return coefficients.abs().mean(), frobenius.mean()


class TeamActor(nn.Module):
    def __init__(self, cfg, limits, cruise, role):
        super().__init__()
        self.layout = TeamLayout(cfg)
        training = cfg["training"]
        peer_width = cfg["policy"]["peer_width"]
        self.peer_net = mlp_backbone(len(PEER_FIELDS), [peer_width], activation=training["activation"])
        self.net = mlp_backbone(self.layout.task_slice.stop + 2 * (peer_width + 1),
                                training["hidden_sizes"], activation=training["activation"])
        self.head = nn.Linear(training["hidden_sizes"][-1], 2)
        nn.init.orthogonal_(self.head.weight, gain=training["actor_output_gain"])
        self.register_buffer("action_limit", torch.as_tensor(limits, dtype=torch.float32).clone())
        normalized = torch.as_tensor(cruise, dtype=torch.float32)
        if normalized.shape != (2,) or not bool((normalized.abs() < 1.).all()):
            raise ValueError("invalid cruise equilibrium for the team actuator head")
        with torch.no_grad():
            self.head.bias.copy_(torch.atanh(normalized))
        self.adapter = None
        if cfg["mechanisms"]["low_rank_policy"]:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(named_seed(training["seed"], "team_actor_adapter:" + role))
                self.adapter = LowRankAdapter(*training["hidden_sizes"], cfg["i2"], training["activation"])

    def _local_features(self, obs):
        layout = self.layout
        if obs.ndim < 2 or obs.shape[-1] != layout.actor_dim:
            raise ValueError("team actor requires receiver-local observations")
        peers = obs[..., layout.peer_slice].reshape(*obs.shape[:-1], layout.peer_count, len(PEER_FIELDS))
        valid, surface = peers[..., :1] > .5, peers[..., 1:2] > .5
        encoded = self.peer_net(torch.where(valid, peers, torch.zeros_like(peers)))
        pooled = []
        for mask in (valid & surface, valid & ~surface):
            count = mask.sum(dim=-2)
            pooled.extend(((encoded * mask).sum(dim=-2) / count.clamp_min(1), count / layout.peer_count))
        return torch.cat((obs[..., :layout.task_slice.stop], *pooled), dim=-1)

    def normalized(self, obs):
        inputs = self._local_features(obs)
        hidden = self.net[1](self.net[0](inputs))
        features = self.net[2](hidden)
        if self.adapter is not None:
            features = features + self.adapter(hidden, obs[..., self.layout.task_slice])
        return torch.tanh(self.head(self.net[3](features)))

    def forward(self, obs):
        return self.normalized(obs) * self.action_limit


def make_team_actor(config, limits, cruise, role):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(named_seed(config["training"]["seed"], "team_actor_shared:" + role))
        return TeamActor(config, limits, cruise, role)


class TeamMLPCritic(nn.Module):
    def __init__(self, config, state_dim, limits):
        super().__init__()
        self.state_dim = state_dim
        self.agents = len(limits)
        training = config["training"]
        self.register_buffer("limits", torch.as_tensor(limits, dtype=torch.float32).clone())
        self.net = mlp(state_dim + 2 * self.agents, config["i3"]["mlp_widths"], 1, activation=training["activation"],
                       output_gain=training["critic_output_gain"], output_bias=training["critic_output_bias"])

    def forward(self, state, actions):
        if state.shape != (len(actions), self.state_dim) or actions.shape != (len(state), self.agents, 2):
            raise ValueError("team Critic requires joint state and physical actions")
        return self.net(torch.cat((state, (actions / self.limits).flatten(1)), dim=-1))


class RingInteractions(nn.Module):
    def __init__(self, context_dim, vessel_dim, settings, activation, output_gain):
        super().__init__()
        rank, width = settings["rank"], settings["branch_width"]
        inputs = context_dim + vessel_dim + 2
        self.single = mlp(inputs, [width], 1, activation=activation, output_gain=output_gain)
        self.factor = mlp(inputs, [width], rank, activation=activation)
        self.pair_weight = mlp(context_dim + 2 * vessel_dim, [width], rank,
                               activation=activation, output_gain=output_gain)
        self.triple_weight = nn.Linear(context_dim, rank, bias=False)
        nn.init.orthogonal_(self.triple_weight.weight, gain=output_gain)
        self.cross_factor = mlp(context_dim + 6, [width], rank, activation=activation)
        self.register_buffer("pairs", torch.triu_indices(3, 3, offset=1), persistent=False)

    def forward(self, context, tokens, actions, anchors):
        own_state = torch.cat((context[:, None].expand(-1, 3, -1), tokens), dim=-1)
        base = torch.cat((own_state, anchors), dim=-1)
        inputs = torch.cat((own_state, actions), dim=-1)
        singles = (self.single(inputs) - self.single(base)).squeeze(-1)
        factors = self.factor(inputs) - self.factor(base)
        i, j = self.pairs
        left, right = tokens[:, i], tokens[:, j]
        pair_context = torch.cat((context[:, None].expand(-1, 3, -1), left + right, (left - right).abs()), dim=-1)
        pairs = (self.pair_weight(pair_context) * factors[:, i] * factors[:, j]).sum(dim=-1)
        triple = (self.triple_weight(context) * factors.prod(dim=1)).sum(dim=-1, keepdim=True)
        cross = (self.cross_factor(torch.cat((context, actions.flatten(1)), dim=-1))
                 - self.cross_factor(torch.cat((context, anchors.flatten(1)), dim=-1)))
        return singles, pairs, triple, cross


class AnchoredTeamCritic(nn.Module):
    def __init__(self, config, state_dim, limits):
        super().__init__()
        self.layout = TeamLayout(config)
        self.state_dim = state_dim
        settings, training = config["i3"], config["training"]
        width, rank = settings["context_width"], settings["rank"]
        activation, gain = training["activation"], training["critic_output_gain"]
        self.register_buffer("limits", torch.as_tensor(limits, dtype=torch.float32).clone())
        self.register_buffer("anchors", torch.tensor([settings["anchor"]["usv"]] * 3 + [settings["anchor"]["auv"]] * 3))
        self.context = mlp_backbone(state_dim, [width, width], activation=activation)
        self.baseline = mlp(width, [], 1, activation=activation, output_gain=gain,
                            output_bias=training["critic_output_bias"])
        self.rings = nn.ModuleList([RingInteractions(width, 12, settings, activation, gain) for _ in range(2)])
        self.cross_weight = nn.Linear(width, rank, bias=False)
        nn.init.orthogonal_(self.cross_weight.weight, gain=gain)
        b_width = self.layout.bottleneck_slice.stop - self.layout.bottleneck_slice.start
        self.gate = mlp(b_width, [32], 1, activation=activation, output_gain=gain)

    def components(self, state, physical_actions):
        batch = len(state)
        if state.shape != (batch, self.state_dim) or physical_actions.shape != (batch, self.layout.agents, 2):
            raise ValueError("anchored Critic requires joint state and physical actions")
        context = self.context(state)
        tokens = torch.cat((state[:, :54].reshape(batch, 6, 9),
                            state[:, self.layout.previous_slice].reshape(batch, 6, 2),
                            state[:, self.layout.action_valid_slice, None]), dim=-1)
        anchors = self.anchors.expand(batch, -1, -1)
        actions = torch.where(tokens[..., :1] > .5, physical_actions / self.limits, anchors)
        surface = self.rings[0](context, tokens[:, :3], actions[:, :3], anchors[:, :3])
        submarine = self.rings[1](context, tokens[:, 3:], actions[:, 3:], anchors[:, 3:])
        cross = (self.cross_weight(context) * surface[3] * submarine[3]).sum(dim=-1, keepdim=True)
        eta = torch.sigmoid(self.gate(state[:, self.layout.bottleneck_slice]))
        return dict(base=self.baseline(context), singles=torch.cat((surface[0], submarine[0]), dim=1),
                    pairs=torch.stack((surface[1], submarine[1]), dim=1),
                    triples=torch.cat((surface[2], submarine[2]), dim=1), cross=cross, eta=eta, gated_cross=eta * cross)

    @staticmethod
    def total(parts):
        return (parts["base"] + parts["singles"].sum(1, keepdim=True) + parts["pairs"].sum((1, 2))[:, None]
                + parts["triples"].sum(1, keepdim=True) + parts["gated_cross"])

    def forward(self, state, actions):
        return self.total(self.components(state, actions))


def make_team_critic(config, state_dim, limits, twin):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(named_seed(config["training"]["seed"], "team_critic", twin))
        implementation = AnchoredTeamCritic if config["mechanisms"]["anchored_critic"] else TeamMLPCritic
        return implementation(config, state_dim, limits)
