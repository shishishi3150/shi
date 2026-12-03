"""Twin-critic objective and fixed-shape CUDA graph for the training loop."""
import math
from warnings import warn

import torch
from torch import nn

from .networks import Critic


def _capture_signature(critics, inputs, use_huber):
    if (any(type(critic) is not Critic for critic in critics) or torch.is_autocast_enabled()
            or any(getattr(nn.modules.module, name, None) for name in (
                '_global_forward_pre_hooks', '_global_forward_hooks', '_global_backward_pre_hooks', '_global_backward_hooks'))):
        return None
    modules = tuple(m for critic in critics for m in critic.modules())
    native_types = (Critic, nn.Sequential, nn.Linear, nn.ReLU, nn.ELU, nn.Tanh)
    if any(type(m) not in native_types or "forward" in vars(m) or m._forward_hooks or m._forward_pre_hooks
           or m._backward_hooks or m._backward_pre_hooks for m in modules):
        return None
    tensors = tuple(t for m in modules for t in (*m._parameters.values(), *m._buffers.values())
                    if t is not None)
    if any(t._backward_hooks or getattr(t, "_post_accumulate_grad_hooks", None) for t in tensors):
        return None
    # An optimizer updates storage in place. Replaced/frozen parameters and
    # buffers require eager execution even when the batch shapes still match.
    bindings = tuple((id(t), t.data_ptr(), t.requires_grad) for t in tensors)
    return modules, bindings, use_huber, tuple((t.shape, t.dtype, t.device) for t in inputs)


def critic_objective(critics, state, actions, observation, target, active, use_huber):
    predicted = [critic(state, actions, observation) for critic in critics]
    count = active.sum().clamp_min(1.0)
    if use_huber:
        errors = [nn.functional.smooth_l1_loss(q, target, reduction="none") for q in predicted]
    else:
        errors = [(q - target).square() for q in predicted]
    loss = sum((error * active).sum() / count for error in errors)
    td = sum(((q - target).detach().abs() * active).sum() for q in predicted) / (2 * count)
    return loss, predicted[0].detach().mean(), predicted[1].detach().mean(), td


def target_statistics(critic_pairs, state, actions, observation):
    predictions = [[critic(state, actions, observation) for critic in pair] for pair in critic_pairs]
    value = torch.cat([torch.minimum(*pair) for pair in predictions], -1)
    return value, value.mean(), tuple(tuple(q.mean() for q in pair) for pair in predictions)


def _copy_tensors(destinations, sources):
    if hasattr(torch, "_foreach_copy_"):
        torch._foreach_copy_(destinations, sources)
    else:
        for destination, source in zip(destinations, sources):
            destination.copy_(source)


class _CapturedTargets:
    def __init__(self, critic_pairs, inputs):
        self.inputs = tuple(t.detach().clone() for t in inputs)
        stream = torch.cuda.Stream(device=inputs[0].device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                target_statistics(critic_pairs, *self.inputs, None)
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.outputs = target_statistics(critic_pairs, *self.inputs, None)

    def predict(self, inputs):
        _copy_tensors(self.inputs, inputs)
        self.graph.replay()
        return self.outputs


class _CapturedObjective:
    def __init__(self, critics, inputs, use_huber, max_norm=None):
        self.parameters = tuple(p for critic in critics for p in critic.parameters() if p.requires_grad)
        self.inputs = tuple(t.detach().clone() for t in inputs)
        self.max_norm = max_norm
        if max_norm is not None and len({(p.device, p.dtype) for p in self.parameters}) != 1:
            raise RuntimeError('captured clipping requires gradients on one device with one dtype')
        state, actions, target, active = self.inputs

        def forward():
            return critic_objective(critics, state, actions, None, target, active, use_huber)

        # Prime cuBLAS and capture both graphs on the same stream. Warmup uses
        # autograd.grad so parameters, .grad and the optimizer are untouched.
        stream = torch.cuda.Stream(device=state.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                torch.autograd.grad(forward()[0], self.parameters)
        torch.cuda.current_stream().wait_stream(stream)
        self.forward_graph = torch.cuda.CUDAGraph()
        self.backward_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.forward_graph, stream=stream):
            outputs = forward()
        with torch.cuda.graph(self.backward_graph, stream=stream, pool=self.forward_graph.pool()):
            self.gradients = torch.autograd.grad(outputs[0], self.parameters)
            if max_norm is not None:
                if hasattr(nn.utils, 'get_total_norm'):
                    norm = nn.utils.get_total_norm(self.gradients)
                else:
                    # PyTorch 2.2 clip_grad_norm_ uses this reduction for dense CUDA gradients.
                    norms = torch._foreach_norm(self.gradients, 2.)
                    norm = torch.linalg.vector_norm(torch.stack(norms), 2.)
                self.clip_scale = (float(max_norm) / (norm + 1e-6)).clamp(max=1.)
                self.loss_and_norm = torch.stack((outputs[0].detach(), norm))
        self.outputs = tuple(t.detach() for t in outputs)

    def forward(self, inputs):
        _copy_tensors(self.inputs, inputs)
        self.forward_graph.replay()
        return self.outputs

    def backward(self):
        self.backward_graph.replay()
        for parameter, gradient in zip(self.parameters, self.gradients):
            parameter.grad = gradient

    def checked_backward(self, optimizer):
        self.backward_graph.replay()
        loss, norm = self.loss_and_norm.tolist()
        if not math.isfinite(loss):
            raise FloatingPointError("nonfinite critic loss")
        optimizer.zero_grad(set_to_none=True)
        finite = math.isfinite(norm)
        # Publish fresh .grad storage in the same multiply that scales it. A
        # rejected future loss may replay the graph but cannot overwrite it.
        gradients = (torch._foreach_mul(self.gradients, self.clip_scale) if finite
                     else [g.clone() for g in self.gradients])
        for parameter, gradient in zip(self.parameters, gradients):
            parameter.grad = gradient
        if not finite:
            nn.utils.clip_grad_norm_(self.parameters, self.max_norm, error_if_nonfinite=True)
        return loss, norm


class CudaCriticGraphs:
    """Keep at most one captured forward/backward per role in a training run."""

    def __init__(self):
        self.graphs = {}
        self.available = True
        self.targets = None
        self.targets_available = True

    def predict_targets(self, critic_pairs, state, actions, observation):
        """Training-only scratch outputs are consumed before the next minibatch."""
        inputs = state, actions
        if self.available and self.targets_available and not torch.is_grad_enabled():
            critics = tuple(critic for pair in critic_pairs for critic in pair)
            signature = _capture_signature(critics, inputs, None)
            if signature is not None:
                if self.targets is None:
                    try:
                        with torch.cuda.device(state.device):
                            self.targets = signature, _CapturedTargets(critic_pairs, inputs)
                    except RuntimeError as error:
                        self.targets_available = False
                        warn(f"CUDA graph capture unavailable, using eager target predictions: {error}", RuntimeWarning)
                if self.targets is not None and self.targets[0] == signature:
                    return self.targets[1].predict(inputs)
        return target_statistics(critic_pairs, state, actions, observation)

    def get(self, role, critics, inputs, use_huber, *, max_norm=None):
        if not self.available:
            return None
        signature = _capture_signature(critics, inputs, use_huber)
        if signature is None:
            return None
        signature = (signature, max_norm)
        cached = self.graphs.get(role)
        if cached is None:
            try:
                with torch.cuda.device(inputs[0].device):
                    graph = _CapturedObjective(critics, inputs, use_huber, max_norm)
                cached = self.graphs[role] = (signature, graph)
            except RuntimeError as error:
                self.graphs.clear()
                self.targets = None
                self.available = False
                warn(f"CUDA graph capture unavailable, using eager critic updates: {error}", RuntimeWarning)
                return None
        return cached[1] if signature == cached[0] else None
