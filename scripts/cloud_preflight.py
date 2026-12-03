"""Read-only cloud checks; no simulator, training run or full Replay allocation.

Example: NUMBA_NUM_THREADS=3 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
OPENBLAS_NUM_THREADS=1 python -B -m scripts.cloud_preflight --device cuda
"""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import shlex

# Match scripts.train's deterministic CUDA contract in this process only.
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numba
import torch
from matd3.networks import Actor, Critic
from matd3.critic_update import CudaCriticGraphs, critic_objective, target_statistics
from matd3.replay_buffer import ReplayBuffer
from usv_env.config import PRESETS, TEAM_PRESETS, assemble, assemble_team
from usv_env.history import schema_for_counts
from scripts.experiment_identity import validate_learning_capacity

METHODS = ('Full', 'Base', 'w_o_I1', 'w_o_I2', 'w_o_I3')
THREAD_ENV = ('NUMBA_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')


def cpu_quota(root=Path('/sys/fs/cgroup')):
    """Best-effort mounted cgroup quota; absent files are normal off Linux."""
    try:
        values = (root/'cpu.max').read_text().split()
        return None if values[0] == 'max' else int(values[0])/int(values[1])
    except (OSError, ValueError, IndexError, ZeroDivisionError):
        pass
    for folder in ('cpu', 'cpu,cpuacct', ''):
        try:
            quota = int((root/folder/'cpu.cfs_quota_us').read_text())
            period = int((root/folder/'cpu.cfs_period_us').read_text())
            return None if quota < 0 else quota/period
        except (OSError, ValueError, ZeroDivisionError):
            continue
    return None


def configuration_report(cfg):
    validate_learning_capacity(cfg)
    count = cfg['env']['num_surface_blue']+cfg['env']['num_submarines']
    schema = schema_for_counts(count, len(cfg["reefs"]))
    obs_dim = schema.frame_dim*cfg['revision']['history_length']
    # A single row, not capacity rows. This follows the real storage schema.
    row = ReplayBuffer(1, count, obs_dim, cfg['observation_schema']['critic_dim'], 2,
        surface_count=cfg['env']['num_surface_blue'])
    return dict(experiment=cfg['revision']['experiment'], task_hash=cfg['hashes']['task'],
        frame_dim=schema.frame_dim, actor_observation_dim=obs_dim,
        critic_state_dim=cfg['observation_schema']['critic_dim'], batch_size=cfg['training']['batch_size'],
        warmup_env_steps=cfg['training']['random_warmup_env_steps'],
        actor_policy_delay=cfg['training']['policy_delay'],
        critic_schedule='one update per post-warmup environment step in scripts.train',
        hold_seconds=cfg['task']['success_hold_seconds'],
        max_steps=cfg['env']['max_steps'], dt_seconds=cfg['env']['dt'],
        i3_search_pool=cfg['i3']['search_pool'], i3_candidates=cfg['i3']['candidates'],
        replay_capacity=cfg['replay_buffer']['capacity'],
        replay_array_bytes=row.array_payload_bytes*cfg['replay_buffer']['capacity'],
        replay_array_bytes_all_runs=row.array_payload_bytes*cfg['replay_buffer']['capacity']*len(METHODS))


def _check_gradients(module, inputs, output):
    if not bool(torch.isfinite(output).all()):
        raise FloatingPointError('nonfinite forward output')
    output.square().mean().backward()
    gradients = [x.grad for x in inputs]+[p.grad for p in module.parameters()]
    if any(x is None or not bool(torch.isfinite(x).all()) for x in gradients):
        raise FloatingPointError('missing or nonfinite backward gradient')


def _check_cuda_graph(critic, state, actions, training):
    """Compare two synthetic optimizer updates before a cloud job starts collecting data."""
    state, actions = state.detach(), actions.detach()
    pair = [critic, deepcopy(critic)]
    reference = deepcopy(pair)
    parameters = [[p for module in group for p in module.parameters()] for group in (pair, reference)]
    optimizer, eager_optimizer = [torch.optim.Adam(group, lr=training['critic_lr']) for group in parameters]
    target = torch.randn_like(critic(state, actions).detach())
    active = torch.ones_like(target)
    huber, limit = training.get('use_huber_loss', True), training['grad_clip_norm']
    graphs = CudaCriticGraphs()
    for offset in (0., 0.25):
        inputs = (state, actions, target + offset, active)
        graph = graphs.get(0, pair, inputs, huber, max_norm=limit)
        if graph is None:
            return dict(mode='eager_fallback', verified_graph_updates=0)
        graph.forward(inputs)
        loss, norm = graph.checked_backward(optimizer)
        optimizer.step()
        expected, *_ = critic_objective(reference, state, actions, None, inputs[2], active, huber)
        eager_optimizer.zero_grad(set_to_none=True)
        expected.backward()
        expected_norm = torch.nn.utils.clip_grad_norm_(parameters[1], limit, error_if_nonfinite=True)
        eager_optimizer.step()
        if (loss != float(expected.detach()) or norm != float(expected_norm)
                or any(not torch.equal(p, q) for p, q in zip(*parameters))):
            raise RuntimeError('CUDA graph and eager optimizer updates differ on this device')
        with torch.no_grad():
            groups = (pair, reference)
            predicted, mean, twins = graphs.predict_targets(groups, state, actions, None)
            expected, expected_mean, expected_twins = target_statistics(groups, state, actions, None)
            if (not torch.equal(predicted, expected) or not torch.equal(mean, expected_mean)
                    or any(not torch.equal(a, b) for p, q in zip(twins, expected_twins) for a, b in zip(p, q))):
                raise RuntimeError('CUDA graph and eager target predictions differ on this device')
    target_mode = 'cuda_graph' if graphs.targets is not None else 'eager_fallback'
    return dict(mode='cuda_graph', verified_graph_updates=2, target_prediction_mode=target_mode)


def device_check(cfg, device):
    """Exercise the actual current-frame actor and centralized critic MLPs."""
    selected = torch.device(device)
    details = dict(requested_device=str(selected), torch_version=torch.__version__,
        torch_cuda_build=torch.version.cuda, cuda_available=torch.cuda.is_available())
    if selected.type == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is unavailable in this PyTorch environment')
        if selected.index is None:
            selected = torch.device('cuda', torch.cuda.current_device())
        details.update(gpu=torch.cuda.get_device_name(selected),
            compute_capability=list(torch.cuda.get_device_capability(selected)),
            compiled_cuda_architectures=torch.cuda.get_arch_list())
    schema = schema_for_counts(cfg['env']['num_surface_blue']+cfg['env']['num_submarines'], len(cfg["reefs"]))
    batch = cfg['training']['batch_size']
    previous_threads = torch.get_num_threads()
    previous_determinism = torch.are_deterministic_algorithms_enabled()
    previous_warn = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.set_num_threads(cfg['training']['torch_num_threads'])
        torch.use_deterministic_algorithms(cfg['training']['deterministic_algorithms'])
        for head_count, surge_limit in ((cfg['env']['num_surface_blue'], 2.2), (cfg['env']['num_submarines'], 3.035)):
            actor = Actor(cfg, [surge_limit, 1.5], [0., 0.], heads=head_count).to(selected)
            obs = torch.randn(batch, head_count, schema.frame_dim, device=selected)
            obs[..., -1] = 1.
            _check_gradients(actor, [], actor(obs))
        count = cfg['env']['num_surface_blue']+cfg['env']['num_submarines']
        limits = [[2.2, 1.5]]*cfg['env']['num_surface_blue']+[[3.035, 1.5]]*cfg['env']['num_submarines']
        critic = Critic(cfg, cfg['observation_schema']['critic_dim'], limits, 2).to(selected)
        state = torch.randn(batch, critic.state_dim, device=selected, requires_grad=True)
        actions = torch.randn(batch, count, 2, device=selected, requires_grad=True)
        _check_gradients(critic, [state, actions], critic(state, actions))
        if selected.type == 'cuda':
            details['critic_update_check'] = _check_cuda_graph(critic, state, actions, cfg['training'])
            torch.cuda.synchronize(selected)
            free, total = torch.cuda.mem_get_info(selected)
            details.update(free_vram_after_probe_bytes=free, total_vram_bytes=total)
        details.update(actor_mlp_forward_backward=True, critic_mlp_forward_backward=True,
            mlp_forward_backward=True, encoder='mlp', history_length=1,
            note='Compatibility probe only; not a training throughput or concurrent VRAM estimate.')
        return details
    finally:
        torch.set_num_threads(previous_threads)
        torch.use_deterministic_algorithms(previous_determinism, warn_only=previous_warn)


def launch_commands(config):
    prefix = 'NUMBA_NUM_THREADS=3 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1'
    runs_root = shlex.quote(assemble(config)['outputs']['root'])
    return [f'{prefix} python -B -m scripts.train --legacy --config {shlex.quote(str(config))} '
        f'--experiment {method} --episodes 3000 --seed 0 --device cuda '
        f'--runs-root {runs_root} --train-trace-every 0 --diagnostic-every 1000'
        for method in METHODS]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--legacy', action='store_true', help='probe the historical v4 learner')
    parser.add_argument('--config')
    parser.add_argument('--experiment', default='Full')
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    args = parser.parse_args(argv)
    if not args.legacy:
        if args.experiment not in TEAM_PRESETS:
            parser.error("unknown formal team experiment")
        return team_device_report(args.config or "configs/default.yaml", args.experiment, args.device)
    if args.experiment not in PRESETS:
        parser.error("unknown legacy experiment")
    args.config = args.config or "configs/fast.yaml"
    cfg = assemble(args.config, args.experiment, 0, args.device)
    try: validate_learning_capacity(cfg)
    except ValueError as error:
        print(json.dumps(dict(ok=False,read_only=True,training_launched=False,error=str(error)),indent=2))
        return 2
    try:
        affinity = sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        affinity = None
    report = dict(ok=False, read_only=True, training_launched=False,
        configuration=configuration_report(cfg), cpu=dict(logical_count=os.cpu_count(),
            allowed_cpu_ids=affinity, mounted_cgroup_quota_cpus=cpu_quota(),
            thread_environment={key: os.environ.get(key) for key in THREAD_ENV},
            configured_torch_cpu_threads=cfg['training']['torch_num_threads'],
            numba_maximum_threads=numba.config.NUMBA_NUM_THREADS,
            numba_active_threads=numba.get_num_threads(),
            effective_i1_batch_threads=min(3,numba.get_num_threads()),i1_method=cfg['i1']['method']),
        warnings=[], launch_commands_bash=launch_commands(args.config))
    if any(os.environ.get(key) != '1' for key in THREAD_ENV[1:]):
        report['warnings'].append('Set OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 before Python starts to bound other CPU pools.')
    expected = dict(batch_size=256, warmup_env_steps=10000, actor_policy_delay=2,
        hold_seconds=3.0, i3_search_pool=256, i3_candidates=4)
    report['configuration_checks'] = {key: report['configuration'][key] == value for key, value in expected.items()}
    if not all(report['configuration_checks'].values()):
        report['warnings'].append('This configuration differs from the selected formal 256/4, batch256, warmup10000, delay2, hold3s budget. Compare experiments using the same declared configuration.')
    report['warnings'].append('The runs share one GPU. Compare their combined throughput after warmup on this instance.')
    if args.device == 'cpu':
        report['warnings'].append('CPU-only probe does not validate the rented CUDA device.')
    try:
        report['device_check'] = device_check(cfg, args.device)
        report['ok'] = True
    except Exception as error:
        report['error'] = f'{type(error).__name__}: {error}'
        report['suggestion'] = 'Check the installed PyTorch CUDA build and GPU driver reported on this instance before starting training.'
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report['ok'] else 2


def team_device_report(config, experiment, device):
    from check_config import configuration_report as dimensions
    from matd3.team_agent import TeamAgent
    from scripts.train import make_env
    report = dict(ok=False, read_only=True, training_launched=False)
    env = None
    previous_threads = torch.get_num_threads()
    try:
        cfg = assemble_team(config, experiment, 0, device)
        validate_learning_capacity(cfg)
        torch.set_num_threads(cfg["training"]["torch_num_threads"])
        env = make_env(cfg, 0)
        learner = TeamAgent(env, cfg)
        obs, state = env.reset(seed=0)
        action = learner.joint_normalized(learner.tensor(obs)[None]) * learner.limits_tensor
        q = torch.minimum(*(critic(learner.tensor(state)[None], action) for critic in learner.critics))
        if not bool(torch.isfinite(q).all()):
            raise FloatingPointError("nonfinite team forward output")
        q.sum().backward()
        for actor in learner.actors:
            if not all(param.grad is None or bool(torch.isfinite(param.grad).all()) for param in actor.parameters()):
                raise FloatingPointError("nonfinite team Actor gradient")
        report.update(ok=True, configuration=dimensions(cfg), actual_device=str(learner.device),
                      safety_backend=learner.i1_backend, critic_backend="pytorch_eager",
                      actor_parameters=[sum(p.numel() for p in actor.parameters()) for actor in learner.actors],
                      critic_parameters=[sum(p.numel() for p in critic.parameters()) for critic in learner.critics],
                      official_groups=list(TEAM_PRESETS))
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
    finally:
        if env is not None:
            env.close()
        torch.set_num_threads(previous_threads)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["ok"] else 2


if __name__ == '__main__':
    raise SystemExit(main())
