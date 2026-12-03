"""Compare CPU waiting policies on real Full replay, without formal training.

Run in separate fresh processes because OpenMP reads its policy at startup.
Network, replay capacity, I1/I3, batch, seeds and update counts stay identical.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
THREAD_POOLS = dict(NUMBA_NUM_THREADS='3', OMP_NUM_THREADS='1',
                    MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
WAIT_KEYS = ('OMP_WAIT_POLICY', 'KMP_BLOCKTIME')


def worker_environment(source, policy):
    result = dict(source, **THREAD_POOLS)
    result.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    for key in WAIT_KEYS:
        result.pop(key, None)
    if policy == 'passive':
        result.update(OMP_WAIT_POLICY='PASSIVE', KMP_BLOCKTIME='0')
    elif policy != 'legacy':
        raise ValueError('unknown wait policy')
    return result


def comparison(samples):
    legacy = [row for row in samples if row['policy'] == 'legacy']
    passive = [row for row in samples if row['policy'] == 'passive']
    if not legacy or len(legacy) != len(passive):
        raise ValueError('require equal nonzero counts of both policies')
    equality = {
        name: len({row[name] for row in samples}) == 1
        for name in ('parameter_sha256', 'learning_outputs_sha256', 'source_code_hash', 'device')
    }
    mean = lambda rows, key: sum(row[key] for row in rows) / len(rows)
    result = dict(exact_results_equal=all(equality.values()), equality_checks=equality)
    for label, rows in (('legacy', legacy), ('passive', passive)):
        result[label] = dict(mean_update_ms=mean(rows, 'update_ms'),
            mean_cpu_ms_per_update=mean(rows, 'cpu_ms_per_update'),
            mean_cpu_core_equivalents=mean(rows, 'cpu_core_equivalents'))
    before, after = result['legacy'], result['passive']
    result['cpu_time_reduction_percent'] = 100*(1-after['mean_cpu_ms_per_update']/before['mean_cpu_ms_per_update'])
    result['update_wall_time_reduction_percent'] = 100*(1-after['mean_update_ms']/before['mean_update_ms'])
    return result


def run_worker(args):
    # These imports deliberately occur after the parent configures the pools.
    import hashlib
    import time
    import numpy as np
    import numba
    import psutil
    import torch
    from matd3.agent import Agent
    from scripts.experiment_data import plain
    from scripts.train import make_env
    from usv_env.config import assemble, code_hash

    torch.set_num_threads(1)
    numba.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    cfg = assemble(args.config, args.experiment, 5, args.device)
    source = code_hash()
    env = make_env(cfg, 5)
    agent = Agent(env, cfg)
    agent.enable_cuda_graphs()
    obs, state = env.reset(seed=5)
    resets = 0
    try:
        context = env.learning_context()
        for _ in range(args.collection_steps):
            active = env.agent_active_mask()
            action = agent.random_actions()
            no, ns, reward, done, info = env.step(action)
            next_context = env.learning_context()
            agent.add_transition(obs, state, env.last_executed_actions.copy(), reward,
                no, ns, info, active, env.agent_active_mask(), current_context=context,
                next_context=next_context, nominal_actions=env.last_nominal_actions.copy())
            obs, state, context = no, ns, next_context
            if done:
                resets += 1
                obs, state = env.reset(seed=5+resets)
                context = env.learning_context()
        if len(agent.replay) < cfg['training']['batch_size']:
            raise ValueError('collection-steps must commit at least one full replay batch')
        for _ in range(6):
            agent.update()

        def synchronize():
            if agent.device.type == 'cuda':
                torch.cuda.synchronize(agent.device)

        def hash_array(digest, value):
            array = np.ascontiguousarray(value)
            digest.update(str((array.shape, array.dtype.str)).encode())
            digest.update(array.tobytes())

        outputs = hashlib.sha256()
        samples = []
        cpu_samples = []
        i3_retrieved = []
        process = psutil.Process()
        for _ in range(args.updates//2):
            synchronize()
            cpu_start = sum(process.cpu_times()[:2])
            start = time.perf_counter()
            metrics = [agent.update(), agent.update()]
            synchronize()
            samples.append((time.perf_counter()-start)/2)
            cpu_samples.append((sum(process.cpu_times()[:2])-cpu_start)/2)
            # Hash outside the timed interval, excluding only elapsed timings.
            for metric in metrics:
                outputs.update(json.dumps(plain({key: value for key, value in metric.items()
                    if not key.endswith('_time_s')}), sort_keys=True, allow_nan=False).encode())
                i3_retrieved.append(metric.get('i3_retrieved_candidates', 0.))
            hash_array(outputs, agent.last_sample_indices)
            hash_array(outputs, agent.last_target_noise)
            if agent.last_i3:
                for key in sorted(agent.last_i3):
                    outputs.update(key.encode())
                    hash_array(outputs, agent.last_i3[key])
        parameters = hashlib.sha256()
        modules = [*agent.actors, *agent.actor_targets,
            *[critic for pair in agent.critics+agent.critic_targets for critic in pair]]
        for module in modules:
            for key, value in module.state_dict().items():
                parameters.update(key.encode())
                hash_array(parameters, value.detach().cpu().numpy())
        assert code_hash() == source, 'source changed during benchmark'
        return dict(policy=args.policy, device=str(agent.device), source_code_hash=source,
            parameter_sha256=parameters.hexdigest(), learning_outputs_sha256=outputs.hexdigest(),
            update_ms=1000*float(np.mean(samples)), update_samples_ms=(1000*np.asarray(samples)).tolist(),
            cpu_ms_per_update=1000*float(np.mean(cpu_samples)),
            cpu_core_equivalents=float(sum(cpu_samples)/sum(samples)),
            real_transitions=args.collection_steps, committed_replay_rows=len(agent.replay),
            measured_updates=args.updates, i3_retrieved_mean=float(np.mean(i3_retrieved)),
            threads=dict(numba=numba.get_num_threads(), numba_layer=numba.threading_layer(),
                torch_cpu=torch.get_num_threads(),
                environment={key: os.environ.get(key) for key in (*THREAD_POOLS, *WAIT_KEYS)}),
            dimensions=dict(batch=cfg['training']['batch_size'], hidden_sizes=cfg['training']['hidden_sizes'],
                replay_capacity=cfg['replay_buffer']['capacity'], i3=cfg['i3']),
            hardware=dict(gpu=torch.cuda.get_device_name(agent.device) if agent.device.type == 'cuda' else None,
                torch=torch.__version__, logical_cpus=os.cpu_count()))
    finally:
        env.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/fast.yaml')
    parser.add_argument('--experiment', choices=('Base', 'Full'), default='Full')
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--collection-steps', type=int, default=512)
    parser.add_argument('--updates', type=int, default=24)
    parser.add_argument('--pairs', type=int, default=2)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--policy', choices=('legacy', 'passive'), help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.collection_steps < 1 or args.updates < 2 or args.updates % 2 or args.pairs < 1:
        parser.error('require positive collection-steps/pairs and an even update count of at least two')
    if args.output and args.output.exists():
        parser.error('refusing to overwrite benchmark evidence')
    if args.worker:
        if not args.policy:
            parser.error('worker requires a wait policy')
        print(json.dumps(run_worker(args), allow_nan=False))
        return 0
    samples = []
    for pair in range(args.pairs):
        policies = ('legacy', 'passive') if pair % 2 == 0 else ('passive', 'legacy')
        for policy in policies:
            print(f'Benchmark pair {pair+1}/{args.pairs}: {policy}', file=sys.stderr, flush=True)
            command = [sys.executable, '-m', 'scripts.benchmark_cpu_wait_policy', '--worker',
                '--policy', policy, '--config', str(Path(args.config).resolve()),
                '--experiment', args.experiment, '--device', args.device,
                '--collection-steps', str(args.collection_steps), '--updates', str(args.updates)]
            completed = subprocess.run(command, cwd=ROOT, env=worker_environment(os.environ, policy),
                capture_output=True, text=True, encoding='utf-8', timeout=300)
            if completed.returncode:
                parser.error(completed.stderr or completed.stdout)
            samples.append(json.loads(completed.stdout))
    result = dict(scope='Short real-replay learner benchmark, not formal training or cloud-wide profiling. '
        'CPU core equivalents count process CPU time divided by wall time. No checkpoints are written.',
        summary=comparison(samples), samples=samples)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x', encoding='utf-8') as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result['summary']['exact_results_equal'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
