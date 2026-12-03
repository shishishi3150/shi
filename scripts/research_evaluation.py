"""Same held-out scenes and outcome schema for internal and external policies."""
from copy import deepcopy
import time
import numpy as np
from usv_env.config import refresh_hashes, digest, is_team
from usv_env.environment import FormationEnv
from usv_env.history import HistoryEnv
from matd3.checkpoint import global_rng_state,restore_global_rng
from scripts.experiment_data import EpisodeMetrics, FORMATION_METRICS, TEAM_EPISODE_METRICS, policy_hash

SELECTION_METRIC = 'success_then_safety_then_joint_hold_then_discounted_return'


def validation_key(result):
    return (result['success_rate'], -result['safety_failure_rate'],
            result['joint_hold_max_seconds'], result['discounted_return_value'])


def conditions(suite, nominal_delay=(0, 0)):
    nominal = ('nominal', None)
    delays = [(f'delay_{steps}', dict(delay_steps=[steps, steps]))
              for steps in (0, 3, 10, 20)]
    if suite == 'nominal':
        return [nominal]
    if suite == 'screen':
        return [nominal, delays[-1]]
    if suite == 'communication':
        other_delays = [case for case in delays if tuple(case[1]['delay_steps']) != tuple(nominal_delay)]
        return [nominal, *other_delays]
    if suite == 'collaboration':
        return [nominal, ('only_usvs', {'_active_mask': [1, 1, 1, 0, 0, 0]}),
                ('only_auvs', {'_active_mask': [0, 0, 0, 1, 1, 1]}),
                ('without_usv1', {'_active_mask': [0, 1, 1, 1, 1, 1]}),
                ('without_auv1', {'_active_mask': [1, 1, 1, 0, 1, 1]}),
                ('no_peer_state', {'peer_mode': 'disabled'}),
                ('delayed_peer_state', {'peer_mode': 'delayed'}),
                ('reordered_peer_state', {'peer_mode': 'shuffled'})]
    raise ValueError('unknown evaluation suite')


def make_env(cfg,seed):
    env=FormationEnv(cfg,seed)
    return HistoryEnv(env,cfg['revision']['history_length'])


def evaluate_policy(policy,cfg,episodes,base_seed,*,suite='nominal',writer=None,
                    checkpoint_id='',checkpoint_steps=None,planned_steps=None,split='validation',trace_episodes=1):
    if episodes<1 or trace_episodes<0: raise ValueError('invalid evaluation episode count')
    saved_rng=global_rng_state(); all_rows=[]; summaries=[]
    modes=[(a,a.training) for a in getattr(policy,'actors',[])]
    content_sha=policy_hash(policy) if modes else None
    env=None
    try:
        for a,_ in modes: a.eval()
        for condition,override in conditions(suite, cfg['communication']['delay_steps']):
            local=deepcopy(cfg)
            override=deepcopy(override or {}); active_mask=override.pop('_active_mask',None)
            local['communication'].update(override)
            refresh_hashes(local)
            context=dict(checkpoint_id=checkpoint_id,checkpoint_env_steps=checkpoint_steps,
                policy_sha256=content_sha,
                planned_env_steps=planned_steps,split=split,condition=condition,
                evaluation_task_hash=local['hashes']['task'],evaluation_communication=local['communication'],
                active_mask=active_mask,condition_hash=digest(dict(communication=local['communication'],active_mask=active_mask)))
            env=make_env(local,base_seed)
            if active_mask is not None: env.set_active_agents(active_mask)
            rows=[]; start=time.perf_counter(); inference_s=0.
            for episode_index,seed in enumerate(range(base_seed,base_seed+episodes)):
                obs,_=env.reset(seed=seed)
                reset=getattr(policy,'reset',None)
                if callable(reset): reset(seed=seed)
                measurement=EpisodeMetrics(env); trajectory=[]
                identity=dict(**context,eval_seed=seed,evaluation_episode=episode_index+1)
                trace_episode=writer is not None and episode_index<trace_episodes
                while True:
                    tick=time.perf_counter(); action=np.asarray(policy.act(obs,explore=False),np.float32)
                    inference_s+=time.perf_counter()-tick
                    limits=np.asarray(env.agent_action_limits)
                    if action.shape!=limits.shape or (np.isfinite(action).all() and (np.abs(action)>limits+1e-6).any()):
                        raise ValueError(f'policy must return physical actions {limits.shape} within env limits')
                    # NaN/Inf has a defined finite numerical_error transition
                    # in the environment; preserve it as an evaluated failure.
                    obs,_,reward,done,info=env.step(action)
                    row=measurement.observe(env,reward,info,trace_episode)
                    if trace_episode:
                        trajectory.append(row)
                        if len(trajectory)>=128 or done:
                            writer.append('evaluation_steps',dict(**identity,steps=trajectory)); trajectory=[]
                    if done: break
                row={**identity,**measurement.summary(env,info)}; rows.append(row); all_rows.append(row)
                if writer: writer.append('evaluation_episodes',row)
            summary={**context,'episodes':episodes,'episode_steps_total':sum(r['episode_steps'] for r in rows),
                'outcome_counts':{reason:sum(row['terminal_reason']==reason for row in rows)
                                  for reason in sorted({row['terminal_reason'] for row in rows})},
                'success_rate':float(np.mean([r['success'] for r in rows])),
                'eval_return':float(np.mean([r['team_return'] for r in rows])),
                'eval_discounted_team_return':float(np.mean([r['discounted_team_return'] for r in rows])),
                'eval_wall_time_s':time.perf_counter()-start,'inference_wall_time_s':inference_s}
            summary['safety_failure_rate'] = sum(
                row['terminal_reason'] in ('collision', 'reef_collision', 'out_of_bounds')
                for row in rows
            ) / episodes
            additional = TEAM_EPISODE_METRICS if is_team(local) else ()
            for field in (*FORMATION_METRICS, *additional, 'episode_seconds', 'minimum_clearance_m'):
                valid = [row[field] for row in rows if row[field] is not None]
                summary[field] = float(np.mean(valid)) if valid else None
                summary[field + '_n'] = len(valid)
            if writer: writer.append('evaluation_summary',summary)
            summaries.append(summary); env.close(); env=None
        if modes and policy_hash(policy)!=content_sha: raise RuntimeError('frozen evaluation changed actor parameters')
        nominal=summaries[0]
        return dict(success_rate=nominal['success_rate'],return_value=nominal['eval_return'],
                    discounted_return_value=nominal['eval_discounted_team_return'],
                    safety_failure_rate=nominal['safety_failure_rate'],
                    joint_hold_max_seconds=nominal['joint_hold_max_seconds'],
                    rows=all_rows,summaries=summaries)
    finally:
        if env is not None: env.close()
        for actor,mode in modes: actor.train(mode)
        restore_global_rng(saved_rng)
