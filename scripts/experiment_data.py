"""Observational metrics and transactional, bounded experiment logs."""
from copy import deepcopy
from pathlib import Path
import csv
import gzip
import hashlib
import json
import os
import platform
import uuid
import numpy as np
import torch
from usv_env.reward import paid_components
from usv_env.config import is_team
from scripts.experiment_identity import comparison_contract

SCHEMA = 'shi_experiment_data_cooperative_formation_v2'
TEAM_DATA_SCHEMA = 'shi_experiment_data_team_v1'
TEAM_EPISODE_METRICS = (
    "formation_deficit_mean", "formation_deficit_cost", "discounted_formation_deficit_cost", "smooth_cost",
    "discounted_smooth_cost", "interleaved_gap_rmse_degrees", "alternating_type_fraction",
    "vo_intervention_fraction", "vo_fallback_fraction", "vo_feasible_fraction",
    "vo_projection_norm_mean", "vo_position_error_mean_m", "raw_action_change_mean",
    "executed_action_change_mean", "projection_action_change_mean",
)
FORMATION_METRICS = (
    "usv_mean_quality", "auv_mean_quality", "usv_valid_fraction", "auv_valid_fraction",
    "joint_valid_fraction", "joint_hold_max_seconds", "reference_arrived",
    "first_formation_step", "first_formation_time_s", "post_formation_valid_fraction",
    "recent_formation_valid_fraction",
    "realized_packet_loss", "message_age_mean_seconds",
    *(f"{role}_{metric}" for role in ("usv", "auv")
      for metric in ("mean_angle_gap_degrees", "mean_hull_margin_m")),
    *(f"{role}{index}_{metric}" for role in ("usv", "auv") for index in range(1, 4)
      for metric in ("mean_radius_error_m", "in_band_fraction")),
)


def plain(value):
    if isinstance(value, np.ndarray): return plain(value.tolist())
    if isinstance(value, np.generic): return value.item()
    if isinstance(value, dict): return {k:plain(v) for k,v in value.items()}
    if isinstance(value, (list,tuple)): return [plain(v) for v in value]
    return value


def _numpy_json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        scalar = value.item()
        if not isinstance(scalar, np.generic):
            return scalar
    raise TypeError(f'Object of type {type(value).__name__} is not JSON serializable')


def file_hash(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()


def policy_hash(policy):
    """Content identity for an in-memory policy, without writing a checkpoint."""
    h=hashlib.sha256()
    for index,actor in enumerate(policy.actors):
        for name,tensor in sorted(actor.state_dict().items()):
            array=tensor.detach().cpu().contiguous().numpy()
            h.update(f'{index}:{name}:{array.dtype}:{array.shape}'.encode('utf-8'))
            h.update(array.tobytes())
    return h.hexdigest()


def atomic_json(path, value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value, default=_numpy_json_value, ensure_ascii=False,
                              allow_nan=False, indent=2), encoding='utf-8')
    os.replace(tmp,path)


class JsonLog:
    """One JSON record per line; gzip files contain independently recoverable members."""
    def __init__(self,path,create=True):
        self.path=Path(path); self.path.parent.mkdir(parents=True,exist_ok=True)
        if create: self.path.touch(exist_ok=False)

    def append(self,record):
        blob = (json.dumps(record, default=_numpy_json_value, ensure_ascii=False,
                           allow_nan=False, separators=(',', ':')) + '\n').encode('utf-8')
        if self.path.suffix=='.gz': blob=gzip.compress(blob,compresslevel=3,mtime=0)
        with self.path.open('ab') as f: f.write(blob)

    def commit(self):
        return dict(bytes=self.path.stat().st_size,sha256=file_hash(self.path))

    def verify(self,commit):
        remaining=commit['bytes']; h=hashlib.sha256()
        with self.path.open('rb') as f:
            while remaining:
                part=f.read(min(remaining,1024*1024))
                if not part: raise ValueError('diagnostic log committed prefix missing')
                h.update(part); remaining-=len(part)
        if h.hexdigest()!=commit['sha256']: raise ValueError('diagnostic log committed prefix corrupt')

    def recover(self,commit,archive):
        self.verify(commit)
        if self.path.stat().st_size>commit['bytes']:
            archive.mkdir(parents=True,exist_ok=True)
            with self.path.open('rb') as source, (archive/self.path.name).open('wb') as dest:
                source.seek(commit['bytes'])
                for block in iter(lambda:source.read(1024*1024),b''): dest.write(block)
            with self.path.open('r+b') as f: f.truncate(commit['bytes'])


def iter_records(path):
    path=resolve_log(path)
    if path.stat().st_size==0: return
    opener=gzip.open if path.suffix=='.gz' else open
    with opener(path,'rt',encoding='utf-8') as f:
        for line in f:
            if line.strip(): yield json.loads(line)


def resolve_log(path):
    """Read both historical plain JSONL and current compressed diagnostics."""
    path = Path(path)
    if not path.exists() and path.suffix == '.jsonl':
        compressed = path.with_suffix('.jsonl.gz')
        if compressed.exists(): return compressed
    return path


def export_csv(path, destination):
    """Keep arrays/structures as JSON cells. Blank is missing, never imputed zero."""
    fields=[]; seen=set()
    for row in iter_records(path):
        for k in row:
            if k not in seen: seen.add(k); fields.append(k)
    tmp=Path(destination).with_suffix('.csv.tmp')
    with tmp.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fields); writer.writeheader()
        for row in iter_records(path):
            writer.writerow({k:json.dumps(v,ensure_ascii=False,allow_nan=False) if isinstance(v,(dict,list)) else v for k,v in row.items()})
    os.replace(tmp,destination)


class EpisodeMetrics:
    def __init__(self, env):
        self.steps = 0
        self.active = env.agent_active_mask().astype(bool)
        self.gamma = env.config["training"]["gamma"]
        self.rewards = np.zeros(env.num_friendly)
        self.discounted_rewards = np.zeros_like(self.rewards)
        self.component_sums = {name: np.zeros_like(self.rewards)
                               for name in paid_components(env.config['reward'])}
        self.component_discounted_sums = {name: np.zeros_like(self.rewards) for name in self.component_sums}
        self.valid_steps = dict.fromkeys(env.role_slices, 0)
        self.quality_sum = dict.fromkeys(env.role_slices, 0.)
        self.angle_gap_sum = dict.fromkeys(env.role_slices, 0.)
        self.hull_margin_sum = dict.fromkeys(env.role_slices, 0.)
        self.radius_error_sum = np.zeros_like(self.rewards)
        self.in_band_steps = np.zeros(env.num_friendly, dtype=np.int64)
        self.minimum_clearance = None
        self.team = is_team(env.config)
        if self.team:
            self.subcomponent_sums = {}
            self.subcomponent_discounted_sums = {}
            self.team_metric_values = dict.fromkeys(TEAM_EPISODE_METRICS, 0.)
            self.team_metric_counts = dict.fromkeys(TEAM_EPISODE_METRICS, 0)

    def _observe_team(self, info, discount):
        terms, safety = info.reward_terms, info.safety_diagnostics
        for name, values in terms["subcomponents"].items():
            self.subcomponent_sums.setdefault(name, np.zeros_like(self.rewards))[:] += values
            self.subcomponent_discounted_sums.setdefault(name, np.zeros_like(self.rewards))[:] += discount * values
        def average(name):
            return float(np.mean(safety[name])) if name in safety else None
        values = dict(
            formation_deficit_mean=terms["formation_deficit"],
            interleaved_gap_rmse_degrees=terms["interleaved_gap_rmse_degrees"],
            alternating_type_fraction=terms["alternating_type_fraction"],
            vo_intervention_fraction=average("intervention"), vo_fallback_fraction=safety.get("fallback"),
            vo_feasible_fraction=safety.get("final_feasible"), vo_projection_norm_mean=average("projection_norm"),
            vo_position_error_mean_m=average("one_step_position_error_m"),
            raw_action_change_mean=float(np.mean(terms["raw_action_change"])),
            executed_action_change_mean=float(np.mean(terms["executed_action_change"])),
            projection_action_change_mean=float(np.mean(terms["projection_action_change"])),
        )
        for name, value in values.items():
            if value is not None:
                self.team_metric_values[name] += value
                self.team_metric_counts[name] += 1

    def observe(self, env, reward, info, trace=False):
        discount = self.gamma**self.steps
        self.steps += 1
        self.rewards += reward
        self.discounted_rewards += discount * reward
        for name, values in info.reward_terms["components"].items():
            self.component_sums[name] += values
            self.component_discounted_sums[name] += discount * values
        for role, group in env.role_slices.items():
            ring = info.ring_assessments[role]
            self.valid_steps[role] += int(ring.valid)
            self.quality_sum[role] += ring.quality
            self.angle_gap_sum[role] += ring.angle_gap_degrees
            self.hull_margin_sum[role] += ring.hull_margin_m
            self.radius_error_sum[group] += np.abs(ring.radii - env.ring_radii[role])
            self.in_band_steps[group] += ring.radius_errors <= 1e-6
        clearance = info.safety_diagnostics["minimum_actual_clearance"]
        self.minimum_clearance = clearance if self.minimum_clearance is None else min(self.minimum_clearance, clearance)
        audit = {}
        if self.team:
            self._observe_team(info, discount)
            if trace:
                audit = dict(
                    reward_diagnostics={key: value for key, value in info.reward_terms.items() if key != "components"},
                    safety_diagnostics=info.safety_diagnostics,
                )
        if not trace:
            return None
        return dict(
            step=info.step, time_s=info.step * env.dt, success=info.success,
            terminal_reason=info.terminal_reason, reference_position=env.reference_position.copy(),
            reference_arrived=info.reference_arrived, vessel_positions=[s.pos for s in env.friendly_states()],
            rings={role: vars(ring) for role, ring in info.ring_assessments.items()},
            hold_seconds=info.hold_steps * env.dt, safe_hold=info.safe_hold,
            first_formation_step=info.first_formation_step, first_formation_time_s=info.first_formation_time_s,
            joint_valid_fraction=info.joint_valid_fraction,
            post_formation_valid_fraction=info.post_formation_valid_fraction,
            recent_formation_valid_fraction=info.recent_formation_valid_fraction,
            joint_hold_max_seconds=info.joint_hold_max_seconds,
            reward=reward, reward_components=info.reward_terms["components"],
            peer_cache_age_s={f"{r}-{s}": (env.step_count - packet.send_step) * env.dt
                              for (r, s), packet in env.communication.cache.items()},
            nominal_actions=env.last_nominal_actions, executed_actions=env.last_executed_actions,
            minimum_clearance_m=clearance, collision_pair=info.collision_pair, **audit,
        )

    def summary(self, env, info):
        count = max(1, self.steps)
        active_count = len(self.active) if self.team else max(1, int(self.active.sum()))
        process = sum(values for name, values in self.component_sums.items() if name != "terminal")
        discounted_process = sum(values for name, values in self.component_discounted_sums.items() if name != "terminal")
        stats = env.communication.statistics()
        summary = dict(
            episode_steps=self.steps, episode_seconds=self.steps * env.dt,
            episode_complete=bool(info.terminated or info.truncated), success=int(info.success),
            terminal_reason=info.terminal_reason or ("collector_cut" if info.truncated else ""),
            reference_arrived=int(info.reference_arrived),
            team_return=float(self.rewards.sum() / active_count),
            discounted_team_return=float(self.discounted_rewards.sum() / active_count),
            process_return=float(process.sum() / active_count),
            terminal_return=float(self.component_sums["terminal"].sum() / active_count),
            discounted_process_return=float(discounted_process.sum() / active_count),
            discounted_terminal_return=float(self.component_discounted_sums["terminal"].sum() / active_count),
            vessel_returns=self.rewards, reward_component_sums=self.component_sums,
            discounted_reward_component_sums=self.component_discounted_sums,
            first_formation_step=info.first_formation_step, first_formation_time_s=info.first_formation_time_s,
            joint_valid_fraction=info.joint_valid_fraction,
            post_formation_valid_fraction=info.post_formation_valid_fraction,
            recent_formation_valid_fraction=info.recent_formation_valid_fraction,
            joint_hold_max_seconds=info.joint_hold_max_seconds,
            minimum_clearance_m=self.minimum_clearance,
            realized_packet_loss=stats["realized_packet_loss"],
            message_age_mean_seconds=stats["message_age_mean_steps"] * env.dt,
            communication=stats,
        )
        for role, group in env.role_slices.items():
            summary[f"{role}_mean_quality"] = self.quality_sum[role] / count
            summary[f"{role}_valid_fraction"] = self.valid_steps[role] / count
            summary[f"{role}_mean_angle_gap_degrees"] = self.angle_gap_sum[role] / count
            summary[f"{role}_mean_hull_margin_m"] = self.hull_margin_sum[role] / count
            for index, receiver in enumerate(range(group.start, group.stop), start=1):
                prefix = f"{role}{index}"
                summary[f"{prefix}_mean_radius_error_m"] = (
                    self.radius_error_sum[receiver] / count if self.active[receiver] else None
                )
                summary[f"{prefix}_in_band_fraction"] = (
                    self.in_band_steps[receiver] / count if self.active[receiver] else None
                )
        if self.team:
            summary.update({key: self.team_metric_values[key] / self.team_metric_counts[key]
                            if self.team_metric_counts[key] else None for key in TEAM_EPISODE_METRICS})
            for key in ("formation_deficit_cost", "smooth_cost"):
                summary[key] = float(self.subcomponent_sums[key].mean())
                summary["discounted_" + key] = float(self.subcomponent_discounted_sums[key].mean())
            summary["reward_subcomponent_sums"] = self.subcomponent_sums
            summary["discounted_reward_subcomponent_sums"] = self.subcomponent_discounted_sums
        return summary


LOGS=('training_episodes','evaluation_episodes','evaluation_summary','updates','reward_components','runtime')
TRACES=('training_steps','evaluation_steps')


class ExperimentWriter:
    def __init__(self,root,cfg,state=None,identity=None):
        if state is not None: raise ValueError('exact training-state resume is disabled; warm-start a new run from latest.pt')
        self.root=Path(root); self.path=self.root/'diagnostics'; self.path.mkdir(parents=True,exist_ok=True)
        self.cfg=deepcopy(cfg)
        self.identity=deepcopy(state['identity'] if state else identity or dict(
            run_id=uuid.uuid4().hex,algorithm='MATD3-PS-Team' if is_team(cfg) else 'MATD3',
            experiment=cfg['revision']['experiment'],
            train_seed=cfg['training']['seed'],purpose=cfg.get('purpose','formal_training')))
        self.identity.update(schema=TEAM_DATA_SCHEMA if is_team(cfg) else SCHEMA,training_task_hash=cfg['hashes']['task'],reward_hash=cfg['hashes']['reward'],
                             observation_hash=cfg['hashes']['observation'],architecture_hash=cfg['hashes']['architecture'],
                             comparison_contract=comparison_contract(cfg),
                             training_source_code_hash=cfg['provenance'].get('code_hash'))
        if is_team(cfg):
            self.identity.update(mechanism_version=cfg["revision"]["mechanism_version"],
                                 mechanism_mask=cfg["revision"]["mask"], action_hash=cfg["hashes"]["action"],
                                 schema_hash=cfg["hashes"]["schema"])
        self.logs={name:JsonLog(self.path/(name+'.jsonl.gz'),create=state is None)
                   for name in (*LOGS,*TRACES)}
        self.artifacts={}

    def append(self,name,record): self.logs[name].append({**self.identity,**record})

    def register_checkpoint(self,path):
        if Path(path).name not in ('latest.pt','best.pt'):
            raise ValueError('only latest.pt and best.pt are retained')
        self.artifacts[Path(path).relative_to(self.root).as_posix()]=file_hash(path)

    def state_dict(self):
        return dict(schema=self.identity["schema"],identity=self.identity,artifacts=self.artifacts,
                    logs={name:log.commit() for name,log in self.logs.items()})

    def export(self):
        for name in LOGS: export_csv(self.logs[name].path,self.path/(name+'.csv'))

    def manifest(self,online_steps,teacher_steps,extra=None):
        device=self.cfg['training']['device']
        atomic_json(self.root/'run_manifest.json',dict(**self.identity,config=self.cfg,
            source_code_hash=self.cfg['provenance'].get('code_hash'),
            i1_method=self.cfg['i1']['method'],i1_config_hash=self.cfg['hashes']['i1'],
            online_steps=online_steps,teacher_sim_steps=teacher_steps,
            training_interactions=online_steps+teacher_steps if teacher_steps is not None else None,
            hardware=dict(platform=platform.platform(),processor=platform.processor(),logical_cpus=os.cpu_count(),
                torch_version=torch.__version__,torch_threads=torch.get_num_threads(),requested_device=device,
                cuda_available=torch.cuda.is_available(),gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None),
            storage_policy=dict(actor_only=True,actor_targets_saved=is_team(self.cfg),
                replay_saved=False,optimizer_saved=False,retained_policies=['latest.pt','best.pt'],
                diagnostics_compression='gzip',training_trace_every=self.cfg.get('diagnostics',{}).get('train_trace_every'),
                duplicate_diagnostic_csv=self.cfg.get('diagnostics',{}).get('export_csv',False)),
            metric_contract=dict(
                success='physical reference arrival with both rings currently valid and safe, and the configured recent valid fraction',
                arrival='the physical reference satisfies the endpoint position and speed criteria in this step',
                first_formation='first continuous valid and safe hold of both rings for the configured duration',
                post_formation_valid_fraction='valid and safe fraction of steps strictly after first formation',
                ring_quality='time mean per layer with all three agents considered',
                radius_error='per-vessel absolute deviation from the nominal radius',
                peer_age='age of delivered, unexpired peer messages in simulation seconds'), **(extra or {})))
