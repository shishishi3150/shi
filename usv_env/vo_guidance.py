"""Maneuverability-aware Velocity Obstacle Guidance, unified I1 interface.

Every receiver uses its own state, charted reefs and delivered peer packets.
No mutable global avoidance state: previous executed yaw gives a reproducible
tie-break in execution, Replay, target filtering and I3 reject-only screening.
"""
from functools import lru_cache
import json
import math
import time
import numpy as np
from numba import get_num_threads,set_num_threads
from .dynamics import USVDynamics, AUVDynamics3DOF
from .dynamics_kernel import model_arrays
from .history import schema_for_counts
from .vo_kernel import guide_batch,guide_batch_parallel,guide_one

METHOD = 'maneuverability_aware_vo_v1'
FIELDS = ('safe','intervention','projection_norm','infeasible','fallback','slack',
          'minimum_clearance','triggered','direction_correction_rad','safe_course_rad',
          'nominal_course_rad','time_to_collision_s','turn_angle_rad')


def dimensions(cfg, surface):
    s=cfg['ship']
    return (s['surface_length_m'],s['surface_collision_width_m']) if surface else (s['submarine_collision_length_m'],s['submarine_collision_width_m'])


def depth_separated(cfg):
    d=cfg['depth']
    return d['auv_depth_m']-d['surface_keel_depth_m']>d['auv_vertical_radius_m']+d['vertical_safety_margin_m']


def make_model(cfg, submarine):
    ship=cfg['ship']; spec=ship['submarine_dynamics'] if submarine else ship['dynamics']
    model=AUVDynamics3DOF if submarine else USVDynamics
    return model(dt=cfg['env']['dt'],max_speed=ship['max_speed_submarine' if submarine else 'max_speed_blue'],
        allow_reverse=ship['allow_reverse'],reverse_speed_ratio=ship['submarine_reverse_speed_ratio' if submarine else 'blue_reverse_speed_ratio'],
        max_yaw_rate=ship['max_yaw_rate'],max_sway_speed=ship['max_sway_speed'],
        max_surge_force=spec['max_surge_force'] if submarine else ship['max_surge_force'],
        max_yaw_moment=spec['max_yaw_moment'] if submarine else ship['max_yaw_moment'],
        parameters=spec['parameters'],internal_substeps=spec['internal_substeps'],
        reference_max_acceleration=spec['reference_max_acceleration'],reference_max_yaw_acceleration=spec['reference_max_yaw_acceleration'],
        reference_sway_damping=spec['reference_sway_damping'])


class VOGuidance:
    def __init__(self,cfg):
        self.cfg=cfg
        if cfg['i1'].get('method')!=METHOD:raise ValueError('incompatible I1 method; historical models require their original source')
        self.models=(make_model(cfg,False),make_model(cfg,True))
        self.model_data=tuple(model_arrays(model) for model in self.models)
        self.parallel_data=tuple(np.stack([data[j] for data in self.model_data]) for j in range(4))
        self.world=np.asarray(cfg['env']['world_size'],np.float64)
        # A true rectangular envelope. This also conservatively encloses the
        # existing capsule hull; neither length nor width is shrunk.
        self.radii=np.asarray([.5*math.hypot(*dimensions(cfg,surface)) for surface in (True,False)])
        self.reefs=np.asarray([[*r['center'],r['radius']+cfg['depth']['reef_shallow_buffer_m']] for r in cfg['reefs']],np.float64)
        v=cfg['i1'];self.settings=[]
        for model in self.models:
            self.settings.append([v['margin_m'],math.radians(v['safety_angle_deg']),math.radians(v['turning_margin_deg']),
                v['activation_distance_m'],v['velocity_epsilon_mps'],v['usv_course_gain'],v['auv_course_gain'],
                v['usv_response_time_s'],v['auv_response_time_s'],model.reference_max_acceleration,
                model.reference_sway_damping,model.reference_max_yaw_acceleration,v['course_speed_floor_mps'],model.dt,
                self.models[0].internal_substeps,self.models[1].internal_substeps])
        self.settings=np.asarray(self.settings,np.float64)

    def project_one(self,own,obstacles,nominal,limits=None,reject_only=False,previous_turn=0.):
        """Scalar geometry/controller test interface, also used by validation."""
        role=int(own.unit_type!='surface');radius=self.radii[role];packed=[]
        for reef in self.reefs:
            packed.append([*(reef[:2]-own.pos),0.,0.,radius+reef[2]+self.cfg['i1']['margin_m']])
        for o in obstacles:
            if o['surface']!=(role==0) and depth_separated(self.cfg):continue
            packed.append([*(np.asarray(o['position'])-own.pos),*o['velocity'],
                radius+self.radii[int(not o['surface'])]+self.cfg['i1']['margin_m']+o.get('uncertainty',self.cfg['i1']['uncertainty_margin_m'])])
        q=np.array([*own.pos,own.speed,own.sway_speed,own.yaw_rate,own.heading],np.float64)
        action=np.asarray(nominal,np.float64)
        if action.shape!=(2,) or not np.isfinite(q).all() or not np.isfinite(action).all():raise ValueError('finite own state and two physical actions required')
        output,diag=guide_one(q,np.asarray(packed,np.float64).reshape(-1,5),action,previous_turn,
            *self.model_data[role],self.world,radius,self.settings[role],role,reject_only)
        result={k:float(v) for k,v in zip(FIELDS,diag)}
        for k in ('safe','intervention','infeasible','fallback','triggered'):result[k]=bool(result[k])
        result['unresolved']=result['infeasible']
        return (np.asarray(nominal).copy() if reject_only else output.astype(np.float32)),result


@lru_cache(maxsize=16)
def _guidance(serialized):return VOGuidance(json.loads(serialized))


def get_guidance(cfg):
    return _guidance(json.dumps({k:cfg[k] for k in ('env','ship','reefs','depth','i1')},sort_keys=True))


def _decode_geometry(cfg,state,frames,receivers,guidance):
    """Pack local receiver jobs with vectorized batch arithmetic.

    The centralized state contributes ONLY that receiver's own pose/activity.
    Peer obstacle slots come from the receiver's last local frame.
    """
    batch,count=frames.shape[:2];schema=schema_for_counts(count,len(guidance.reefs));ix=schema.field_indices
    ship=cfg['ship'];scale=max(cfg['env']['world_size'])
    selected=np.asarray(receivers,dtype=np.int64);jobs=len(selected)
    own=state[:,:count*9].reshape(batch,count,9)[:,selected]
    frames=frames[:,selected]
    heading=np.arctan2(own[:,:,6],own[:,:,7]);c,s=np.cos(heading),np.sin(heading)
    roles=np.broadcast_to((selected>=cfg['env']['num_surface_blue']).astype(np.int64),(batch,jobs))
    vmax=np.where(roles,ship['max_speed_submarine'],ship['max_speed_blue'])
    q=np.empty((batch,jobs,6),np.float64);q[:,:,:2]=own[:,:,2:4]*scale
    q[:,:,2]=frames[:,:,ix['surge']]*vmax;q[:,:,3]=frames[:,:,ix['sway']]*ship['max_sway_speed']
    q[:,:,4]=frames[:,:,ix['yaw_rate']]*ship['max_yaw_rate'];q[:,:,5]=heading
    vx=c*q[:,:,2]-s*q[:,:,3];vy=s*q[:,:,2]+c*q[:,:,3]
    enabled=own[:,:,0]>0.
    obstacles=np.zeros((batch,jobs,len(guidance.reefs)+count-1,5),np.float64)
    # Slots not legally observed are sent far outside the activation region.
    obstacles[:,:,:,0]=1.e6
    own_radius=guidance.radii[roles];margin=cfg['i1']['margin_m'];uncertainty=cfg['i1']['uncertainty_margin_m']
    for j,reef in enumerate(guidance.reefs):
        obstacles[:,:,j,:2]=reef[:2]-q[:,:,:2]
        obstacles[:,:,j,4]=own_radius+reef[2]+margin
    start=len(guidance.reefs)
    for j in range(count-1):
        valid=frames[:,:,ix[f'peer_{j}.active']]>0.
        surface=frames[:,:,ix[f'peer_{j}.surface']]>0.
        if depth_separated(cfg):valid &= surface==(roles==0)
        x=frames[:,:,ix[f'peer_{j}.x']]*scale;y=frames[:,:,ix[f'peer_{j}.y']]*scale
        dx=frames[:,:,ix[f'peer_{j}.vx']]*1.5;dy=frames[:,:,ix[f'peer_{j}.vy']]*1.5
        o=obstacles[:,:,start+j]
        o[:,:,0]=np.where(valid,c*x-s*y,1.e6);o[:,:,1]=np.where(valid,s*x+c*y,0.)
        o[:,:,2]=np.where(valid,vx+c*dx-s*dy,0.);o[:,:,3]=np.where(valid,vy+s*dx+c*dy,0.)
        o[:,:,4]=own_radius+guidance.radii[(~surface).astype(int)]+margin+uncertainty
    previous=frames[:,:,ix['previous_yaw']]
    return q.reshape(-1,6), obstacles.reshape(batch*jobs,obstacles.shape[2],5), previous.reshape(-1), enabled


def _decode(cfg,state,frames,actions,receivers,guidance=None):
    selected=np.asarray(receivers,dtype=np.int64)
    q,obstacles,previous,active=_decode_geometry(cfg,state,frames,selected,guidance or get_guidance(cfg))
    roles=np.broadcast_to(selected>=cfg['env']['num_surface_blue'],active.shape)
    return (q,obstacles,np.full(len(q),obstacles.shape[1],np.int64),
        actions[:,selected].reshape(-1,2).astype(np.float64),previous.astype(np.float64),
        roles.ravel().astype(np.int64),active.ravel(),active)


def project_from_state(cfg,state,obs,actions,reject_only=False,receivers=None,decision_only=False,state_rows=None):
    """Project aligned batches, or screen actions mapped to query endpoints.

    state_rows is an integer query-row index per candidate action. Only the
    action-independent endpoint decoding is shared; every VO job still runs.
    """
    if decision_only and not reject_only:raise ValueError('decision_only requires reject_only')
    started=time.perf_counter();source_actions=np.asarray(actions);actions=np.asarray(actions,np.float32);state=np.asarray(state);obs=np.asarray(obs)
    single=actions.ndim==2
    if single:actions=actions[None];state=state[None];obs=obs[None]
    count=cfg['env']['num_surface_blue']+cfg['env']['num_submarines'];schema=schema_for_counts(count,len(cfg['reefs']))
    if actions.ndim!=3 or actions.shape[1:]!=(count,2) or state.ndim!=2 or len(state)!=len(obs):raise ValueError('invalid joint VO batch shape')
    if not len(state) or state.shape[1]<count*9 or obs.size % (len(state)*count*schema.frame_dim):raise ValueError('invalid VO state/observation shape')
    inverse=None;decode_actions=actions
    if state_rows is None:
        if len(state)!=len(actions):raise ValueError('invalid joint VO batch shape')
    else:
        indices=np.asarray(state_rows)
        if (single or not reject_only or indices.shape!=(len(actions),) or indices.dtype.kind not in 'iu'
                or np.any(indices<0) or np.any(indices>=len(state))):raise ValueError('invalid VO state_rows')
        unique,first,inverse=np.unique(indices,return_index=True,return_inverse=True)
        state=state[unique];obs=obs[unique];decode_actions=actions[first]
    if not all(np.isfinite(a).all() for a in (state,obs,actions)):raise ValueError('VO inputs must be finite')
    selected=tuple(range(count) if receivers is None else receivers)
    if any(type(i) not in (int,np.int64,np.int32) or not 0<=i<count for i in selected):raise ValueError('invalid VO receivers')
    selected=tuple(dict.fromkeys(selected))
    frames=obs.reshape(len(state),count,-1,schema.frame_dim)[:,:,-1]
    g=get_guidance(cfg)
    q,obstacles,counts,commands,previous,roles,enabled,active=_decode(cfg,state,frames,decode_actions,selected,g)
    if inverse is not None:
        # Endpoint geometry is independent of the candidate action. Decode it
        # once per actual query row, then run EVERY receiver/candidate job.
        def expand(values):
            return values.reshape(len(state),len(selected),*values.shape[1:])[inverse].reshape(
                len(actions)*len(selected),*values.shape[1:])
        q=expand(q);obstacles=expand(obstacles);counts=expand(counts)
        previous=expand(previous);roles=expand(roles);enabled=expand(enabled)
        active=active[inverse]
        commands=actions[:,list(selected)].reshape(-1,2).astype(np.float64)
    arguments=(q,obstacles,counts,commands,previous,roles,enabled,g.model_data,g.world,g.radii,g.settings,reject_only)
    if len(q)>=256:
        previous_threads=get_num_threads()
        try:
            set_num_threads(min(3,previous_threads))
            projected,detail=guide_batch_parallel(q,obstacles,counts,commands,previous,roles,enabled,
                *g.parallel_data,g.world,g.radii,g.settings,reject_only)
        finally:set_num_threads(previous_threads)
    else:projected,detail=guide_batch(*arguments)
    if decision_only:
        # I3 only consumes this decision. The kernel and all receiver checks
        # above are identical; skip constructing/reducing discarded diagnostics.
        safe=detail[:,0].reshape(len(actions),len(selected)).astype(bool).all(1)
        return source_actions.copy(),dict(safe_mask=safe,vo_time_s=time.perf_counter()-started)
    projected=projected.reshape(len(actions),len(selected),2).astype(np.float32)
    if not reject_only:projected*=active[:,:,None]
    result=actions.copy();result[:,list(selected)]=projected
    rows=np.zeros((len(actions),count,len(FIELDS)));rows[:,:,0]=1.;rows[:,:,6]=max(g.world)
    rows[:,list(selected)]=detail.reshape(len(actions),len(selected),len(FIELDS))
    diagnostics=batch_diagnostics(rows)
    diagnostics['vo_time_s']=time.perf_counter()-started
    return (source_actions.copy() if reject_only else (result[0] if single else result)),diagnostics


def batch_diagnostics(rows):
    per={name:rows[:,:,i] for i,name in enumerate(FIELDS)}
    for name in ('safe','intervention','infeasible','fallback','triggered'):per[name]=per[name].astype(bool)
    diagnostics=dict(safe_mask=per['safe'].all(1),intervention=per['intervention'].any(1),
        projection_norm=per['projection_norm'].sum(1),infeasible=per['infeasible'].any(1),slack=per['slack'].max(1),
        triggered=per['triggered'].any(1),direction_correction_rad=np.abs(per['direction_correction_rad']).max(1),
        minimum_clearance=per['minimum_clearance'].min(1),per_receiver=per)
    return diagnostics


class VOProjector:
    def __init__(self,env):self.env=env

    def project(self,actions):
        # Use exactly the same schema/decoder as training, with the
        # receiver's delivered peer packets.
        from .observation import build_actor_observation
        env=self.env;schema=env.observation_schema
        frame=np.zeros((env.num_friendly,schema.frame_dim),np.float32)
        frame[:,:schema.sensor_dim]=np.stack([build_actor_observation(env,i) for i in range(env.num_friendly)])
        frame[:,-1]=1.
        # Construct the own-state prefix required for the local projection.
        scale=max(env.world_size);state=np.zeros(env.num_friendly*9,np.float32)
        for i,(ship,active) in enumerate(zip(env.friendly_states(),env.agent_active_mask())):
            state[9*i:9*i+9]=[active,ship.unit_type=='surface',*list(ship.pos/scale),
                *list(ship.velocity/1.5),math.sin(ship.heading),math.cos(ship.heading),ship.yaw_rate/env.max_yaw_rate]
        output,diag=project_from_state(env.config,state,frame,actions)
        result={k:v[0] for k,v in diag['per_receiver'].items()}
        result.update(vo_time_s=diag['vo_time_s'],method=METHOD,unresolved=result['infeasible'].copy())
        return output,result
