"""Analytic VO direction geometry and bounded course adapter (no rollout search).

Haraldsen, Wiig & Pettersen, TCST 2024, DOI 10.1109/TCST.2024.3375023.
The shifted collision cone is intersected with the own-speed circle, including
both positive ray roots when the obstacle is faster. Feasibility is checked
against the union of ALL active cones and the four static boundary half planes.
"""
import math
import numpy as np
from numba import njit,prange
from .dynamics_kernel import step_state, _loads


@njit(cache=True)
def wrap(angle):
    return (angle+math.pi) % (2.*math.pi)-math.pi


@njit(cache=True)
def cone_conflict(dx, dy, vx, vy, radius, angle_margin=0., epsilon=1.e-8):
    distance=math.hypot(dx,dy)
    if distance<=radius+epsilon:return True
    speed=math.hypot(vx,vy)
    if speed<=epsilon:return False
    # Same closed angular cone, evaluated by a dot product. This removes
    # three inverse/trigonometric operations for each candidate/obstacle pair.
    ratio=min(1.,max(0.,radius/distance))
    if angle_margin>=math.pi/2. and math.asin(ratio)+angle_margin>=math.pi:return True
    half_cos=math.sqrt(max(0.,1.-ratio*ratio))*math.cos(angle_margin+epsilon)-ratio*math.sin(angle_margin+epsilon)
    return vx*dx+vy*dy>=speed*distance*half_cos


@njit(cache=True,inline='always')
def _ray_angles(vx,vy,angle,speed,epsilon):
    x,y=math.cos(angle),math.sin(angle);dot=vx*x+vy*y
    discriminant=dot*dot+speed*speed-vx*vx-vy*vy
    first=0.;second=0.;count=0
    if discriminant < -epsilon:return first,second,0
    root=math.sqrt(max(0.,discriminant))
    for t in (-dot-root,-dot+root):
        if t>=-epsilon:
            t=max(0.,t);px,py=vx+t*x,vy+t*y
            if math.hypot(px,py)>epsilon:
                if count==0:first=math.atan2(py,px)
                else:second=math.atan2(py,px)
                count+=1
    return first,second,count


@njit(cache=True)
def ray_speed_intersections(vx,vy,angle,speed,epsilon=1.e-8):
    """Return both nonnegative roots of |v_obstacle+t*ray|=own_speed."""
    first,second,count=_ray_angles(vx,vy,angle,speed,epsilon)
    return np.array([first,second]),count


@njit(cache=True)
def direction_safe(theta,speed,obstacles,walls,angle_margin,epsilon,turn_margin=0.):
    vx,vy=speed*math.cos(theta),speed*math.sin(theta)
    for j in range(len(obstacles)):
        o=obstacles[j]
        if cone_conflict(o[0],o[1],vx-o[2],vy-o[3],o[4],angle_margin,epsilon):return False
        if turn_margin>0.:
            distance=math.hypot(o[0],o[1])
            if distance<=o[4]+epsilon:return False
            alpha=math.atan2(o[1],o[0]);half=math.asin(min(1.,o[4]/distance))+angle_margin
            for side in (-1.,1.):
                first,second,count=_ray_angles(o[2],o[3],alpha+side*half,speed,epsilon)
                for k in range(count):
                    if abs(wrap(theta-(first if k==0 else second)))<turn_margin-epsilon:return False
    if walls[0] and vx < -epsilon:return False
    if walls[1] and vx > epsilon:return False
    if walls[2] and vy < -epsilon:return False
    if walls[3] and vy > epsilon:return False
    return True


@njit(cache=True)
def turn_path_safe(course,delta,speed,obstacles,walls,angle_margin,epsilon):
    """Check analytic angular intervals; allow escape, forbid re-entry.

    Implements the paper's Fig. 4b recovery precaution without a trajectory
    predictor: a safe endpoint must not turn through a previously safe cone.
    """
    span=abs(delta);sign=1. if delta>=0. else -1.
    cvx,cvy=speed*math.cos(course),speed*math.sin(course)
    points=np.empty(6)
    for j in range(len(obstacles)+4):
        # Most one-step recovery arcs cross no VO boundary. Avoid heap
        # allocation, sorting and repeated trig for these exact empty cases.
        if j>=len(obstacles) and not walls[j-len(obstacles)]:continue
        points[0]=0.;points[1]=span;n=2
        if j<len(obstacles):
            o=obstacles[j];distance=math.hypot(o[0],o[1])
            if distance<=o[4]+epsilon:return False
            alpha=math.atan2(o[1],o[0]);half=math.asin(min(1.,o[4]/distance))+angle_margin
            for side in (-1.,1.):
                first,second,count=_ray_angles(o[2],o[3],alpha+side*half,speed,epsilon)
                for k in range(count):
                    step=(sign*((first if k==0 else second)-course))%(2.*math.pi)
                    if epsilon<step<span-epsilon:points[n]=step;n+=1
        else:
            wall=j-len(obstacles)
            inward=(0.,math.pi,math.pi/2.,-math.pi/2.)[wall]
            for side in (-1.,1.):
                step=(sign*(inward+side*math.pi/2.-course))%(2.*math.pi)
                if epsilon<step<span-epsilon:points[n]=step;n+=1
        # With no boundary inside the arc, cone membership is constant.
        # Escape/re-entry is impossible, even if the initial course conflicts.
        if n==2:continue
        points[:n].sort();escaped=False
        for k in range(n-1):
            theta=course+sign*.5*(points[k]+points[k+1])
            vx,vy=speed*math.cos(theta),speed*math.sin(theta)
            if j<len(obstacles):unsafe=cone_conflict(o[0],o[1],vx-o[2],vy-o[3],o[4],angle_margin,epsilon)
            else:unsafe=(-vx,vx,-vy,vy)[j-len(obstacles)]>epsilon
            if unsafe and escaped:return False
            # If the actual initial direction is safe, even the FIRST unsafe
            # interval is forbidden. Otherwise it may leave its initial cone.
            if k==0:
                if j<len(obstacles):initial=cone_conflict(o[0],o[1],cvx-o[2],cvy-o[3],o[4],angle_margin,epsilon)
                else:initial=(-cvx,cvx,-cvy,cvy)[j-len(obstacles)]>epsilon
                if not initial and unsafe:return False
            if not unsafe:escaped=True
    return True


@njit(cache=True)
def nearest_direction(nominal,speed,obstacles,walls,angle_margin,turn_margin,previous_turn=0.,epsilon=1.e-8,course=math.nan):
    """Exact boundary candidates for a circular feasible-direction set.

    This is not an actuator grid: endpoints of forbidden angular intervals are
    sufficient for the nearest point in their complement. A tiny outward nudge
    gives strict separation from the closed VO boundary. Equal deviations prefer
    the previous executed turn; otherwise starboard is deterministic.
    """
    candidates=np.empty(8*len(obstacles)+10);n=0
    edges=np.empty(4*len(obstacles));edge_count=0
    candidates[n]=nominal;n+=1
    for j in range(len(obstacles)):
        o=obstacles[j];d=math.hypot(o[0],o[1])
        if d<=o[4]+epsilon:return nominal,False
        alpha=math.atan2(o[1],o[0]);half=min(math.pi,math.asin(min(1.,o[4]/d))+angle_margin)
        for side in (-1.,1.):
            first,second,count=_ray_angles(o[2],o[3],alpha+side*half,speed,epsilon)
            for k in range(count):
                value=first if k==0 else second
                edges[edge_count]=value;edge_count+=1
                # Eq. (14): delta is an ABSOLUTE course offset from the shifted
                # VO edge, not an extra relative collision-cone half angle.
                for offset in (-1.,1.):
                    candidates[n]=wrap(value+offset*(turn_margin+1.e-6));n+=1
    # Endpoints of boundary half planes, nudged toward the interior.
    for j in range(4):
        if walls[j]:
            inward=(0.,math.pi,math.pi/2.,-math.pi/2.)[j]
            for side in (-1.,1.):
                candidates[n]=wrap(inward+side*(math.pi/2.-turn_margin-1.e-6));n+=1
    candidates[n]=wrap(nominal+math.pi);n+=1
    best=nominal;cost=1.e30;best_tie=2.;found=False
    for k in range(n):
        theta=candidates[k]
        delta=wrap(theta-nominal);distance=abs(delta)
        preferred=-1. if abs(previous_turn)<=epsilon else math.copysign(1.,previous_turn)
        tie=0. if delta*preferred>=0. else 1.
        # Candidate order cannot affect the optimum. Once a closer valid
        # boundary is known, reject worse costs before rechecking all cones.
        if distance>cost+1.e-7 or (abs(distance-cost)<=1.e-7 and tie>=best_tie):continue
        if not direction_safe(theta,speed,obstacles,walls,angle_margin,epsilon):continue
        edge_safe=True
        for edge in range(edge_count):
            if abs(wrap(theta-edges[edge]))<turn_margin-epsilon:
                edge_safe=False;break
        if not edge_safe:continue
        if not math.isnan(course):
            turn=wrap(theta-course);long_turn=turn-math.copysign(2.*math.pi,turn)
            if not turn_path_safe(course,turn,speed,obstacles,walls,angle_margin,epsilon) and not turn_path_safe(course,long_turn,speed,obstacles,walls,angle_margin,epsilon):continue
        if distance<cost-1.e-7 or (abs(distance-cost)<=1.e-7 and tie<best_tie):
            best=theta;cost=distance;best_tie=tie;found=True
    return wrap(best),found


@njit(cache=True)
def _hit_time(dx,dy,vx,vy,radius,epsilon):
    c=dx*dx+dy*dy-radius*radius
    if c<=0.:return 0.
    a=vx*vx+vy*vy;b=dx*vx+dy*vy
    discriminant=b*b-a*c
    if a<=epsilon*epsilon or b<=0. or discriminant<0.:return 1.e6
    return max(0.,(b-math.sqrt(max(0.,discriminant)))/a)


@njit(cache=True)
def guide_one(q,obstacles,nominal,previous_turn,damping,mass,inverse,limits,world,radius,settings,role,reject_only):
    # settings: collision/angle/turn margins, activation distance, velocity eps,
    # USV/AUV course gains and response times, reference acceleration limits.
    margin,angle_margin,turn_margin,activation,epsilon=settings[:5]
    action=nominal.copy(); valid=abs(action[0])<=limits[4]+1.e-6 and abs(action[1])<=limits[5]+1.e-6
    action[0]=min(limits[4],max(-limits[4],action[0]));action[1]=min(limits[5],max(-limits[5],action[1]))
    # One control interval using the configured integration substeps.
    # This estimates Actor intent; it does not certify a future trajectory.
    predicted,_=step_state(q,action,damping,mass,inverse,limits,settings[13],int(settings[14+role]))
    current_speed=math.hypot(q[2],q[3]);future_speed=math.hypot(predicted[2],predicted[3])
    course=wrap(q[5]+math.atan2(q[3],q[2])) if current_speed>epsilon else q[5]
    nominal_course=wrap(predicted[5]+math.atan2(predicted[3],predicted[2])) if future_speed>epsilon else course
    speed=max(current_speed,future_speed)
    current_vx,current_vy=current_speed*math.cos(course),current_speed*math.sin(course)
    nominal_vx,nominal_vy=speed*math.cos(nominal_course),speed*math.sin(nominal_course)
    wall_dist=np.array([q[0]-radius,world[0]-q[0]-radius,q[1]-radius,world[1]-q[1]-radius])
    walls=np.zeros(4,np.bool_);minimum=np.min(wall_dist);overlap=minimum<=margin
    time_to_hit=1.e6
    active=np.empty_like(obstacles);count=0
    for j in range(len(obstacles)):
        o=obstacles[j];distance=math.hypot(o[0],o[1]);minimum=min(minimum,distance-o[4]+margin)
        if distance<=o[4]+epsilon:overlap=True
        if distance-o[4]<=activation:
            active[count]=o;count+=1
            time_to_hit=min(time_to_hit,_hit_time(o[0],o[1],current_vx-o[2],current_vy-o[3],o[4],epsilon),
                _hit_time(o[0],o[1],nominal_vx-o[2],nominal_vy-o[3],o[4],epsilon))
    active=active[:count]
    for j in range(4):
        walls[j]=wall_dist[j]-margin<=activation
        component=(-current_vx,current_vx,-current_vy,current_vy)[j]
        nom_component=(-nominal_vx,nominal_vx,-nominal_vy,nominal_vy)[j]
        approach=max(component,nom_component)
        if walls[j] and approach>epsilon:time_to_hit=min(time_to_hit,max(0.,wall_dist[j]-margin)/approach)
    recovery_safe=turn_path_safe(course,wrap(nominal_course-course),speed,active,walls,angle_margin,epsilon)
    conflict=(overlap or not valid or not recovery_safe or
        not direction_safe(nominal_course,speed,active,walls,angle_margin,epsilon) or
        not direction_safe(course,current_speed,active,walls,angle_margin,epsilon))
    # [safe, intervention, norm, infeasible, fallback, slack, clearance,
    #  triggered, direction correction, chosen course, nominal course, TTC]
    diag=np.zeros(13);diag[0]=1.;diag[6]=minimum;diag[9]=nominal_course;diag[10]=nominal_course;diag[11]=time_to_hit
    if not conflict:return (nominal.copy() if reject_only else action),diag
    diag[7]=1.
    if reject_only:
        diag[0]=0.;diag[3]=1.;diag[5]=max(0.,margin-minimum)
        return nominal.copy(),diag
    chosen,found=nearest_direction(nominal_course,speed,active,walls,angle_margin,turn_margin,previous_turn,epsilon,course)
    delta=wrap(chosen-course);gain=settings[5+role];response=settings[7+role]
    if found and not turn_path_safe(course,delta,speed,active,walls,angle_margin,epsilon):
        delta-=math.copysign(2.*math.pi,delta)
    # Bounded slew time: r must first change with the original role-specific
    # acceleration limit. This is a screening condition, NOT a safety theorem.
    turn_seconds=response+abs(delta)/limits[3]
    feasible=found and not overlap and turn_seconds < time_to_hit
    load0,load1,load2=_loads(q[2],q[3],q[4],damping,mass)
    # Sideslip derivative from the actual underactuated acceleration at the
    # nominal force. chi_dot = r + (u*v_dot-v*u_dot)/(u^2+v^2).
    f0,f1,f2=action[0]-load0,-load1,action[1]-load2
    udot=inverse[0,0]*f0+inverse[0,1]*f1+inverse[0,2]*f2
    vdot=inverse[1,0]*f0+inverse[1,1]*f1+inverse[1,2]*f2
    beta_dot=(q[2]*vdot-q[3]*udot)/max(current_speed*current_speed,settings[12]*settings[12])
    desired_r=min(limits[3],max(-limits[3],gain*delta-beta_dot)) if found else 0.
    ar=min(settings[11],max(-settings[11],(desired_r-q[4])/settings[13]))
    # Identical load/acceleration mapping to role-specific reference_action.
    required_moment=mass[2,0]*min(settings[9],max(-settings[9],udot))+mass[2,1]*(-settings[10]*q[3])+mass[2,2]*ar+load2
    action[1]=min(limits[5],max(-limits[5],required_moment))
    if not feasible:
        action[0]=-limits[4] if q[2]>epsilon else min(0.,action[0])
    elif time_to_hit<2.*turn_seconds:
        # Only reduce thrust when the turn consumes most available approach
        # time. Negative force brakes; original dynamics forbid reverse surge.
        action[0]=min(action[0],load0-mass[0,0]*settings[9])
        action[0]=min(limits[4],max(-limits[4],action[0]))
    diag[0]=feasible;diag[1]=np.any(action!=nominal)
    diag[2]=math.hypot((action[0]-nominal[0])/limits[4],(action[1]-nominal[1])/limits[5])
    diag[3]=not feasible;diag[4]=not feasible;diag[5]=max(0.,margin-minimum)
    diag[8]=wrap(chosen-nominal_course) if found else 0.;diag[9]=chosen;diag[12]=delta if found else 0.
    return action,diag


@njit(cache=True)
def guide_batch(states,obstacles,obstacle_counts,actions,previous_turns,roles,enabled,
                model_data,world,radii,settings,reject_only):
    result=actions.copy();diagnostics=np.zeros((len(states),13));diagnostics[:,0]=1.;diagnostics[:,6]=max(world)
    for i in range(len(states)):
        if not enabled[i]:continue
        role=roles[i]; damping,mass,inverse,limits=model_data[role]
        result[i],diagnostics[i]=guide_one(states[i],obstacles[i,:obstacle_counts[i]],actions[i],previous_turns[i],
            damping,mass,inverse,limits,world,radii[role],settings[role],role,reject_only)
    return result,diagnostics


@njit(cache=True,parallel=True)
def guide_batch_parallel(states,obstacles,obstacle_counts,actions,previous_turns,roles,enabled,
                         dampings,masses,inverses,actuator_limits,world,radii,settings,reject_only):
    """Independent receiver jobs; same arithmetic, bounded thread budget."""
    result=actions.copy();diagnostics=np.zeros((len(states),13));diagnostics[:,0]=1.;diagnostics[:,6]=max(world)
    for i in prange(len(states)):
        if not enabled[i]:continue
        role=roles[i]
        result[i],diagnostics[i]=guide_one(states[i],obstacles[i,:obstacle_counts[i]],actions[i],previous_turns[i],
            dampings[role],masses[role],inverses[role],actuator_limits[role],world,radii[role],settings[role],role,reject_only)
    return result,diagnostics
