// Batched training counterpart of vo_kernel.guide_one. All geometry is double
// precision; input/output actions have the same float32 boundary as the CPU.
constexpr double pi = 3.14159265358979323846;
constexpr int max_obstacles = VO_OBSTACLE_SLOTS;  // charted reefs + possible peer slots
struct Obstacle { double x, y, vx, vy, radius; };
struct Model {
    double damping[15], mass[9], inv[9], limit[6], settings[16], world[2], radius;
};
__device__ double clamp(double x, double lo, double hi) { return fmin(hi, fmax(lo, x)); }
__device__ double positive_mod(double x) {
    double r = fmod(x, 2*pi);
    return r < 0 ? r + 2*pi : r;
}
__device__ double wrap(double x) { return positive_mod(x + pi) - pi; }
__device__ double wall_component(int wall, double vx, double vy) {
    const double components[] = {-vx, vx, -vy, vy};
    return components[wall];
}
__device__ double inward(int wall) {
    const double angles[] = {0., pi, pi/2, -pi/2};
    return angles[wall];
}
__device__ void acceleration(const Model& m, double u, double v, double r, double force,
                             double moment, double& du, double& dv, double& dr,
                             double& surge_load, double& yaw_load) {
    const double* d = m.damping;
    double c13 = -(m.mass[4]*v + m.mass[5]*r), c23 = m.mass[0]*u;
    surge_load = c13*r + (d[0]+d[1]*fabs(u)+d[2]*u*u)*u;
    double sway_load = c23*r + ((d[3]+d[4]*fabs(v)+d[5]*fabs(r))*v
                                + (d[6]+d[7]*fabs(v)+d[8]*fabs(r))*r);
    yaw_load = (-c13*u-c23*v) + ((d[9]+d[10]*fabs(v)+d[11]*fabs(r))*v
                                 + (d[12]+d[13]*fabs(v)+d[14]*fabs(r))*r);
    double f0=force-surge_load, f1=-sway_load, f2=moment-yaw_load;
    du=m.inv[0]*f0+m.inv[1]*f1+m.inv[2]*f2;
    dv=m.inv[3]*f0+m.inv[4]*f1+m.inv[5]*f2;
    dr=m.inv[6]*f0+m.inv[7]*f1+m.inv[8]*f2;
}
__device__ int ray_angles(const Obstacle& o, double angle, double speed, double eps, double* roots) {
    double x=cos(angle), y=sin(angle), dot=o.vx*x+o.vy*y;
    double disc=dot*dot+speed*speed-o.vx*o.vx-o.vy*o.vy;
    if (disc < -eps) return 0;
    double root=sqrt(fmax(0., disc));
    int n=0;
    for (int sign=-1; sign<=1; sign+=2) {
        double t=-dot+sign*root;
        if (t < -eps) continue;
        t=fmax(t,0.);
        double px=o.vx+t*x, py=o.vy+t*y;
        if (hypot(px,py)>eps) roots[n++]=atan2(py,px);
    }
    return n;
}
__device__ bool conflict(const Obstacle& o, double vx, double vy, double margin, double eps) {
    vx-=o.vx; vy-=o.vy;
    double d=hypot(o.x,o.y), s=hypot(vx,vy);
    if (d<=o.radius+eps) return true;
    if (s<=eps) return false;
    double ratio=clamp(o.radius/d,0.,1.);
    if (margin>=pi/2 && asin(ratio)+margin>=pi) return true;
    double bound=sqrt(fmax(0.,1.-ratio*ratio))*cos(margin+eps)-ratio*sin(margin+eps);
    return vx*o.x+vy*o.y >= s*d*bound;
}
__device__ bool direction_safe(double angle, double speed, const Obstacle* obs, int n,
                               const bool* walls, double margin, double eps) {
    double vx=speed*cos(angle), vy=speed*sin(angle);
    for (int j=0; j<n; ++j) if (conflict(obs[j],vx,vy,margin,eps)) return false;
    for (int w=0; w<4; ++w) if (walls[w] && wall_component(w,vx,vy)>eps) return false;
    return true;
}
__device__ int edges(const Obstacle& o, double speed, double margin, double eps,
                     bool cap, double* out) {
    double alpha=atan2(o.y,o.x), half=asin(fmin(1.,o.radius/hypot(o.x,o.y)))+margin;
    if (cap) half=fmin(pi,half);
    int n=ray_angles(o,alpha-half,speed,eps,out);
    return n+ray_angles(o,alpha+half,speed,eps,out+n);
}
__device__ bool path_safe(double course, double delta, double speed, const Obstacle* obs, int n,
                          const bool* walls, double margin, double eps) {
    double span=fabs(delta), sign=delta>=0 ? 1. : -1.;
    for (int j=0; j<n+4; ++j) {
        double crossings[4], points[6]={0.,span};
        int nc, np=2;
        if (j<n) {
            if (hypot(obs[j].x,obs[j].y)<=obs[j].radius+eps) return false;
            nc=edges(obs[j],speed,margin,eps,false,crossings);
        } else {
            if (!walls[j-n]) continue;
            crossings[0]=inward(j-n)-pi/2; crossings[1]=inward(j-n)+pi/2; nc=2;
        }
        for (int k=0;k<nc;++k) {
            double step=positive_mod(sign*(crossings[k]-course));
            if (eps<step && step<span-eps) points[np++]=step;
        }
        if (np==2) continue;
        for (int k=1;k<np;++k) {
            double v=points[k]; int p=k;
            while (p && points[p-1]>v) { points[p]=points[p-1]; --p; }
            points[p]=v;
        }
        double vx=speed*cos(course), vy=speed*sin(course);
        bool escaped=j<n ? !conflict(obs[j],vx,vy,margin,eps) : wall_component(j-n,vx,vy)<=eps;
        for (int k=0;k<np-1;++k) {
            double angle=course+sign*.5*(points[k]+points[k+1]);
            vx=speed*cos(angle); vy=speed*sin(angle);
            bool unsafe=j<n ? conflict(obs[j],vx,vy,margin,eps) : wall_component(j-n,vx,vy)>eps;
            if (unsafe && escaped) return false;
            if (!unsafe) escaped=true;
        }
    }
    return true;
}
__device__ bool nearest(double nominal, double speed, const Obstacle* obs, int n, const bool* walls,
                        const double* s, double previous, double course, double& best) {
    double eps=s[4], offset=s[2]+1.e-6;
    double candidates[max_obstacles*8+10], boundaries[max_obstacles*4];
    int count=0, ne=0;
    candidates[count++]=nominal; best=nominal;
    for (int j=0;j<n;++j) {
        if (hypot(obs[j].x,obs[j].y)<=obs[j].radius+eps) return false;
        int added=edges(obs[j],speed,s[1],eps,true,boundaries+ne);
        for (int k=ne;k<ne+added;++k) {
            candidates[count++]=wrap(boundaries[k]-offset);
            candidates[count++]=wrap(boundaries[k]+offset);
        }
        ne+=added;
    }
    for (int w=0;w<4;++w) if (walls[w]) {
        candidates[count++]=wrap(inward(w)-(pi/2-s[2]-1.e-6));
        candidates[count++]=wrap(inward(w)+(pi/2-s[2]-1.e-6));
    }
    candidates[count++]=wrap(nominal+pi);
    double cost=1.e30, preferred=fabs(previous)<=eps ? -1. : copysign(1.,previous);
    int best_tie=2;
    for (int k=0;k<count;++k) {
        double angle=candidates[k], delta=wrap(angle-nominal), distance=fabs(delta);
        int tie=delta*preferred>=0. ? 0 : 1;
        if (distance>cost+1.e-7 || (fabs(distance-cost)<=1.e-7 && tie>=best_tie)) continue;
        if (!direction_safe(angle,speed,obs,n,walls,s[1],eps)) continue;
        bool edge_ok=true;
        for (int e=0;e<ne;++e) if (fabs(wrap(angle-boundaries[e]))<s[2]-eps) {edge_ok=false;break;}
        if (!edge_ok) continue;
        double turn=wrap(angle-course);
        if (!path_safe(course,turn,speed,obs,n,walls,s[1],eps) &&
            !path_safe(course,turn-copysign(2*pi,turn),speed,obs,n,walls,s[1],eps)) continue;
        if (distance<cost-1.e-7 || (fabs(distance-cost)<=1.e-7 && tie<best_tie)) {
            best=angle; cost=distance; best_tie=tie;
        }
    }
    best=wrap(best);
    return best_tie!=2;
}
__device__ double hit_time(const Obstacle& o,double vx,double vy,double eps) {
    vx-=o.vx; vy-=o.vy;
    double c=o.x*o.x+o.y*o.y-o.radius*o.radius;
    if (c<=0.) return 0.;
    double a=vx*vx+vy*vy,b=o.x*vx+o.y*vy,disc=b*b-a*c;
    if (a<=eps*eps || b<=0. || disc<0.) return 1.e6;
    return fmax(0.,(b-sqrt(fmax(0.,disc)))/a);
}
extern "C" __global__ void project(const double* geometry, const Model* models, const int* rows,
        const float* actions, float* out, double* diag, int jobs, int vessels, int surface,
        int obstacles, int reject) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=jobs) return;
    int vessel=i%vessels, role=vessel>=surface;
    const Model& m=models[role];
    const double* s=m.settings;
    const double* g=geometry+(rows[i/vessels]*vessels+vessel)*(8+5*obstacles);
    const Obstacle* all=reinterpret_cast<const Obstacle*>(g+8);
    double* d=diag+i*13;
    for (int k=0;k<13;++k) d[k]=0.;
    d[0]=1.; d[6]=fmax(m.world[0],m.world[1]);
    out[2*i]=out[2*i+1]=0.;
    double raw_force=actions[2*i],raw_yaw=actions[2*i+1];
    if (!isfinite(raw_force) || !isfinite(raw_yaw)) {d[0]=nan(""); return;}
    if (g[7]==0.) return;
    double force=clamp(raw_force,-m.limit[4],m.limit[4]),yaw=clamp(raw_yaw,-m.limit[5],m.limit[5]);
    out[2*i]=force; out[2*i+1]=yaw;
    double u=g[2],v=g[3],r=g[4],h=g[5],eps=s[4];
    int steps=int(s[14+role]);
    double dt=s[13]/steps,du,dv,dr,load0,load2;
    for (int k=0;k<steps;++k) {
        acceleration(m,u,v,r,force,yaw,du,dv,dr,load0,load2);
        u=clamp(u+du*dt,m.limit[0],m.limit[1]); v=clamp(v+dv*dt,-m.limit[2],m.limit[2]);
        r=clamp(r+dr*dt,-m.limit[3],m.limit[3]); h=wrap(h+r*dt);
    }
    double current=hypot(g[2],g[3]),future=hypot(u,v),speed=fmax(current,future);
    double course=current>eps ? wrap(g[5]+atan2(g[3],g[2])) : g[5];
    double nominal=future>eps ? wrap(h+atan2(v,u)) : course;
    double cvx=current*cos(course),cvy=current*sin(course),nvx=speed*cos(nominal),nvy=speed*sin(nominal);
    double wall_dist[]={g[0]-m.radius,m.world[0]-g[0]-m.radius,g[1]-m.radius,m.world[1]-g[1]-m.radius};
    bool walls[4],overlap=false;
    double minimum=1.e300,ttc=1.e6;
    for (int w=0;w<4;++w) {
        minimum=fmin(minimum,wall_dist[w]); overlap|=wall_dist[w]<=s[0];
        walls[w]=wall_dist[w]-s[0]<=s[3];
        double approach=fmax(wall_component(w,cvx,cvy),wall_component(w,nvx,nvy));
        if (walls[w] && approach>eps) ttc=fmin(ttc,fmax(0.,wall_dist[w]-s[0])/approach);
    }
    Obstacle active[max_obstacles]; int n=0;
    for (int j=0;j<obstacles;++j) {
        Obstacle o=all[j]; double dist=hypot(o.x,o.y);
        minimum=fmin(minimum,dist-o.radius+s[0]); overlap|=dist<=o.radius+eps;
        if (dist-o.radius<=s[3]) {
            active[n++]=o; ttc=fmin(ttc,fmin(hit_time(o,cvx,cvy,eps),hit_time(o,nvx,nvy,eps)));
        }
    }
    d[6]=minimum; d[9]=d[10]=nominal; d[11]=ttc;
    if (!overlap && fabs(raw_force)<=m.limit[4]+1.e-6 && fabs(raw_yaw)<=m.limit[5]+1.e-6 &&
        path_safe(course,wrap(nominal-course),speed,active,n,walls,s[1],eps) &&
        direction_safe(nominal,speed,active,n,walls,s[1],eps) &&
        direction_safe(course,current,active,n,walls,s[1],eps)) return;
    d[7]=1.; d[5]=fmax(0.,s[0]-minimum);
    if (reject) {d[0]=0.;d[3]=1.;return;}
    double chosen;
    bool found=nearest(nominal,speed,active,n,walls,s,g[6],course,chosen);
    double delta=wrap(chosen-course);
    if (found && !path_safe(course,delta,speed,active,n,walls,s[1],eps)) delta-=copysign(2*pi,delta);
    double turn_seconds=s[7+role]+fabs(delta)/m.limit[3];
    bool feasible=found && !overlap && turn_seconds<ttc;
    acceleration(m,g[2],g[3],g[4],force,yaw,du,dv,dr,load0,load2);
    double beta=(g[2]*dv-g[3]*du)/fmax(current*current,s[12]*s[12]);
    double desired=found ? clamp(s[5+role]*delta-beta,-m.limit[3],m.limit[3]) : 0.;
    double ar=clamp((desired-g[4])/s[13],-s[11],s[11]);
    yaw=clamp(m.mass[6]*clamp(du,-s[9],s[9])+m.mass[7]*(-s[10]*g[3])+m.mass[8]*ar+load2,
              -m.limit[5],m.limit[5]);
    if (!feasible) force=g[2]>eps ? -m.limit[4] : fmin(0.,force);
    else if (ttc<2*turn_seconds) force=clamp(fmin(force,load0-m.mass[0]*s[9]),-m.limit[4],m.limit[4]);
    out[2*i]=force; out[2*i+1]=yaw;
    d[0]=feasible;d[1]=(force!=raw_force || yaw!=raw_yaw);
    d[2]=hypot((force-raw_force)/m.limit[4],(yaw-raw_yaw)/m.limit[5]);
    d[3]=d[4]=!feasible;d[8]=found?wrap(chosen-nominal):0.;d[9]=chosen;d[12]=found?delta:0.;
}
