"""Compile, screen and score transport references independently of the simulator."""

import numpy as np
from scipy.interpolate import BPoly, PPoly
from scipy.ndimage import gaussian_filter1d

from omni_drones.planning.net_minco import ARMS, LEVELS, Problem, build, geometry, route_curve, sample
from research.common.runtime import read, write


def norm(value):
    return np.linalg.norm(value,axis=-1)


def rotation(args,slot):
    if not getattr(args,'review',False):
        return np.eye(3)
    heading = np.random.default_rng(args.base+slot+900000).uniform(-np.pi,np.pi)
    cosine,sine = np.cos(heading),np.sin(heading)
    return np.array([[cosine,sine,0.],[-sine,cosine,0.],[0.,0.,1.]])


def evaluate_plan(plan, mass, seconds):
    values = sample(plan['coeff'],plan['durations'],seconds)
    reference = values[:,:,:3]
    internal = values[:,0,3:].reshape(-1,4,3)
    force = internal-internal.mean(1,keepdims=True)+mass*(reference[:,2,None]+[0.,0.,9.81])/4
    return reference,force


def audit(plan,model):
    duration = plan['durations'].sum()
    seconds = np.linspace(0.,duration,int(np.ceil(duration*2000))+1)
    reference,force = evaluate_plan(plan,model['mass'],seconds)
    position,velocity,acceleration = reference.transpose(1,0,2)
    tension = norm(force)
    direction = force/tension[...,None]
    gravity = np.array([0.,0.,9.81])
    thrust = (2.+.12)*(acceleration[:,None]+gravity)+force
    axis = thrust/norm(thrust)[...,None]
    arms = model['arms']-model['arms'].mean(0)
    moment = np.cross(arms,force).sum(1)
    rates = norm(np.gradient(axis,seconds,axis=0))
    bounds = [35.,30.,14.]
    return dict(duration=float(duration),peak_speed=float(norm(velocity).max()),peak_acc=float(norm(acceleration).max()),
                max_force=float(tension.max()),min_vertical=float(force[:,:,2].min()),
                thrust=float(norm(thrust).max()),tilt=float(np.arccos(axis[:,:,2].clip(-1,1)).max()),
                rate=float(rates.max()),slew=float(abs(np.gradient(tension,seconds,axis=0)).max()),
                direction_rate=float(norm(np.gradient(direction,seconds,axis=0)).max()),
                balance=float(norm(force.sum(1)-model['mass']*(acceleration+gravity)).max()),
                moment=float(norm(moment).max()),clearance=float(np.min(bounds-abs(position)-[1.2,1.2,1.9])),
                floor=float(position[:,2].min()),
                endpoint=float(abs(reference[[0,-1],1:]).max()),
                knot_error=float(abs(sample(plan['coeff'],plan['durations'],np.r_[0.,plan['durations'].cumsum()])[:,0,:3]-plan['knots'][:,0,:3]).max()))


def smooth(binary,route,level):
    states,durations = geometry(binary,route,LEVELS[level][0])
    knots = np.r_[0.,durations.cumsum()]
    derivatives = np.pad(states,((0,0),(0,1),(0,0)))
    polynomial = PPoly.from_bernstein_basis(BPoly.from_derivatives(knots,derivatives))
    coeff = np.zeros((len(durations),8,15))
    coeff[:,:,:3] = polynomial.c[::-1].transpose(1,0,2)
    return dict(coeff=coeff,durations=durations,knots=states,converged=True,iterations=0,cost=0.)


def corridor(binary,route,level):
    curve = route_curve(binary,route,LEVELS[level][0])
    points = curve(np.linspace(0.,curve.x[-1],10001))
    arc = np.r_[0.,norm(np.diff(points,axis=0)).cumsum()]
    return points[np.searchsorted(arc,np.r_[np.arange(.20,arc[-1],.20),arc[-1]])]-points[0]


def progress(trace,checkpoints,loaded):
    reached = 0
    for row in trace:
        goal = checkpoints[reached]
        if norm(row[:3]-goal)<=.45 and (not loaded or norm(row[6:9]-goal+[0.,0.,.187])<=.45):
            reached += 1
            if reached==len(checkpoints):
                break
    return reached


def prepare(args,folder):
    root = args.output.parent if args.output.name in ('episodes','video') else args.output
    binary = root/'planner/minco'
    if not binary.exists():
        build(binary)
    from omni_drones.planning.net_attachment import profile, TIP_WARNING
    connector = profile(vars(args))
    if args.net=='msd':
        from omni_drones.planning.net_dynamics import CORNERS
        from research.transport.flight import check_model, matches_physics, trial
        from research.transport.prediction import calibration_folders, load_scene
        check_model(root,root,args.mode,args.level,args.shared_nodes)
        scene = next(load_scene(calibration_folders(root,args.mode)[0]))
        if not matches_physics(scene[-1],args.attachment_profile,args.payload_mass):
            raise ValueError('Comparison physics differs from calibration')
        nodes = scene[1][499:550,96:204].mean(0).reshape(36,3)
        model = dict(mass=.4+args.payload_mass,arms=nodes[CORNERS])
    else:
        model = np.load(root/'model'/f'{args.mode}.npz')
        validation = read(root/'model'/f'{args.mode}.json')
        if not validation['passed']:
            raise RuntimeError('Probe model not validated')
    if args.planner=='smooth':
        plan = smooth(binary,args.route,args.level)
    else:
        problem = Problem(binary,args.route,args.level,float(model['mass']),model['arms'],args.planner=='joint-minco',args.sustained,args.pace,connector)
        try:
            plan = problem.solve()
        finally:
            problem.solver.close()
    if args.net=='msd':
        plan['corridor'] = corridor(binary,args.route,args.level)
    np.savez(folder/'plan.npz',**plan)
    stats = audit(plan,model)
    limits = dict(max_force=connector.allocation_limit if args.net=='msd' else 2.,thrust=.85*56.1795,tilt=1.05,rate=6.,slew=18.,direction_rate=6.,
                  balance=.1,moment=.1,endpoint=1e-5,knot_error=1e-5)
    rejected = [key for key,limit in limits.items() if not stats[key]<=limit]
    rejected += [key for key,limit in dict(min_vertical=0.,floor=1.,clearance=5.).items() if not stats[key]>limit]
    if args.net=='msd':
        if not plan['converged']:
            rejected.append('solver')
        end = 625+int(np.ceil(stats['duration']/.008))
        clock = np.arange(end+253)*.008
        commands,reference,_ = tables(plan,args,clock)
        replay = [trial(root,scene,commands[625:end+1,0],reference[625:end+1,0],steps) for steps in (8,16)]
        stats['replay'] = replay
        if any(test['tip']>=TIP_WARNING or test['depth']>.045 or test['rmse']>.1 or
               (args.mode=='loaded' and test['support']<.1) for test in replay):
            rejected.append('command_replay')
    stats.update(rejected=rejected,converged=bool(plan['converged']),iterations=int(plan['iterations']),cost=float(plan['cost']))
    write(folder/'audit.json',stats)
    print('AUDIT',stats,flush=True)
    if rejected:
        raise RuntimeError('Planning rejected: '+','.join(rejected))
    return plan


def tables(plan,args,seconds):
    mass = .6 if args.mode=='loaded' else .4
    reference,force = evaluate_plan(plan,mass,seconds-5.)
    reference[:,0] -= reference[0,0].copy()
    mirror = np.ones((args.count,3))
    mirror[1::2,1] = -1.
    path = reference[:,None]*mirror[None,:,None]
    forces = np.repeat(force[:,None],args.count,axis=1)
    forces[:,1::2] = forces[:,1::2][:,:,[2,3,0,1]]
    forces *= mirror[None,:,None]
    for slot in range(args.count):
        matrix = rotation(args,slot)
        path[:,slot] = path[:,slot]@matrix
        forces[:,slot] = forces[:,slot]@matrix
    commands = np.repeat(path[:,:,:,None,:],4,axis=3)
    if args.planner=='joint-minco':
        lean = forces/norm(forces)[...,None]
        if args.method in ('inverse','balanced'):
            lean = path[:,:,2,None,:]+[0.,0.,9.81]
            lean = np.repeat(lean/norm(lean)[...,None],4,axis=2)
        lean[...,2] -= 1.
        shift = gaussian_filter1d(lean*args.lean,15,axis=0)
        if args.method in ('inverse','balanced'):
            shift[...,2] *= .6
        if args.method=='balanced':
            shift[...,2] -= .37*(lean[...,:2]*ARMS[:,:2]).sum(-1)
        if args.method=='coordinated':
            shift[...,2] -= .28*(path[:,:,2,None,:2]*ARMS[:,:2]).sum(-1)/9.81
        rate = np.gradient(shift,.008,axis=0)
        commands += np.stack((shift,rate,np.gradient(rate,.008,axis=0)),axis=2)
    if args.method in ('coordinated','inverse','balanced'):
        commands[:,:,2] = gaussian_filter1d(commands[:,:,2],6,axis=0)[np.minimum(np.arange(len(seconds))+14,len(seconds)-1)]
    return commands,path,forces


def score(trace,plan,args,slot=0,support=None):
    duration = plan['durations'].sum()
    end = 625+int(np.ceil(duration/.008))
    failed = np.flatnonzero(trace[:,30:39].any(1))
    valid_until = failed[0] if len(failed) else len(trace)
    extra = {}
    if getattr(args,'rate_limited',False):
        slew = abs(np.diff(trace[:,216:220],axis=0)).max(axis=1)/.008
        excess = np.flatnonzero(slew>18.001)
        extra.update(peak_slew_n_s=float(slew.max()),first_slew=int(excess[0]+2) if len(excess) else 0)
        if len(excess):
            valid_until = min(valid_until,excess[0]+1)
    motion = trace[624:min(end,valid_until)]
    seconds = np.arange(end-624)*.008
    states = sample(plan['coeff'],plan['durations'],seconds)[:,:,:3]
    states[:,0] -= states[0,0].copy()
    if (slot+(args.base if getattr(args,'planner',None)=='dynamic-minco' else 0))%2:
        states[:,:,1] *= -1
    states = states@rotation(args,slot)
    reference = states[:,0]+trace[0,39:42]
    error = norm(motion[:,:3]-reference[:len(motion)])
    loaded = args.mode=='loaded'
    if loaded:
        error = norm(motion[:,6:9]-reference[:len(motion)]-[0.,0.,-.187])
    speed = norm(motion[:,3:6])
    acceleration = gaussian_filter1d(np.gradient(motion[:,3:6],.008,axis=0),5,axis=0) if len(motion)>1 else np.zeros_like(motion[:,3:6])
    normal = norm(np.cross(motion[:,3:6],acceleration))/np.maximum(speed,.05)
    curve = states[:,1]
    planned = norm(np.cross(curve,states[:,2]))/np.maximum(norm(curve),.05)
    windows = []
    bounds = np.r_[0.,plan['durations'].cumsum()]
    if args.route=='paper-circle':
        intervals = bounds[[[2,4],[5,9],[10,12]]]
    elif 'corridor' in plan and args.route in ('spatial','figure-eight'):
        centers = np.array([2,3,4] if args.route=='spatial' else [3,9,15,21])
        half = (bounds[1:]+bounds[:-1])/2
        intervals = np.stack((half[centers-1],half[centers]),axis=1)
    else:
        intervals = bounds[[[0,len(bounds)//2],[len(bounds)//2,len(bounds)-1]]]
    for interval in intervals:
        begin,finish = np.round(interval/.008).astype(int)
        start = begin+np.convolve(planned[begin:finish],np.ones(51),mode='valid').argmax()
        if start+51<=len(speed):
            windows.append([int(start),float(speed[start:start+51].mean()),float(normal[start:start+51].mean())])
        else:
            windows.append([int(start),None,None])
    diagnostic = getattr(args,'diagnostic_level',None)
    goal_speed,goal_acc = LEVELS[args.level if diagnostic is None else diagnostic]
    difficulty = all(vel is not None and vel>=.9*goal_speed and acc>=.9*goal_acc for _,vel,acc in windows)
    if args.route=='brake-line':
        middle = len(reference)//2
        cruise = speed[middle-25:middle+26]
        difficulty = len(cruise)==51 and cruise.mean()>=.9*goal_speed
        windows = [[middle-25,float(cruise.mean()) if len(cruise)==51 else None,None]]
    arc = np.r_[0.,norm(np.diff(reference,axis=0)).cumsum()]
    checkpoints = reference[np.searchsorted(arc,np.r_[np.arange(.2,arc[-1],.2),arc[-1]])]
    reached = progress(trace[624:valid_until],checkpoints,loaded)
    ready = trace[500:625]
    mass = getattr(args,'payload_mass',.2)
    if getattr(args,'payload_scenarios',None):
        mass = args.payload_scenarios[slot]['mass_kg']
    stable = (valid_until>=625 and np.mean(norm(ready[:,:3]-ready[:,39:42])**2)<=.01 and np.mean(norm(ready[:,3:6])**2)<=.15**2
              and (not loaded or (norm(ready[:,6:8]-ready[:,:2]).max()<=.10 and abs(ready[:,17].mean()/(9.81*mass)-1)<=.05)))
    tail = trace[-64:]
    settled = (len(trace)>=end+250 and norm(tail[:,:3]-tail[:,39:42]).max()<=.30 and norm(tail[:,3:6]).max()<=.30
               and tail[:,14].min()>=np.cos(np.deg2rad(12)) and norm(tail[:,9:12]-tail[:,3:6]).max()<=.35)
    recovery = valid_until>=end+250 and settled
    delivered = settled and (not loaded or (not trace[:,37].any() and
                norm(tail[:,6:9]-tail[:,39:42]+[0.,0.,.187]).max()<=.30))
    tail_supported = not loaded or (tail[:,17]>=.10).all()
    if loaded and support is not None:
        tail_samples = support[-64*(8//args.ms):]
        tail_supported = (tail_samples[:,0]>=.10).all() and tail_samples[:,1].all()
    arrived = settled and tail_supported and (not loaded or norm(tail[:,6:9]-tail[:,39:42]+[0.,0.,.187]).max()<=.30)
    full_reached = progress(trace[624:],checkpoints,loaded)
    arrived = arrived and full_reached==len(checkpoints)
    passed = stable and recovery and reached==len(checkpoints) and difficulty and not trace[:,30:39].any()
    passed = passed and not extra.get('first_slew')
    if 'corridor' in plan:
        common = plan['corridor'].copy()
        if (args.base+slot)%2:
            common[:,1] *= -1
        common = common@rotation(args,slot)+trace[0,39:42]
        count = progress(trace[624:valid_until],common,loaded)
        full_common = progress(trace[624:],common,loaded)
        arrived = arrived and full_common==len(common)
        extra.update(original_passed=int(passed),common_reached=count,common_required=len(common),full_common=full_common)
        passed = passed and count==len(common)
    rms = float(np.sqrt(np.mean(error**2))) if len(error) else None
    return dict(passed=int(passed),delivered=int(delivered),arrived=int(arrived),full_reached=full_reached,
                rms=rms if valid_until>=end else None,ready=int(stable),recovered=int(recovery),
                prefix_rms=rms,valid_check_seconds=len(error)*.008,
                reached=reached,required=len(checkpoints),difficulty=int(difficulty),windows=windows,
                peak_speed=float(speed.max(initial=0.)),peak_acc=float(norm(acceleration).max(initial=0.)),
                terminal=float(norm(tail[-1,:3]-tail[-1,39:42])) if valid_until>=end+250 else None,**extra)
