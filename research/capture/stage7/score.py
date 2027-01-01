"""Post-flight scoring; physics events never enter the controller."""

import numpy as np
from scipy.ndimage import gaussian_filter1d

from research.common.runtime import read
from research.transport.mission import progress, norm


FAILURES = ('attachment','mesh','spacing','bounds','speed','collision','invalid','escape','attitude','slew')


def segment(samples,ms):
    support = samples[:,4].astype(bool)
    indices = np.arange(len(samples))
    begin = np.maximum.accumulate(np.where(~support,indices+1,0))
    ticks = indices+1-begin
    coords = samples[:,[9,12]]
    distance = (coords-coords[begin.clip(max=len(samples)-1)]).min(1).clip(min=0.)
    distance[~support] = 0.
    eligible = (ticks*ms>=500)&(distance>=1.)
    return support,ticks,distance,eligible


def speed_floor(speed):
    return 4.5 if speed>=4.5 else .9*speed


class LiveScore:
    def __init__(self,args):
        self.ms = args.ms
        self.limit = speed_floor(args.speed)
        self.first = None
        self.captured = False
        self.start = None
        self.count = 0
        self.tick = 0

    def lost(self,samples):
        for sample in samples:
            if sample[5]:
                self.first = self.tick
                if norm(sample[6:9])<=self.limit:
                    return True
            if sample[4]:
                if not self.count:
                    self.start = sample[[9,12]]
                self.count += 1
                if self.count*self.ms>=500 and (sample[[9,12]]-self.start).min()>=1.:
                    self.captured = True
            else:
                if self.captured:
                    return True
                self.count = 0
            if self.first is not None and not self.captured and (self.tick-self.first)*self.ms>=1500:
                return True
            self.tick += 1
        return False


def score(case,trace,samples,est,reference,config,mid,turns=None):
    ms = config['ms']
    period = ms*.001
    steps = 8//ms
    contacts = np.flatnonzero(samples[:,5])
    assert len(contacts)<=1
    first = int(contacts[0]) if len(contacts) else len(samples)
    touched = first<len(samples)
    first_s = first*period
    before = samples[:first]
    expected = case['center']
    if 'motion' in case:
        clock = np.arange(first)[:,None]*period
        acceleration = np.array([0.,0.,case.get('az',0.)])
        expected = expected+clock*case['motion']+.5*clock*(clock+period)*acceleration
        active = np.maximum(clock-case.get('switch_s',0.),0.)
        extra = np.array([0.,0.,case.get('late_az',0.)])
        expected += .5*active*(active+period)*extra
    drift = norm(before[:,12:15]-expected).max(initial=0.)
    if len(before):
        expected_force = case['mass_kg']*(9.81+case.get('az',0.))
        if 'switch_s' in case:
            expected_force += case['mass_kg']*case['late_az']*(np.arange(first)>=round(case['switch_s']/period))
        np.testing.assert_allclose(before[:,18],expected_force,atol=1e-5)
        assert not before[:,:3].any()
    assert not samples[first:,18].any()
    if 'motion' in case:
        audit = before[:round((mid+3.86)/period)]
        predicted = clock[:len(audit)]*acceleration+active[:len(audit)]*extra
        np.testing.assert_allclose(audit[:,15:18]-case['motion']-predicted,0.,atol=.001)
    elif drift>.002:
        raise ValueError(f'Unreleased object displacement {drift:.6f} m')
    velocity = samples[first,6:9] if touched else np.zeros(3)
    speed = norm(velocity)
    support,ticks,distance,eligible = segment(samples,ms)
    established = np.flatnonzero(eligible)
    pickup = int(established[0]) if len(established) else len(samples)
    broken = np.flatnonzero(~support[pickup:])+pickup
    interruptions = np.flatnonzero(support[:-1]&~support[1:])+1
    faults = trace[:,26:36].astype(bool)
    hard = bool(samples[:,19].any())
    stop = int(np.argmax(samples[:,19]))+1 if hard else len(samples)
    failure = np.flatnonzero(faults.any(1))
    if hard:
        reason = 'depth'
    elif len(failure):
        reason = '|'.join(np.asarray(FAILURES)[faults[failure[0]]])
    else:
        reason = ''
    tail = trace[-64:]
    terminal = reference[-1,0]
    end_error = norm(tail[:,:3]-terminal).max()
    settled = (len(tail)==64 and not hard and end_error<=.30 and norm(tail[:,3:6]).max()<=.30
               and tail[:,14].min()>=np.cos(np.deg2rad(12)))
    payload_end = (support[-64*steps:].all() and norm(tail[:,9:12]-tail[:,3:6]).max()<=.35
                   and norm(tail[:,6:9]-terminal+[0.,0.,.187]).max()<=.30)
    start = min(round((mid+4.5)/.008)-1,len(trace)-1)
    section = reference[start:len(trace),0]
    arc = np.r_[0.,norm(np.diff(section,axis=0)).cumsum()]
    checkpoints = section[np.searchsorted(arc,np.r_[np.arange(.2,arc[-1],.2),arc[-1]])]
    reached = progress(trace[start:],checkpoints,True)
    path_ok = reached==len(checkpoints)
    windows = []
    moving = True
    if turns is not None:
        begin = turns['join']
        moving = not any_run(norm(trace[first//steps:begin,3:6])<.5,32)
        path_ok &= progress(trace[start:],turns['corridor'],True)==len(turns['corridor'])
        accel = gaussian_filter1d(np.gradient(trace[:,3:6],.008,axis=0),5,axis=0)
        actual = norm(trace[:,3:6])
        normal = norm(np.cross(trace[:,3:6],accel))/np.maximum(actual,.05)
        for index in turns['windows']:
            if index+51<=len(trace):
                windows.append([float(actual[index:index+51].mean()),float(normal[index:index+51].mean())])
            else:
                windows.append([0.,0.])
    difficulty = all(vel>=3.15 and acc>=4.41 for vel,acc in windows)
    arrived = bool(touched and settled and payload_end and path_ok)
    limit = speed_floor(config['speed'])
    fast = speed>limit
    relative_speed = norm(velocity-samples[first,15:18]) if touched else None
    if 'motion' in case:
        fast = fast and 3.5<relative_speed<=5.5
    final_segment = bool(eligible[-32*steps:].all() or (len(established) and not len(broken)))
    completed = bool(arrived and not reason and len(established) and final_segment and moving)
    actual_ok = completed and fast
    timely = pickup<len(samples) and (pickup-first)*period<=1.5 and (turns is None or pickup<steps*turns['join'])
    terminal_segment = eligible[-32*steps:].all()
    if turns is not None and turns.get('autonomous',False):
        terminal_segment = pickup<=len(samples)-32*steps and not len(broken)
    passed = actual_ok and timely and not len(broken) and difficulty and terminal_segment
    if not reason:
        if not touched:
            reason = 'no_contact'
        elif not fast:
            reason = 'slow'
        elif not len(established):
            reason = 'no_capture'
        elif not path_ok:
            reason = 'path'
        elif not moving:
            reason = 'stop'
        elif not arrived:
            reason = 'recovery'
        elif not timely:
            reason = 'late'
        elif len(broken) or not terminal_segment:
            reason = 'support'
        elif not difficulty:
            reason = 'bend'
    if config['stage']=='empty':
        passed = actual_ok = arrived = bool(not touched and not len(failure) and settled)
        if not len(failure):
            reason = '' if passed else ('contact' if touched else 'recovery')
    impact = samples[first:first+50//ms]
    first_fail = int(failure[0]+1) if len(failure) else 0
    if len(broken):
        first_fail = min(first_fail or len(trace),int(broken[0]//steps+1))
    if touched and not fast:
        first_fail = min(first_fail or len(trace),first//steps+1)
    if touched and not timely:
        first_fail = min(first_fail or len(trace),(first+1500//ms)//steps+1)
    if reason and not first_fail:
        first_fail = len(trace)
    error = norm(trace[start:,6:9]-section+[0.,0.,.187])
    approach_height = np.ptp(trace[0,40:44])
    near = min(first//steps,len(trace)-1)
    result = dict(scene=case['id'],shape=case['shape'],mass=case['mass_kg'],group=case['group'],
        first_s=first_s if touched else None,drift=float(drift),speed=float(speed),forward=float(velocity[0]),
        high_speed=int(fast and speed>4.5),relative_speed=float(relative_speed) if touched else None,
        arrived=int(arrived),completed=int(completed),actual=int(actual_ok),passed=int(passed),
        reason=reason,first_failure=first_fail,failures='|'.join(np.asarray(FAILURES)[faults.any(0)]),
        settled=int(settled),payload_end=int(payload_end),path_ok=int(path_ok),moving=int(moving),timely=int(timely),
        difficulty=int(difficulty),terminal_speed=float(norm(tail[:,3:6]).max()),
        tip_mm=float(1000*trace[:(stop+steps-1)//steps,15:19].max()),edge=float(trace[:(stop+steps-1)//steps,23].max()),
        depth_mm=float(1000*samples[:stop,3].max()),hard_stop_s=(stop-1)*period if hard else None,
        peak_n=float(norm(impact[:,:3]).max(initial=0.)),impulse_ns=float(norm(impact[:,:3].sum(0))*period),
        under=int(samples[:,20].any()),side=int(samples[:,21].any()),max_support=float(ticks.max()*period),
        best_transport=float(distance.max()),capture_s=float((pickup-first)*period) if pickup<len(samples) else None,
        first_loss_s=float((interruptions[0]-first)*period) if len(interruptions) else None,
        interruptions=len(interruptions),late_low=len(broken),end_error=float(end_error),reached=reached,required=len(checkpoints),
        slew=float(trace[:,25].max()),rms=float(np.sqrt(np.mean(error**2))) if arrived and not len(failure) and not len(broken) else None,
        launch_delta=float(approach_height),touch_delta=float(np.ptp(trace[near,40:44])) if touched else None,windows=windows)
    for delay in (250,500,1000,1500):
        index = (first+delay//ms)//steps
        measured = index<len(est) and est[index,10]>0
        result[f'error_{delay}_g'] = abs(float(est[index,0])-case['mass_kg'])*1000 if measured else None
    detected = np.flatnonzero(est[:,10]>0)
    transition = np.flatnonzero(est[:,11]>=.999)
    result['detection_s'] = float(detected[0]*.008) if len(detected) else None
    result['handover_s'] = float(transition[0]*.008) if len(transition) else None
    result['mass_final_g'] = float(est[-1,0])*1000
    result['mass_raw_g'] = float(est[-1,2])*1000
    result['false_positive'] = int(len(detected)>0 and detected[0]*.008<first_s)
    result['peak_torque'] = float(norm(impact[:,22:25]).max(initial=0.))
    result['touch_offset'] = float(norm(samples[first,9:11]-samples[first,12:14])) if touched else None
    return result


def any_run(mask,length):
    return len(mask)>=length and bool((np.convolve(mask.astype(int),np.ones(length),'valid')==length).any())


def evaluate(folder):
    config = read(folder/'config.json')
    cases = read(folder/'scenes.json')
    with np.load(folder/'trace.npz') as saved:
        trace,samples,observer = saved['data'],saved['samples'],saved['observer']
    with np.load(folder/'plan.npz') as plan:
        reference = plan['reference'][1:]
        turns = {key:plan[key] for key in ('join','corridor','windows')} if 'join' in plan else None
        return [dict(slot=slot,**score(case,trace[:,slot],samples[:,slot],observer[:,slot],reference[:,slot],config,float(plan['mid']),turns))
                for slot,case in enumerate(cases)]
