"""Post-flight metrics. Only the evaluator reads the hidden passage geometry."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from omni_drones.planning.net_clearance import Forest
from research.common.runtime import read,save_csv
from research.capture.stage7.reference import DT


def transit(data,goal,entry,arrived,reference_arrival,end_loaded=True):
    speed = np.linalg.norm(data[:,3:6],axis=1)
    station = (np.linalg.norm(data[:,:3]-goal,axis=1)<=.30)&(speed<=.30)
    station &= np.linalg.norm(data[:,6:9]-goal+[0.,0.,.187],axis=1)<=.30
    first = int(np.flatnonzero(~station)[-1]+1) if (~station).any() else entry
    at_goal = end_loaded and first+64<=len(data) and first>entry
    stable = arrived and at_goal
    end = first if stable else len(data)
    window = speed[entry:end]
    duration = len(window)*DT
    arc = float(window.sum()*DT)
    ref = round(float(reference_arrival)/DT) if reference_arrival else None
    return dict(transport_s=duration,stable_arrival=int(stable),loaded_at_goal=int(at_goal),arc_m=arc,
                mean_speed=float(window.mean()) if len(window) else None,
                ref_speed=float(speed[entry:ref].mean()) if ref and ref>entry else None,
                slow_fraction=float((window<.5).mean()) if len(window) else None,
                effective_speed=float(np.linalg.norm(goal-data[entry,:3])/duration) if stable else 0.)


def body_gap(points,columns):
    start = points[:-1,:,:2].reshape(-1,2)
    end = points[1:,:,:2].reshape(-1,2)
    middle = (start+end)/2
    tree = cKDTree(middle)
    reach = .26+np.linalg.norm(end-start,axis=1).max()/2
    best = np.inf
    for column in columns:
        model = Forest([column])
        if not np.isfinite(best):
            _,index = tree.query(column[:2])
            best = float(model.capsules(start[index],end[index],.26))
        candidates = tree.query_ball_point(column[:2],max(0.,best)+reach+np.hypot(*column[2:4]))
        if candidates:
            best = min(best,float(model.capsules(start[candidates],end[candidates],.26).min()))
    return best


def evaluate(folder):
    cases = read(folder/'scenes.json')
    passages = read(folder/'passages.json')
    decisions = read(folder/'decisions.json')
    forests = read(folder/'maps.json')
    with (folder/'episodes.csv').open() as source:
        scores = list(csv.DictReader(source))
    with np.load(folder/'formation.npz') as archive:
        positions = archive['positions']
        distances = archive['separation']
        spans = archive['span']
    capture = 'captured' in scores[0]
    if capture:
        with np.load(folder/'trace.npz') as archive:
            data = archive['data']
        center,velocity = data[:,:,:3],np.linalg.norm(data[:,:,3:6],axis=2)
    else:
        with np.load(folder/'trajectory.npz') as archive:
            center,velocity = archive['center'],archive['speed']
    for slot,(case,passage,row,events) in enumerate(zip(cases,passages,scores,decisions,strict=True)):
        points = positions[:,slot]
        edge = distances[:,slot][:,[0,1,4,5]].mean(1)
        width = np.ptp(points[:,:,0],axis=1)
        mass = case['mass_kg']
        entry = int(row['entry_tick']) if capture else 625
        crossing = np.array([],dtype=int)
        crossed = False
        blocked = case['terrain']=='blocked'
        before = float(np.median(edge[entry:entry+62])) if entry<len(edge) else None
        after = float(np.median(edge[-125:]))
        gate_speeds = []
        if passage:
            gates = passage.get('gates',[passage])
            for gate in gates:
                east,north = gate['center']
                difference = center[:,slot,1]-north-gate['slope']*(center[:,slot,0]-east)
                window = np.flatnonzero(abs(difference)<.20)
                if len(window) and difference[-1]>1. and np.max(abs(center[window,slot,0]-east))<gate['width']/2:
                    gate_speeds.append(float(velocity[window,slot].mean()))
                    crossing = np.r_[crossing,window]
            crossed = len(gate_speeds)==len(gates)
        inside = float(np.median(edge[crossing])) if crossed else None
        shrink = 1.-inside/before if crossed and before else None
        recovery = abs(after/before-1.) if before else None
        side_ok = bool(crossed and shrink is not None and shrink>=.15 and recovery<=.08)
        resize = next((event['tick'] for event in events if event['mode']=='contract'),None)
        initial_width = float(np.median(width[resize-62:resize])) if resize else None
        terminal_width = float(np.median(width[-125:]))
        transverse = float(np.max(width[crossing])) if crossed else None
        narrowing = 1.-transverse/initial_width if crossed and initial_width else None
        restored = abs(terminal_width/initial_width-1.) if initial_width else None
        deform = bool(side_ok and narrowing is not None and narrowing>=.15 and restored<=.08)
        gap = float(row['min_gap' if capture else 'gap'])
        arrived = int(row['arrived' if capture else 'arrival'])
        final_goal = json.loads(row['final_goal']) if capture and row.get('final_goal') else case['goal']
        motion = transit(data[:,slot],np.asarray(final_goal),entry,arrived,row.get('reference_arrival'),row['end_loaded']=='1') if capture else dict(
            transport_s=None,stable_arrival=None,loaded_at_goal=None,arc_m=None,mean_speed=None,ref_speed=None,slow_fraction=None,effective_speed=None)
        overload = np.flatnonzero(data[:,slot,26]) if capture else []
        delay = (overload[0]+1)*DT-float(row['first_s']) if len(overload) and row['first_s'] else None
        safe = int(row['actual' if capture else 'functional'])
        strict = int(row['passed' if capture else 'strict'])
        stalled = bool(velocity[-250:,slot].max()<.30 and not arrived)
        stopped = bool(blocked and stalled and not crossed and difference.max()<0. and gap>0 and
                       row['end_loaded']=='1' and row['reason'] in ('goal','') and len(events) and
                       any(item['mode'] in ('brake','blocked','occluded') for item in events[-10:]))
        stopped_loaded = bool(blocked and capture and stalled and not crossed and difference.max()<0. and gap>0
                              and row['end_loaded']=='1' and row['captured']=='1' and not row['failures']
                              and row['support_losses']=='0' and row['reason'] in ('goal','path','')
                              and events and all(item['mode']=='blocked' for item in events[-10:]))
        updates = [event for event in events if event['mode']=='advance']
        switches = [event.get('switch',event['tick']+64) for event in updates]
        switches = [tick for tick in switches if tick<=len(velocity)]
        live = sum(velocity[tick-1,slot]>.5 for tick in switches)
        bearings = np.array([np.subtract(item['endpoint'],item['anchor'])[:2] for item in updates]).reshape(-1,2)
        angles = np.unwrap(np.arctan2(bearings[:,1],bearings[:,0]))
        bends = sum(abs(np.diff(angles))>np.pi/9)
        yield dict(slot=slot,scene=case['id'],policy=case['policy'],terrain=case['terrain'],shape=case['shape'],mass=mass,
                   entry_s=entry*DT,arrived=arrived,safe=safe,strict=strict,reason=row['reason'],
                   gap_m=gap,body_gap_m=body_gap(points,forests[slot]),tip_mm=row['tip_mm'],depth_mm=row['depth_mm'],goal_error=row['goal_error'],
                   last_mode=row['last_mode'],stalled=int(stalled),safe_stop=int(stopped),updates=len(updates),
                   blocked_loaded_stop=int(stopped_loaded),barrier_margin=-float(difference.max()) if blocked else None,
                   end_speed_max=float(velocity[-250:,slot].max()),
                   moving_updates=row['moving_updates'],measured_moving=int(live),changes_20deg=int(bends),p95_ms=row['planner_p95'],
                   min_spacing=float(distances[:,slot].min()),before=before,inside=inside,after=after,
                   initial_width=initial_width,transverse=transverse,terminal_width=terminal_width,
                   narrowing=narrowing,restored=restored,side_ok=int(side_ok),
                   cross_speed=float(np.mean(gate_speeds)) if crossed else None,gate_speeds=gate_speeds,
                   slew=float(row['slew']),support_losses=row.get('support_losses'),support_loss_ms=row.get('support_loss_ms'),
                   attachment_after_touch_s=delay,
                   deadlines=sum(event['mode']=='deadline' for event in events),
                   asymmetric=float(np.ptp(spans[slot],axis=1).max()),**motion,
                   min_command=float(spans[slot].min()),passage=passage['width'] if passage else None,
                   crossed=int(crossed),shrink=shrink,recovery=recovery,deform=int(deform),
                   safe_deform=int(deform and safe),first_s=row.get('first_s'),touch_speed=row.get('speed') if capture else None,
                   join_speed=row.get('join_speed'),join_min_4s=row.get('join_min_4s'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folders',type=Path,nargs='+')
    parser.add_argument('--csv',type=Path)
    args = parser.parse_args()
    all_rows = []
    for folder in args.folders:
        rows = list(evaluate(folder))
        print(folder.name,len(rows),{key:sum(row[key] for row in rows) for key in
              ('arrived','safe','strict','crossed','deform','safe_deform','safe_stop','blocked_loaded_stop')})
        for row in rows:
            if not row['strict'] or row['crossed'] and not row['deform']:
                print(row['scene'],row['reason'],row['last_mode'],row['shrink'],round(row['gap_m'],3))
        all_rows.extend(dict(batch=folder.name,**row) for row in rows)
    if args.csv:
        save_csv(args.csv,all_rows)


if __name__=='__main__':
    main()
