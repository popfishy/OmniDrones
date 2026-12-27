"""Summarize completed transport flights and retain early failures in the denominator."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from research.common.runtime import read,save_csv
from research.transport.flight import tracking_pass
from research.transport.gates import rows
from research.transport.mission import score


def flight_result(folder):
    config = read(folder/'config.json')
    records = rows(folder/'episodes.csv')
    trace = np.load(folder/'trace.npz')['data']
    support = np.load(folder/'support.npz')['samples']
    plan = dict(np.load(folder/'plan.npz'))
    stats = [score(trace[:,slot],plan,SimpleNamespace(**config),slot,support[:,slot])
             for slot in range(config['count'])]
    if [item['passed'] for item in stats]!=[int(row['passed']) for row in records]:
        raise ValueError(f'Score mismatch in {folder}')
    seconds = trace[624:]
    speeds = [speed for item in stats for _,speed,_ in item['windows'] if speed is not None]
    rms = [item['rms'] if item['rms'] is not None else np.inf for item in stats]
    times = []
    for filename in ('allocation.npz','prediction-control.npz'):
        if (folder/filename).exists():
            times = np.load(folder/filename)['allocation_ms']
    full = support[500*(8//config['ms']):]
    low = (full[:,:,0]<.1)|(full[:,:,1]==0)
    return dict(slot=config['base'],folder=folder.name,route=config['route'],variant=config['variant'],
                control=config['method'],observer=config.get('observer','none'),stress=config.get('sensor_stress','none'),
                trim=config.get('load_trim','none'),split=config.get('payload_split'),
                ms=config['ms'],count=len(records),passed=sum(item['passed'] for item in stats),
                arrived=sum(item['arrived'] for item in stats),safe=sum(not row['failures'] for row in records),
                stable=sum(item['ready'] for item in stats),difficulty=sum(item['difficulty'] for item in stats),
                tracking=int(tracking_pass(records,'loaded')),median_m=np.median(rms),
                p90_m=np.percentile(rms,90) if np.isfinite(sorted(rms)[int(np.ceil(.9*(len(rms)-1)))]) else np.inf,
                min_completed_window=min(speeds,default=None),tip_mm=1000*max(float(row['tip']) for row in records),
                depth_mm=1000*full[:,:,3].max(),low_steps=low.sum(),low_cases=low.any(0).sum(),min_fz=full[:,:,0].min(),
                cap_ticks=(trace[:,:,232:236]>=3.).any(-1).sum(),motor_ticks=seconds[:,:,224:228].any(-1).sum(),
                rank_min=seconds[:,:,222].min(),residual_n=seconds[:,:,220].mean(),degraded_rate=seconds[:,:,221].mean(),
                slew_n_s=np.abs(np.diff(trace[:,:,216:220],axis=0)).max()/.008,
                allocator_p90_ms=np.percentile(times,90) if len(times) else None)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    results = []
    for folder in sorted((args.root/'episodes').glob('loaded-*')):
        if not (folder/'episodes.csv').exists() or not (folder/'plan.npz').exists() or (folder/'abort.json').exists():
            continue
        result = flight_result(folder)
        results.append(result)
        print(result['route'],result['variant'],result['control'],result['observer'],result['slot'],result['ms'],
              result['passed'],result['arrived'],result['count'],round(result['tip_mm'],2),round(result['median_m'],4),
              result['low_steps'],round(result['min_fz'],3))
    save_csv(args.output,results)
