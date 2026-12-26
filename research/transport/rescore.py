"""Recompute valid-prefix diagnostics from live runs without modifying the raw batches."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from research.common.runtime import read,save_csv
from research.transport.mission import score


def collect(root):
    rows = []
    for folder in sorted((root/'episodes').iterdir()):
        if (folder/'abort.json').exists():
            args = read(folder/'config.json')
            for slot in range(args['count']):
                rows.append(dict(slot=slot,folder=folder.name,route=args['route'],mode=args['mode'],level=args['level'],
                                 method=args['method'],planner=args['planner'],ms=args['ms'],seed=args['base'],
                                 passed=0,cause=read(folder/'abort.json')['reason'] or 'aborted'))
            continue
        if not (folder/'trace.npz').exists() or not (folder/'plan.npz').exists():
            continue
        args = SimpleNamespace(**read(folder/'config.json'))
        trace = np.load(folder/'trace.npz')['data']
        plan = np.load(folder/'plan.npz')
        for slot,episode in enumerate(trace.transpose(1,0,2)):
            bad = np.flatnonzero(episode[:,30:39].any(1))
            stop = bad[0]+1 if len(bad) else len(episode)
            valid = episode[:stop]
            causes = ['tip','mesh','spacing','bounds','speed','collision','invalid','support','attitude']
            reason = '|'.join(name for name,flag in zip(causes,valid[-1,30:39]) if flag)
            force = np.linalg.norm(valid[:,48:60].reshape(-1,4,3),axis=-1)
            stats = score(episode,plan,args,slot)
            prefix = valid[624:795]
            common = float(np.sqrt(np.mean(np.sum((prefix[:,:3]-prefix[:,39:42])**2,axis=1)))) if len(prefix)==171 else None
            rows.append(dict(slot=slot,folder=folder.name,route=args.route,mode=args.mode,level=args.level,
                method=args.method,planner=args.planner,ms=args.ms,seed=args.base,sustained=getattr(args,'sustained',False),
                pace=getattr(args,'pace',1.),review=getattr(args,'review',False),
                first_failure=stop if len(bad) else 0,cause=reason,peak_tip=float(valid[:,26].max()),
                peak_mesh=float(valid[:,27].max()),min_spacing=float(valid[:,29].min()),depth=float(valid[:,28].max()),
                forces=force[-1].tolist(),corner_cap_ticks=int((force>=1.999).any(1).sum()),net_first_171=common,**stats))
    fields = dict.fromkeys(key for row in rows for key in row)
    return [dict(fields,**row) for row in rows]


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    results = collect(args.root)
    save_csv(args.output,results)
    for result in results:
        print(result['folder'],result['slot'],result['passed'],result['cause'],result['reached'],result['required'],result['prefix_rms'])
