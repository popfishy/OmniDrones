"""Replay the control period containing the first low-support physics sample."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from research.common.runtime import read, save_csv
from research.transport.mission import score
from research.transport.payload_cases import physical_config
from research.transport.prediction import contact_state, inputs, predict, projection, rollout_function


def replay(root,folder,slot):
    config = physical_config(read(folder/'config.json'),slot)
    steps = 8//config['ms']
    with np.load(folder/'trace.npz') as data:
        trace = data['data'][:,slot].astype(float)
        origin = data['origins'][slot]
    contact = contact_state(folder,config)[:,slot]
    support = np.load(folder/'support.npz')['samples'][:,slot]
    bad = (support[:,0]<.10) | (support[:,1]==0)
    index = np.flatnonzero(bad & (np.arange(len(bad))>=500*steps))[0]
    tick = index//steps
    initial,commands = inputs(trace,origin,contact,config['ms'],steps,True)
    result = score(trace,dict(np.load(folder/'plan.npz')),SimpleNamespace(**config),slot,support)
    records = []
    for subdivisions in (steps,2*steps):
        if subdivisions!=steps:
            initial,commands = inputs(trace,origin,contact,config['ms'],subdivisions,True)
        prediction = predict(rollout_function(root,config),initial[tick-1],commands[tick-1:tick],
                             config,True,projection(np.empty((108,0))))[0]
        records.append(dict(slot=slot,scene=config['base']+slot,route=config['route'],first_tick=tick+1,
                            sample_in_tick=index%steps+1,source_ms=config['ms'],prediction_ms=8/subdivisions,
                            vertical_n=support[index,0],prior_n=support[index-1,0],next_n=support[index+1,0],
                            upward=int(support[index,1]),depth=support[index,3],replay_min_n=prediction[19],
                            replay_support=int(prediction[20]),normal_count=int(np.any(contact[tick-1,7:].reshape(60,3),axis=1).sum()),
                            arrived=result['arrived'],passed=result['passed'],full_common=result['full_common']))
    return records


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('folders',nargs='+',type=Path)
    parser.add_argument('--slot',type=int,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    save_csv(args.output,[record for folder in args.folders for record in replay(args.root,folder,args.slot)])
