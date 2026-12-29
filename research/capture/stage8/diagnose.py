"""Run a matched pre-seated control or a one-factor A4 intervention."""

import argparse
from datetime import datetime
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
from omegaconf import open_dict

from omni_drones import init_simulation_app
from research.capture.stage7.reference import SOURCE, scenario
from research.common.runtime import evaluation_config, read, write
from research.transport.pure import fly
from research.transport.payload_series import ROUTES
from .plans import route_data


def preloaded(root, route, base, count):
    variant,method,trim = ROUTES[route]
    for source in sorted((SOURCE/'episodes').glob('loaded-'+route+'-*')):
        cfg = read(source/'config.json')
        if (cfg['base'],cfg['observer'],cfg['load_trim'],cfg['sensor_stress'],cfg['method'])==(7710000,'S4',trim,'none',method):
            break
    else:
        raise RuntimeError('Missing Stage 6 reference')
    if read(source/'audit.json')['rejected']:
        raise ValueError('Rejected Stage 6 reference')
    cases = [scenario(base+slot,'generalization') for slot in range(count)]
    cfg.update(base=base,count=count,payload_scenarios=cases,payload_split='diagnostic',variant=variant)
    args = argparse.Namespace(**cfg)
    args.output = SOURCE/'episodes'
    folder = root/'episodes'/('D0-'+route+datetime.now().strftime('-%H%M%S-%f'))
    folder.mkdir(parents=True)
    write(folder/'config.json',dict(cfg,output=str(folder),source=str(source)))
    write(folder/'scenes.json',cases)
    with np.load(source/'plan.npz') as data:
        plan = dict(data)
    commands,reference,force,normal,points,durations = route_data(route)
    np.testing.assert_array_equal(plan['durations'],durations)
    commands = commands.copy()
    if 'correction' in plan:
        correction = plan['correction']
        commands[:,2] += correction[:,None] if correction.ndim==2 else correction
    if 'turn_shift' in plan:
        commands += plan['turn_shift'][:,:,None]
    plan.update(commands=commands,reference=reference,force=force,normal=normal,corridor=points)
    config = evaluation_config(count,False,'NetTransport',['task.sim.dt=0.002','task.mode=loaded'])
    config.task.net,config.task.attachment_profile = 'msd','D'
    with open_dict(config.task):
        config.task.payload_scenarios,config.task.observer,config.task.sensor_stress = cases,'S4','none'
    config.task.env.max_episode_length = 875+int(np.ceil(durations.sum()/.008))
    app = init_simulation_app(config)
    try:
        fly(config,args,folder,plan)
    finally:
        app.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--route',choices=ROUTES,default='paper-circle')
    parser.add_argument('--base',type=int,default=8800000)
    parser.add_argument('--count',type=int,default=36)
    parser.add_argument('--group',choices=['D0','D1','D2','D3','early','late'],required=True)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    if shutil.disk_usage(args.output).free<30*1024**3:
        raise RuntimeError('Less than 30 GB free')
    if args.group=='D0':
        preloaded(args.output,args.route,args.base,args.count)
        return
    stage = 'generalization' if args.group=='D1' else 'mission'
    flags = {'D3':['--brake-filter','.14'],'early':['--overlap','2.8'],'late':['--overlap','1.8']}
    subprocess.run([sys.executable,'-m','research.capture.stage7.run','--output',str(args.output),'--stage',stage,
        '--base',str(args.base),'--count',str(args.count),'--speed','4.97','--height','-.425','--pitch','.16',
        '--rise','.35','--spread','-.038','--intercept','.0003','.1635','-.1713','-.4342','.51','.0061',
        *flags.get(args.group,[])],check=True)


if __name__=='__main__':
    main()
