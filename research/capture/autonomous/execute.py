"""Fly coordinated reference bundles with live or scripted retargeting in Isaac Sim."""

import argparse
from pathlib import Path
import shutil
import traceback

import numpy as np
from omegaconf import open_dict

from omni_drones import init_simulation_app
from research.common.runtime import evaluation_config,read,save_csv,write
from research.capture.stage8.scenarios import draw
from research.transport.payload_cases import draw_payload
from research.capture.stage7.reference import DT
from .calibrate import fly


def load(folder,level,index,ms,overview):
    stem = folder/f'{level}-{index:03}'
    record = read(stem.with_suffix('.json'))
    scene = record['scene']
    seed = scene['seed']
    case = draw(seed,index+9,'wide')
    case.update(draw_payload(seed,index+9))
    case.update(record['stats'])
    case.update(start=[*scene['start'],3.2],goal=[*scene['goal'],3.2],yaw=scene['yaw'],level=level,
                baseline=scene['baseline'],index=index,method='joint',cushion=record['cushion'],overview=overview,ms=ms)
    with np.load(stem.with_suffix('.npz')) as arrays:
        ref = tuple(arrays[key] for key in arrays.files)
    return case,ref,scene['columns']


def extend(ref,ticks):
    if ticks<len(ref[0]):
        raise ValueError('Horizon shorter than first reference')
    return tuple(array[np.arange(ticks).clip(max=len(array)-1)] for array in ref)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('routes',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--levels',type=int,nargs='+',choices=(1,2,3),default=[1,2,3])
    parser.add_argument('--index',type=int,default=0)
    parser.add_argument('--count',type=int,default=1)
    parser.add_argument('--ms',type=int,choices=(1,2),default=2)
    parser.add_argument('--seconds',type=float)
    parser.add_argument('--video',action='store_true')
    view = parser.add_mutually_exclusive_group()
    view.add_argument('--overview',action=argparse.BooleanOptionalAction)
    view.add_argument('--follow-3d',action='store_true',help='Wide oblique tracking camera (default for --video)')
    parser.add_argument('--interactive',action='store_true')
    parser.add_argument('--events',type=Path)
    parser.add_argument('--workers',type=int,default=4)
    args = parser.parse_args()
    if args.follow_3d and not args.video:
        parser.error('Use --follow-3d with --video')
    if args.overview is None:
        args.follow_3d = args.video
        args.overview = not args.follow_3d
    if args.video and args.interactive or (args.video or args.interactive) and len(args.levels)*args.count!=1:
        parser.error('Select one scene and one display mode')
    args.output.mkdir(parents=True)
    if shutil.disk_usage(args.output).free<30*1024**3:
        raise RuntimeError('Disk limit')
    cases,refs,forests,rejected = [],[],[],[]
    for index in range(args.index,args.index+args.count):
        for level in args.levels:
            if not (args.routes/f'{level}-{index:03}.json').exists() and not (args.events or args.interactive or args.video):
                from .review import rows
                row = next(row for row in rows(args.routes,'planning.csv') if int(row['index'])==index and int(row['level'])==level)
                if row['planned']!='0':
                    raise FileNotFoundError(f'Missing planned reference for {level}-{index:03}')
                rejected.append(dict(row,slot=len(rejected)))
                continue
            case,ref,trees = load(args.routes,level,index,args.ms,args.overview)
            if args.video:
                case['follow_3d'] = args.follow_3d
            ticks = int(round(args.seconds/DT))+1 if args.seconds else len(ref[0])+375
            if args.interactive:
                ticks = max(ticks,15001)
            refs.append(extend(ref,ticks))
            cases.append(case)
            forests.append(trees)
    if rejected:
        save_csv(args.output/'rejected.csv',rejected)
    if not cases:
        return
    write(args.output/'scenes.json',cases)
    write(args.output/'config.json',{key:str(value) if isinstance(value,Path) else value for key,value in vars(args).items()})
    cfg = evaluation_config(len(cases),args.video or args.interactive,'NetTransport',
                            ['task.mode=loaded',f'task.sim.dt={args.ms/1000}'])
    cfg.headless = not args.interactive
    if args.video or args.interactive:
        cfg.viewer.resolution = [1920,1080]
    cfg.task.net,cfg.task.attachment_profile = 'msd','D'
    with open_dict(cfg.task):
        cfg.task.observer,cfg.task.payload_scenarios = 'S4',read(args.output/'scenes.json')
        cfg.task.forest_preload = True
    cfg.task.env.max_episode_length = max(len(ref[0]) for ref in refs)-1
    online = None
    if args.events or args.interactive:
        from .online import Dispatcher
        online = Dispatcher(args,cases,refs,forests)
    app = init_simulation_app(cfg)
    try:
        fly(cfg,args.output,cases,refs,True,forests,args.video,online)
    except BaseException as error:
        traceback.print_exc()
        write(args.output/'abort.json',dict(reason=str(error),allocated=len(cases)))
        raise
    finally:
        if online:
            online.close()
        app.close()


if __name__=='__main__':
    main()
