"""Prepare independent coordinated transport references before starting Kit."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
import shutil

import numpy as np

from research.common.runtime import read,write,save_csv
from .forest import map_batch
from .transport import make_reference,forecast,compensate,norm,gate


PREVIOUS = Path('quality_reports/26-12-28-net_forest_transport')
CUSHION = 1.72


def prepare(spec):
    source,output,speed = spec
    scene = read(source)
    model = read(PREVIOUS/'impulse.json')
    model['brake_preview'] = True
    started = perf_counter()
    failures = []
    result = dict(level=scene['level'],index=scene['index'],seed=scene['seed'],planned=0,reason='',seconds=0.)
    for limit in sorted({speed,min(speed,2.),min(speed,1.5)},reverse=True):
        try:
            ref,stats = make_reference(scene,limit,shaping=.18,rapid=limit>=3.,joint=True,allow_stops=True)
            compensate(ref,model)
            if norm(ref[1][:,2]).max()>6.:
                raise ValueError('command')
            predicted = forecast(output.parent,scene,ref,CUSHION)
            if predicted['hypotheses']!=9:
                raise ValueError('forecast:'+predicted['predicted_failed'])
        except ValueError as error:
            failures.append(f'{limit}:{error}')
            continue
        np.savez_compressed(output/(source.stem+'.npz'),*ref)
        write(output/source.name,dict(scene=scene,stats=stats,cushion=CUSHION,forecast=predicted))
        result['planned'] = 1
        break
    result.update(reason='|'.join(failures),seconds=perf_counter()-started)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('maps',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--count',type=int,default=9)
    parser.add_argument('--generate',type=int)
    parser.add_argument('--speed',type=float,default=2.)
    parser.add_argument('--workers',type=int,default=6)
    args = parser.parse_args()
    if not 1.<args.speed<=3.5 or not gate(PREVIOUS/'review-low'):
        parser.error('Requires a valid speed and low-speed review')
    args.output.mkdir(parents=True)
    if shutil.disk_usage(args.output).free<30*1024**3:
        raise RuntimeError('Disk limit')
    if args.generate:
        map_batch(args.maps,args.generate,args.count)
    from .screen import model
    model(args.output.parent)
    jobs = [(args.maps/f'{level}-{index:03}.json',args.output,args.speed)
            for index in range(args.count) for level in range(1,4)]
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for slot,result in enumerate(pool.map(prepare,jobs)):
            print(result,flush=True)
            rows.append(dict(slot=slot,**result))
    save_csv(args.output/'planning.csv',rows)


if __name__=='__main__':
    main()
