"""Run a screened 3 N development and paired review series in Isaac Sim 4.1."""

import argparse
import fcntl
from pathlib import Path
import subprocess
import sys
import time

from research.common.runtime import read
from research.transport.flight import check_tracking, circle_review_pass, short_window_model, tracking_pass
from research.transport.gates import rows


def flight(root, mode, route, level, variant, base, count, ms, review, video=False, method='sharing',
           mass=.2, empty_evidence=None, sample=False, contact_model='legacy', payload_split=None,
           observer='none', sensor_stress='none', load_trim='none'):
    output = root/('video' if video else 'episodes')
    label = f'{mode}-{route}-{level}-{variant}-{base}-{count}-{ms}' + ('-video' if video else '')
    if method!='sharing':
        label += '-'+method
    if payload_split:
        label += f'-{payload_split}-{observer}-{sensor_stress}'
    if load_trim!='none':
        label += '-'+load_trim
    log = root/'logs'/f'{label}.log'
    command = [sys.executable,'-m','research.transport.run',route,'--mode',mode,'--level',str(level),
               '--net','msd','--preload','--attachment-profile','D','--planner','dynamic-minco',
               '--calibration',str(root),'--method',method,'--lead','.18','--preview','3','--variant',variant,
               '--base',str(base),'--count',str(count),'--ms',str(ms),'--output',str(output)]
    if mode=='loaded':
        command.extend(['--contact-model',contact_model,'--payload-mass',str(mass)])
        if contact_model=='legacy':
            command.append('--shared-nodes')
        if empty_evidence:
            command.extend(['--empty-evidence',str(empty_evidence)])
    if review:
        command.append('--review')
        if mode=='loaded' and not payload_split:
            command.append('--rotate-payload')
        if route=='spatial':
            command.append('--center-route')
    if video:
        command.append('--video')
    if payload_split:
        command.extend(['--payload-split',payload_split,'--observer',observer,'--sensor-stress',sensor_stress,'--soft-seat'])
        command.extend(['--load-trim',load_trim])
    with (root/'logs'/'flight.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        while int(subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=memory.free','--format=csv,noheader,nounits'])) < (8000 if video else 4600):
            time.sleep(15)
        print(' '.join(command),flush=True)
        with log.open('x') as stream:
            subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT,check=True)
    if '[Error]' in log.read_text() or 'COMPLETE' not in log.read_text():
        raise RuntimeError(f'Isaac error: {log}')
    candidates = []
    for folder in output.glob(f'{mode}-{route}-*'):
        config = read(folder/'config.json')
        if config.get('load_trim','none')!=load_trim:
            continue
        if (config.get('payload_split'),config.get('observer','none'),config.get('sensor_stress','none'))!=(payload_split,observer,sensor_stress):
            continue
        if (config['level'],config['variant'],config['base'],config['count'],config['ms'],config['method'])==(level,variant,base,count,ms,method):
            candidates.append(folder)
    folder, = candidates
    records = rows(folder/'episodes.csv')
    passed = sum(int(row['passed']) for row in records)
    print(folder,passed,'/',count,'peak mm',max(float(row['tip']) for row in records)*1000,flush=True)
    if len(records)!=count or [int(row['scene']) for row in records]!=list(range(base,base+count)):
        raise RuntimeError('Incomplete run')
    if not review and not video and 7300000<=base<7400000:
        if sample and any(row['failures'] for row in records):
            raise RuntimeError(f'Safety failure in mass sample: {folder}')
        if not sample and (passed<count-int(count==10) or not tracking_pass(records,mode)):
            raise RuntimeError(f'Development failed: {folder}')
        predictions = check_tracking(root,folder,indi=short_window_model(route,mode,'D'))
        print(predictions,flush=True)
        if any(stats['cases']!=count or stats['rejected'] for stats in predictions.values()):
            raise RuntimeError(f'Failed prediction: {folder}')
    return records


def series(root,mode,route,level,variant,base,review,stage,method='sharing',mass=.2,empty_evidence=None,contact_model='legacy'):
    if mode=='empty' and (mass!=.2 or empty_evidence):
        raise ValueError('Payload settings require loaded mode')
    def run(scene,count,ms,review=False,video=False):
        return flight(root,mode,route,level,variant,scene,count,ms,review,video,method,mass,empty_evidence,stage=='sample',contact_model)
    if stage=='sample':
        if mode!='loaded' or mass==.2 or not 7330000<=base<7340000:
            raise ValueError('Use known mass spot-check scenes')
        run(base,5,2)
        run(base,2,1)
        return
    if stage=='compare':
        if not 7400000<=base<7499996:
            raise ValueError('Use dedicated comparison scenes')
        run(base,5,2)
        return
    if stage=='video':
        run(base,1,2,video=True)
        return
    if not 7300000<=base<7399970 or not 7500000<=review<7599980:
        raise ValueError('Use separate development and review scenes')
    if stage in ('all','pilot'):
        run(base,2,2)
    if stage in ('all','develop'):
        run(base+20,10,2)
    if stage not in ('all','review') or route=='brake-line':
        return
    first,second,paired = [run(scene,count,ms,True)
                           for scene,count,ms in ((review,10,2),(review+10,10,2),(review,5,1))]
    common = sum(left['passed']==right['passed']=='1' for left,right in zip(first,paired))
    print('common',common,'/5',flush=True)
    if not circle_review_pass(root,mode,variant,.18,method,3,False,mode=='loaded' and contact_model=='legacy',level,'D',mass,route,contact_model):
        raise RuntimeError('Route review failed')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('mode',choices=['empty','loaded'])
    parser.add_argument('route',choices=['paper-circle','brake-line','spatial','figure-eight'])
    parser.add_argument('level',type=int)
    parser.add_argument('variant')
    parser.add_argument('base',type=int)
    parser.add_argument('review',type=int)
    parser.add_argument('--stage',choices=['all','pilot','develop','review','video','compare','sample'],default='all')
    parser.add_argument('--mass',type=float,choices=(.1,.2,.3),default=.2)
    parser.add_argument('--empty-evidence',type=Path)
    parser.add_argument('--contact-model',choices=['smooth','legacy'],default='legacy')
    parser.add_argument('--method',choices=['allocated','predictive','separated','sharing','wrench'],default='sharing')
    series(**vars(parser.parse_args()))
