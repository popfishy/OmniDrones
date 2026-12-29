"""Summarize Stage 8 functional evidence without pooling simulation steps."""

import argparse
import csv
from pathlib import Path

import numpy as np

from research.common.runtime import read


def rows(folder,name='episodes.csv'):
    with (folder/name).open() as stream:
        return list(csv.DictReader(stream))


def distinct_flight(events):
    switches = [event for event in events if event['status']=='switched']
    if not switches or any('position' not in event for event in switches):
        return False
    goals = np.array([switches[0]['previous_goal'],*[event['goal'] for event in switches]])[:,:2]
    distances = np.linalg.norm(goals[:,None]-goals,axis=2)
    if distances[np.triu_indices(len(goals),1)].min()<4.:
        return False
    if len(switches)==1:
        return bool(switches[0].get('prior_arrival') and distances[0,1]>=9. and switches[0]['kind']=='global')
    positions = np.array([event['position'] for event in switches])[:,:2]
    displacement = np.linalg.norm(np.diff(positions,axis=0),axis=1)
    return (len(switches)==10 and displacement.min()>=2. and np.ptp(positions,axis=0).min()>=6.
            and sum(event['kind']=='global' for event in switches)>=3
            and sum(event['actual_speed']>=.5 for event in switches)>=5)


def assess(planning,matrix,extended,long=None):
    planned = rows(planning,'planning.csv')
    first,second = rows(matrix),rows(extended)
    changes,later = read(matrix/'events.json'),read(extended/'events.json')
    if long:
        replacement = rows(long)
        if len(second)!=30 or [row['id'] for row in replacement]!=[row['id'] for row in second[27:]]:
            raise ValueError('Long replay requires the same three scenarios')
        for row in second[:27]:
            if int(row['updates'])>1:
                raise ValueError('Repeated-goal controller changed; replay the full group')
        second = second[:27]+replacement
        later = [event for event in later if event['slot']<27]+[dict(event,slot=event['slot']+27) for event in read(long/'events.json')]
    if len(first)!=27 or len(second)!=30 or len(planned)!=108:
        raise ValueError('Incomplete functional matrix')
    if len({row['id'] for row in first+second})!=57 or {row['ms'] for row in first+second}!={'2'}:
        raise ValueError('Duplicate scenes or mixed simulation steps')
    counts = {}
    def check(name,values,minimum,total):
        if len(values)!=total:
            raise ValueError(f'Incorrect allocation: {name}')
        counts[name] = (sum(values),minimum,total)
    for level in ('1','2','3'):
        check('F'+level,[int(row['planned']) for row in planned if row['level']==level],34,36)
    def success(row):
        return int(row['functional'])==1 and int(row['updates'])>0
    check('change',[success(row) for row in first],23,27)
    check('nonzero',[success(row) and int(row['nonzero'])>0 for row in first],23,27)
    for index,name in enumerate(('replace','return'),1):
        check(name,[success(row) for row in first if int(row['index'])%3==index],7,9)
    def distinct(slot):
        return distinct_flight([event for event in later if event['slot']==slot])
    check('continue',[success(row) and distinct(slot) for slot,row in enumerate(second[:9])],8,9)
    check('reject',[success(row) for row in second[9:27]],18,18)
    check('long_switch',[int(row['updates'])>0 for row in second[27:]],3,3)
    check('long_complete',[success(row) and int(row['updates'])==10 and distinct(slot)
                           for slot,row in enumerate(second[27:],27)],1,3)
    passed = True
    for name,(count,minimum,total) in counts.items():
        print(name,f'{count}/{total}',f'minimum={minimum}')
        passed &= count>=minimum
    events = changes+later
    valid = [event for event in events if event['status'] not in ('superseded','invalid_goal')]
    switched = [event for event in valid if event['status']=='switched']
    late = sum(event['wall_s']>2. or event.get('received',event['switch'])>event['switch'] for event in switched)
    print('requests',len(switched),len(valid),'late',late)
    passed &= len(switched)>=.9*len(valid) and late==0
    for kind,limit in [('local',.5),('global',2.)]:
        durations = [event['wall_s'] for event in valid if event.get('kind')==kind]
        percentile = np.percentile(durations,95) if durations else np.inf
        print(kind,len(durations),'p95',round(percentile,4))
        passed &= percentile<=limit
    return passed


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('planning','matrix','extended'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--long',type=Path)
    args = parser.parse_args()
    passed = bool(assess(args.planning,args.matrix,args.extended,args.long))
    print('Stage 8 functional:',passed)
    raise SystemExit(0 if passed else 1)
