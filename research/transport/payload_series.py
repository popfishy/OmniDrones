"""Run paired unknown-load transport on a route released by the nominal review."""

import argparse
from pathlib import Path

import numpy as np

from research.common.runtime import read, write
from research.transport.connector_series import flight
from research.transport.flight import circle_review_pass, tracking_pass
from research.transport.gates import rows
from research.transport.payload_cases import SPLITS, payload_batch


ROUTES = {'paper-circle': ('marginarc','sharing','blend'),
          'spatial': ('hspatial','wrench','relief'),
          'figure-eight': ('asymmetric','sharing','liftblend')}


def assignments(split):
    base, count = SPLITS[split]
    if split == 'develop':
        for observer in ('S4','S0','S2','S3','S1'):
            for start in range(base,base+count,9):
                yield observer, start, 2, 'none'
        for stress in ('bias','occlusion'):
            yield 'S4', base, 2, stress
    elif split in ('test','retest'):
        for start in range(base,base+count,9):
            yield 'S4', start, 2, 'none'
        for start in (base,base+9):
            yield 'S4', start, 1, 'none'
            yield 'S0', start, 2, 'none'
    else:
        raise ValueError('Choose development or test')


def completed(root,route,variant,method,split,load_trim='none'):
    batches = {}
    sources = [root/'episodes']
    if split=='develop' and load_trim!='none':
        sources.append(root/'pilots')
    for folder in (path for source in sources for path in source.glob('loaded-'+route+'-*')):
        config = read(folder/'config.json')
        expected_trim = load_trim if config.get('observer')=='S4' else 'none'
        if config.get('load_trim','none')!=expected_trim:
            continue
        if (config.get('payload_split'),config['variant'],config['method']) != (split,variant,method):
            continue
        key = config['observer'],config['base'],config['ms'],config['sensor_stress']
        if key not in set(assignments(split)):
            continue
        if key in batches or not (folder/'episodes.csv').is_file() or (folder/'abort.json').exists():
            raise ValueError(f'Duplicate, running or aborted assignment: {folder}')
        batch = rows(folder/'episodes.csv')
        if split=='retest' and (not config.get('rate_limited') or any('first_slew' not in row for row in batch)):
            raise ValueError(f'Rate-limited flight required: {folder}')
        expected = payload_batch(split,key[1],9)
        if (config['attachment_profile']!='D' or config['planner']!='dynamic-minco' or config['net']!='msd'
                or not config['preload'] or config['shared_nodes'] or config['center_route']!=(route=='spatial')
                or config.get('diagnostic_level') is not None or config['count']!=9 or config['payload_mass']!=.2
                or not config['soft_seat'] or not config['review'] or config['contact_model']!='smooth'
                or config['level']!=2 or config['lead']!=.18 or config['preview']!=3 or config['preopen']
                or config['payload_scenarios']!=expected or read(folder/'audit.json')['rejected']
                or [int(item['scene']) for item in batch]!=[case['id'] for case in expected]):
            raise ValueError(f'Unexpected assignment: {folder}')
        scenes = read(folder/'scenes.json')
        if ([item['payload'] for item in scenes]!=expected or any(int(row['group'])!=case['group']
                or row['shape']!=case['shape'] or float(row['mass_kg'])!=case['mass_kg']
                for row,case in zip(batch,expected))):
            raise ValueError(f'Incorrect geometry: {folder}')
        batches[key] = folder, batch, scenes
    return batches


def summarize(batches,split):
    if set(batches)!=set(assignments(split)):
        raise ValueError('Incomplete groups')
    by_group = {}
    scenes = {}
    for (observer,base,ms,stress),(folder,batch,actual) in batches.items():
        if scenes.setdefault(base,actual)!=actual:
            raise ValueError(f'Mismatched paired scenes in {folder}')
        by_group.setdefault(f'{observer}-{ms}-{stress}',[]).extend(batch)
    result = {}
    for key,group in by_group.items():
        errors = np.percentile([float(row['mass_error_g']) for row in group],[50,90])
        if not np.isfinite(errors).all():
            raise ValueError('Missing mass estimate')
        passed = [int(row['passed']) for row in group]
        tracking = sorted(float(row['rms']) if row['rms'] else np.inf for row in group)
        percentiles = [float(np.percentile(tracking,percent)) if np.isfinite(tracking[int(np.ceil(percent*(len(group)-1)/100))])
                       else None for percent in (50,90)]
        result[key] = dict(count=len(group),passed=sum(passed),arrived=sum(int(row['arrived']) for row in group),
                           by_group=[sum(int(row['passed']) for row in group if int(row['group'])==index) for index in range(9)],
                           tracking=bool(tracking_pass(group,'loaded')),rmse_m=percentiles,mass_error_g=errors.tolist(),
                           mass_pass=bool(errors[0]<=15 and errors[1]<=30),
                           peak_mm=1000*max(float(row['tip']) for row in group))
    if split in ('test','retest'):
        success = {int(row['scene']) for row in by_group['S4-2-none'] if int(row['passed'])==1}
        paired = by_group['S4-1-none']
        common = sum(int(row['passed'])==1 and int(row['scene']) in success for row in paired)
        main = result['S4-2-none']
        result['common'] = common
        result['paired_2ms'] = len(success.intersection(int(row['scene']) for row in paired))
        result['accepted'] = (main['passed']>=81 and min(main['by_group'])>=8 and common>=15
                              and all(result[key]['tracking'] and result[key]['mass_pass']
                                      for key in ('S4-2-none','S4-1-none')))
    return result


def run(root,route,variant,method,empty_evidence,split,load_trim='none'):
    if split!='develop' and (variant,method,load_trim)!=ROUTES[route]:
        raise ValueError('Test runs use only the selected route and compensation settings')
    if split!='develop' and read(root/'diagnostics'/'selected.json')!={key:list(value) for key,value in ROUTES.items()}:
        raise ValueError('Run acceptance after completing all three development series')
    if not circle_review_pass(root,'loaded',variant,.18,method,3,False,False,2,'D',.2,route,'smooth'):
        raise ValueError('Nominal paired review has not passed')
    if split!='develop':
        summarize(completed(root,route,variant,method,'develop',load_trim),'develop')
    done = completed(root,route,variant,method,split,load_trim)
    for key in assignments(split):
        if key in done:
            continue
        observer,base,ms,stress = key
        flight(root,'loaded',route,2,variant,base,9,ms,True,method=method,empty_evidence=empty_evidence,
               contact_model='smooth',payload_split=split,observer=observer,sensor_stress=stress,
               load_trim=load_trim if observer=='S4' else 'none')
    result = summarize(completed(root,route,variant,method,split,load_trim),split)
    suffix = '-'+load_trim if load_trim!='none' else ''
    write(root/'diagnostics'/f'{route}-{variant}-{method}-{split}{suffix}.json',result)
    print(result,flush=True)


def acceptance(root,empty_evidence,split='test'):
    for route,(variant,method,trim) in ROUTES.items():
        development = completed(root,route,variant,method,'develop',trim)
        summarize(development,'develop')
        if any(not read(folder/'config.json').get('rate_limited') for folder,_,_ in development.values()):
            raise ValueError('Run fresh development with the rate-limited controller')
        if not circle_review_pass(root,'loaded',variant,.18,method,3,False,False,2,'D',.2,route,'smooth'):
            raise ValueError(f'Incomplete nominal review: {route}')
    selection = root/'diagnostics'/'selected.json'
    settings = {route:list(values) for route,values in ROUTES.items()}
    if selection.exists():
        if read(selection)!=settings:
            raise ValueError('Cannot change the selected settings during testing')
    else:
        write(selection,settings)
    for route,(variant,method,trim) in ROUTES.items():
        run(root,route,variant,method,empty_evidence,split,trim)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('route',choices=(*ROUTES,'acceptance','retest'))
    parser.add_argument('variant')
    parser.add_argument('method',choices=('sharing','wrench','allocated'),nargs='?')
    parser.add_argument('empty_evidence',type=Path,nargs='?')
    parser.add_argument('split',choices=('develop','test'),nargs='?')
    parser.add_argument('--load-trim',choices=('none','blend','relief','liftblend','tangent'),default='none')
    args = parser.parse_args()
    if args.route in ('acceptance','retest'):
        if args.method or args.empty_evidence or args.split or args.load_trim!='none':
            parser.error('Use ROOT acceptance EMPTY_EVIDENCE')
        acceptance(args.root,Path(args.variant),'retest' if args.route=='retest' else 'test')
    elif not args.split:
        parser.error('Use ROOT ROUTE VARIANT METHOD EMPTY_EVIDENCE SPLIT')
    else:
        run(**vars(args))
