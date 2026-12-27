"""Screen and dispatch shared-clock references for the open MSD net."""

from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d

from omni_drones.planning.net_attachment import profile, payload_mass, TIP_WARNING
from omni_drones.planning.net_minco import LEVELS
from research.common.runtime import read, save_csv, write
from research.transport.dynamic import balanced_reference, norm, screen
from research.transport.gates import rows
from research.transport.mission import corridor, rotation
from research.transport.prediction import (rollout_function, calibration_folders, contact_state, evaluate, inputs,
                                           load_scene, predict, projection, summarize, support_minimum)


def tracking(fields, lead, preview=0, correction=None):
    commands = fields['commands'].copy()
    shift = fields['corners'] - commands[:,0]
    compensation = 6.*(shift-shift[0])+5.*np.gradient(shift,.008,axis=0)+.2*commands[:,1]
    jerk = gaussian_filter1d(np.gradient(commands[:,2],.008,axis=0),5,axis=0)
    commands[:,2,:,:2] += lead*jerk[:,:,:2]-compensation[:,:,:2]
    commands[:,0] -= commands[0,0].copy()
    if preview:
        ticks = np.arange(len(commands))
        blend = np.clip(np.minimum(ticks,ticks[-1]-ticks)/80.,0.,1.)
        ahead = commands[np.minimum(ticks+preview,ticks[-1])]
        commands += (ahead-commands)*(blend**2*(3.-2.*blend))[:,None,None,None]
    if correction is not None:
        commands[:,2] += correction[:,None,:] if correction.ndim==2 else correction
    return commands


def spread_turns(plan, clock, correction, advance=0., all_turns=False, amplitude=.45):
    result = np.repeat(correction[:,None,:],4,axis=1)
    sides = np.sign(plan['shape'][[0,5,30,35],1])
    for center in plan['durations'].cumsum()[[2,8,14,20] if all_turns else [2,14]]:
        phase = np.clip((clock-center+.7+advance)/1.15,0.,1.)
        result[:,:,1] += amplitude*np.sin(np.pi*phase[:,None])**4*sides
    result[[0,-1]] = 0.
    return result


def hold_span(plan, clock, correction):
    phase = np.clip(np.minimum(clock,clock[-1]-clock)/1.25,0.,1.)
    blend = phase**3*(10.-15.*phase+6.*phase**2)
    result = np.repeat(correction[:,None,:],4,axis=1)
    result[:,:,:2] += .4*blend[:,None,None]*np.sign(plan['shape'][[0,5,30,35],:2])
    return result


EVEN_TURNS = {'fourturn': [1.,1.], 'exitturn': [0.,.55], 'asymmetric': [1.6,.55]}
TURN_SHIFTS = {'heave': (2,.16,1.6), 'inward': (1,.24,2.), 'earlyinward': (1,.54,2.),
               'tangent': (1,.54,2.), **dict.fromkeys(EVEN_TURNS,(1,.54,2.))}


def turn_shift(plan, clock, variant):
    centers = plan['durations'].cumsum()[[2,14]]
    axis, advance, amplitude = TURN_SHIFTS[variant]
    phase = (clock[:,None]-centers+advance)/.16
    position = -amplitude*.16**2*np.exp(-.5*phase**2).sum(1)
    if variant in EVEN_TURNS:
        phase = (clock[:,None]-plan['durations'].cumsum()[[8,20]]+.52)/.16
        position += 1.4*.16**2*np.exp(-.5*phase**2)@EVEN_TURNS[variant]
    velocity = np.gradient(position,.008)
    result = np.zeros((len(clock),3,3))
    result[:,:,axis] = np.stack((position,velocity,np.gradient(velocity,.008)),1)
    if variant=='tangent' or variant in EVEN_TURNS:
        phase = (clock[:,None]-centers+.28)/.26
        position = .09*.26*(phase*np.exp(-.5*phase**2))@np.array([1.,-1.])
        velocity = np.gradient(position,.008)
        result[:,:,0] = np.stack((position,velocity,np.gradient(velocity,.008)),1)
    result[[0,-1]] = 0.
    return result


def trial(root, scene, commands, reference, steps, indi=False, return_error=False):
    _,trace,origin,contact,config = scene
    initial = inputs(trace,origin,contact,2,4,False)[0][549]
    clock = np.arange(len(commands))*.008
    commands = commands.copy()
    commands[:,0] += trace[549,84:96].reshape(4,3)
    grid = np.arange((len(clock)-1)*steps)*(.008/steps)
    table = CubicSpline(clock,commands.reshape(-1,36))(grid).reshape(-1,steps,36)
    actual = predict(rollout_function(root, config, indi),initial,table,config,False,projection(np.empty((108,0))))
    deviation = actual[:,:3]-reference[1:,0]-trace[549,:3]
    if return_error:
        if actual[:,17].max()>.045 or support_minimum(actual)<.1:
            raise ValueError('Unsafe contact in command correction')
        return deviation
    error = norm(deviation)
    return dict(ms=8/steps,tip=actual[:,13:17].max(),demand=actual[:,18].max(),support=support_minimum(actual),
                depth=actual[:,17].max(),rmse=np.sqrt(np.mean(error**2)),peak=error.max())


def curvature_drive(reference):
    acceleration = gaussian_filter1d(reference[:,:,2,:2].astype(float),38,axis=0)
    jerk = np.gradient(acceleration,.008,axis=0)
    drive = 5.1*acceleration + 4.7*jerk + np.gradient(jerk,.008,axis=0)
    return drive[np.minimum(np.arange(len(drive))+34,len(drive)-1)]


def command_correction(root, scene, commands, reference):
    clock = np.arange(len(commands))*.008
    blend = np.clip(np.minimum(clock,clock[-1]-clock)/.65,0.,1.)
    correction = np.zeros((len(clock),3))
    for _ in range(2):
        adjusted = commands.copy()
        adjusted[:,2] += correction[:,None,:]
        deviation = trial(root,scene,adjusted,reference,8,return_error=True)
        error = gaussian_filter1d(deviation,16,axis=0)
        rate = np.gradient(error,.008,axis=0)
        drive = 5.*error+4.7*rate+np.gradient(rate,.008,axis=0)
        correction -= .5*drive[np.minimum(np.arange(len(clock))+12,len(drive)-1)]*blend[:,None]
    return correction


def development_correction(root, plan, clock, mode, payload):
    variant = 'turns' if mode=='empty' else 'smootharc'
    candidates = []
    for folder in (root/'episodes').glob(f'{mode}-figure-eight-*'):
        config = read(folder/'config.json')
        if (config.get('variant')==variant and config['level']==2 and config['method']=='sharing'
                and config['ms']==2 and config['count']==2 and not config['review'] and config['shared_nodes']==(mode=='loaded')
                and config['lead']==.18 and config['preview']==3 and not config['preopen']
                and 7300000<=config['base']<7400000 and config['base']%2==0
                and matches_physics(config,'D',.2) and (folder/'episodes.csv').exists()):
            candidates.append(folder)
    source, = candidates
    records = rows(source/'episodes.csv')
    if len(records)!=2 or not all(record['passed']=='1' for record in records):
        raise ValueError('Require a complete mirrored development pair')
    with np.load(source/'plan.npz') as previous:
        for key,value in plan.items():
            np.testing.assert_array_equal(previous[key],value)
        correction = previous.get('correction',0.)
    trace = np.load(source/'trace.npz')['data'][624:624+len(clock)].astype(float)
    actual = trace[:,:,6:9]+[0.,0.,.187] if payload else trace[:,:,:3]
    error = actual-trace[:,:,39:42]
    if not payload:
        error[:,:,2] = 0.
    error[:,1,1] *= -1.
    position = gaussian_filter1d(error.mean(1),32 if payload else 38,axis=0)
    velocity = np.gradient(position,.008,axis=0)
    drive = 5.1*position+4.7*velocity+np.gradient(velocity,.008,axis=0)
    preview = 20 if payload else 25
    drive[:,:2] = drive[np.minimum(np.arange(len(clock))+preview,len(clock)-1),:2]
    blend = np.clip(np.minimum(clock,clock[-1]-clock)/.65,0.,1.)
    return correction-(.24 if payload else .30)*blend[:,None]*drive, str(source)


def vertical_correction(root, plan, clock):
    source = development_pass(root,'loaded','spatial',2,'guarded',.18,'sharing',3,False,True,'D')
    if not source or not all(row['passed']=='1' for row in rows(source/'episodes.csv')):
        raise ValueError('Require complete loaded spatial development')
    with np.load(source/'plan.npz') as previous:
        for key,value in plan.items():
            np.testing.assert_array_equal(previous[key],value)
    trace = np.load(source/'trace.npz')['data'][624:624+len(clock)]
    error = gaussian_filter1d((trace[:,:,2]-trace[:,:,41]).astype(float).mean(1),12)
    rate = np.gradient(error,.008)
    drive = 5.1*error+4.7*rate+np.gradient(rate,.008)
    start = plan['durations'][:3].sum()
    blend = np.clip(np.minimum(clock-start+.25,start+1.95-clock)/.35,0.,1.)
    correction = np.zeros((len(clock),3))
    correction[:,2] = -.35*blend**2*(3.-2.*blend)*drive[np.minimum(np.arange(len(clock))+6,len(clock)-1)]
    return correction,str(source)


def check_model(root, source, mode, level, shared_nodes=False, contact_model='legacy'):
    windows = read(source/'model/msd'/mode/'windows.json')
    if (windows['net']!='msd' or windows['mode']!=mode or windows.get('shared_nodes',False)!=shared_nodes
            or windows.get('contact_model','legacy')!=contact_model):
        raise ValueError('Wrong model source')
    for drive in ('planned','measured'):
        stats = windows['metrics'][drive+'-0']
        if stats['cases']!=60 or stats['rejected']:
            raise ValueError('Full order probe prediction failed')
        for base in (7230000,7240000):
            stats = read(source/'diagnostics'/f'{mode}-{base}.json')[drive]
            if stats['cases']!=10 or stats['rejected']:
                raise ValueError('Maneuver check failed')
    static = rows(source/'diagnostics'/f'static-{mode}.csv')
    decay = [row for row in rows(source/'diagnostics'/f'decay-{mode}.csv') if int(row['modes'])==0]
    if len(static)!=60 or any(float(row['sag'])>.02 or float(row['force'])>.05 for row in static):
        raise ValueError('Static check failed')
    if len(decay)!=8 or any(float(row['error'])>.2 for row in decay):
        raise ValueError('Frequency check failed')
    stress = [row for row in rows(source/'diagnostics'/f'stress-{mode}.csv')
              if row['variant']=='fine' and int(row['level'])<=level]
    if len(stress)!=10*(level+1) or any(int(row['missed']) or int(row['late']) or int(row['missed_cap']) or
            float(row['tension'])>.2 or float(row['center'])>.1 or float(row['relative'])>.1 for row in stress):
        raise ValueError('Full order safety replay failed')


def validate_response(root, source, mode):
    output = root/'diagnostics'/'indi-response-v4'/mode
    output.mkdir(parents=True)
    results = {}
    for base,count,design in ((7200000,60,'transport'),(7230000,10,'maneuver'),(7240000,10,'maneuver')):
        batch = source if design=='transport' else root
        paths = [path for path in (batch/'episodes').glob(f'{mode}-probe-*') if (path/'trace.npz').exists()]
        selected = []
        for path in paths:
            config = read(path/'config.json')
            if (config['net']=='msd' and config['ms']==2 and config['design']==design and not config.get('decay')
                    and config['base'] in range(base,base+count,10) and config['count']==10):
                selected.append(path)
        if len(selected)*10 != count:
            raise ValueError('Incomplete or duplicated prediction probes')
        function = rollout_function(root,read(sorted(selected)[0]/'config.json'),True)
        cases = [evaluate(function,scene,False,projection(np.empty((108,0))),steps=8,warning_margin=.15)
                 for path in sorted(selected) for scene in load_scene(path,design)]
        if sorted(item['slot'] for item in cases)!=list(range(base,base+count)):
            raise ValueError('Incomplete or duplicated prediction probes')
        save_csv(output/f'{base}.csv',cases)
        results[str(base)] = summarize(cases)
    write(output/'summary.json',results)
    return results


def tracking_pass(records,mode):
    errors = sorted(float(row['rms']) if row['rms'] else np.inf for row in records)
    if not np.median(errors)<=(.15 if mode=='empty' else .20):
        return False
    if mode=='empty':
        return True
    upper = int(np.ceil(.9*(len(errors)-1)))
    return np.isfinite(errors[upper]) and np.percentile(errors,90)<=.30


def matches_physics(config, attachment_profile, mass, contact_model='legacy'):
    return (not config.get('payload_scenarios') and config.get('attachment_profile','A')==attachment_profile
            and payload_mass(config)==(mass if config['mode']=='loaded' else 0.)
            and config.get('contact_model','legacy')==contact_model)


def development_pass(root, mode, route, level, variant, lead, method='allocated', preview=0, preopen=False, shared_nodes=False,
                     attachment_profile='A', mass=.2, contact_model='legacy'):
    for folder in (root/'episodes').glob(f'{mode}-{route}-*'):
        if not (folder/'episodes.csv').exists() or not (folder/'audit.json').exists():
            continue
        config = read(folder/'config.json')
        if (config['mode'],config['route'],config['level'],config['planner'],config.get('variant','shaped'),
                config['count'],config['ms'],config.get('lead'))!=(mode,route,level,'dynamic-minco',variant,10,2,lead):
            continue
        if (not matches_physics(config,attachment_profile,mass,contact_model) or config.get('shared_nodes',False)!=shared_nodes
                or not 7300000<=config['base']<7400000 or read(folder/'audit.json')['rejected']
                or config.get('review') or config.get('plan_only') or config.get('spot_check') or config.get('method')!=method
                or config.get('preview',0)!=preview or config.get('preopen',False)!=preopen):
            continue
        records = rows(folder/'episodes.csv')
        if len(records)!=10 or sum(int(row['passed']) for row in records)<9:
            continue
        if 'common_reached' not in records[0]:
            from types import SimpleNamespace
            from research.transport.mission import score
            plan = dict(np.load(folder/'plan.npz'))
            plan['corridor'] = corridor(root/'planner/minco',route,level)
            traces = np.load(folder/'trace.npz')['data']
            records = [score(traces[:,slot],plan,SimpleNamespace(**config),slot) for slot in range(10)]
            if sum(row['passed'] for row in records)<9:
                continue
        if tracking_pass(records,mode):
            return folder
    return None


def short_window_model(route, mode, attachment_profile):
    return attachment_profile=='D' and (route=='figure-eight' or (route=='spatial' and mode=='loaded'))


def circle_review_pass(root, mode, variant, lead, method, preview, preopen, shared_nodes=False, level=2,
                       attachment_profile='A',mass=.2,route='paper-circle',contact_model='legacy'):
    development = development_pass(root,mode,route,level,variant,lead,method,preview,preopen,shared_nodes,attachment_profile,mass,
                                   contact_model)
    if not development:
        return False
    evidence = development/'indi-response-v4' if short_window_model(route,mode,attachment_profile) else development
    if not (evidence/'predictions.json').exists():
        return False
    prediction = read(evidence/'predictions.json')
    if any(prediction[key]['cases']!=10 or prediction[key]['rejected'] for key in ('measured','planned')):
        return False
    batches = {}
    frozen = dict(np.load(development/'plan.npz'))
    for folder in sorted((root/'episodes').glob(f'{mode}-{route}-*')):
        if not (folder/'episodes.csv').exists() or not (folder/'scenes.json').exists():
            continue
        config = read(folder/'config.json')
        if (config['planner']!='dynamic-minco' or config['route']!=route or config['mode']!=mode
                or not matches_physics(config,attachment_profile,mass,contact_model) or config.get('shared_nodes',False)!=shared_nodes
                or config.get('spot_check') or not config['review'] or config['level']!=level or config['base']<7500000 or config['base']>=7600000
                or config['variant']!=variant or config['lead']!=lead or config['method']!=method
                or config.get('preview',0)!=preview or config.get('preopen',False)!=preopen):
            continue
        records = rows(folder/'episodes.csv')
        scenes = read(folder/'scenes.json')
        if ([int(row['scene']) for row in records]!=list(range(config['base'],config['base']+config['count']))
                or [int(row['scene']) for row in records]!=[scene['scene'] for scene in scenes]):
            return False
        with np.load(folder/'plan.npz') as plan:
            if any(not np.array_equal(plan[key],value) for key,value in frozen.items()):
                return False
        key = config['base'],config['ms']
        if key in batches:
            return False
        batches[key] = records,scenes
    if not batches:
        return False
    base = min(key[0] for key in batches)
    if set(batches)!={(base,2),(base+10,2),(base,1)}:
        return False
    first,scenes = batches[base,2]
    second,_ = batches[base+10,2]
    paired,repeated = batches[base,1]
    if (len(first),len(second),len(paired))!=(10,10,5) or scenes[:5]!=repeated:
        return False
    if sum(left['passed']==right['passed']=='1' for left,right in zip(first,paired))<4:
        return False
    for group,required in ((first+second,18),(paired,4)):
        if sum(int(row['passed']) for row in group)<required or not tracking_pass(group,mode):
            return False
    return True


def review_start(args, slot, first):
    scene = np.random.default_rng(args.base+slot)
    start = first.copy()
    if args.center_route:
        start = start@rotation(args,slot)
    start[:2] += scene.uniform(-.04,.04,2)
    return start,scene.uniform(-.003,.003,2)


def slow_reference(plan,level):
    scale = LEVELS[2][0]/LEVELS[level][0]
    plan['durations'] = plan['durations']*scale
    plan['coeff'] = plan['coeff']/scale**np.arange(8)[None,:,None]
    plan['knots'] = plan['knots']/scale**np.arange(plan['knots'].shape[1])[None,:,None]
    return scale


def prepare_trial(args, folder):
    root = args.output.parent
    mode = args.mode
    source = Path(args.calibration)
    tangent_adjustment = args.variant in ('alongtrack','tangentbrake','loadlead','looptrim')
    reference_variant = 'wide' if tangent_adjustment else args.variant
    if args.variant=='loadlead':
        reference_variant = 'retimed'
    if args.variant=='looptrim':
        reference_variant = 'continuityref'
    if args.variant in ('payloadtrim','nettrim'):
        reference_variant = 'turns' if mode=='empty' else 'smootharc'
    if args.variant in ('coast','braketrim','halftrim'):
        reference_variant = 'turnbrake'
    if args.variant in ('guarded','verticaltrim','softtrim'):
        reference_variant = 'tight' if args.route=='spatial' else 'turnbrake'
    if args.variant=='reversalguard':
        reference_variant = 'reversal'
    if args.variant in TURN_SHIFTS:
        reference_variant = 'height2'
    if args.variant in ('liftarc','spreadarc','earlyspread','fullspread','widespread'):
        reference_variant = 'tensionarc'
    if args.variant=='holdspan':
        reference_variant = 'tight' if args.route=='spatial' else 'tensionarc'
    previous_variant = 'reservearc' if args.variant in ('room3ref','bridge3ref') else reference_variant
    if args.route=='paper-circle' and mode=='loaded' and args.attachment_profile=='D' and args.level>=3:
        previous_variant = 'retimed' if args.payload_mass==.3 and args.level==3 else 'marginarc'
    spot = getattr(args, 'spot_check', False)
    if not spot and args.level>=3 and not circle_review_pass(root,mode,previous_variant,args.lead,args.method,args.preview,args.preopen,
            args.shared_nodes,args.level-1,args.attachment_profile,args.payload_mass,contact_model=args.contact_model):
        raise ValueError(f'Require paired L{args.level-1} circle review for this physics, mode and controller')
    if args.variant=='compensated':
        reference_variant = {'figure-eight':'iterloop','spatial':'trimmed'}[args.route]
    candidate = root/'planner'/reference_variant/f'{mode}-{args.route}-{args.level}'
    empty_variant = {'prebank':'guided','relief':'wide','swift':'wide','redistributed':'rounded',
                     'trimmed':'rounded','regulated':'rounded','stablebankref':'rounded','untrimmed':'rounded','bothref':'rounded',
                     'retimed':'rounded','softbank':'rounded','lagref':'rounded','swept':'wide',
                     'reservearc':'tangentbrake' if args.level==3 and args.attachment_profile=='A' else 'wide',
                     'room3ref':'tangentbrake','bridge3ref':'tangentbrake',
                     'corridor':'wide','marginarc':'wide','entryarc':'tangentbrake' if args.level==3 else 'wide','iterloop':'dilated',
                     'smootharc':'dilated','windowarc':'dilated' if args.level==1 else 'direct'}.get(reference_variant,reference_variant)
    if args.route=='paper-circle' and args.attachment_profile=='D' and args.level>=2:
        empty_variant = 'tangentbrake' if args.level==4 else 'wide'
    if args.route=='paper-circle' and args.attachment_profile=='D' and args.level==1 and reference_variant=='marginarc':
        empty_variant = 'guided'
    if args.route=='brake-line' and args.attachment_profile=='D':
        empty_variant = 'shaped'
    if args.route=='spatial' and args.attachment_profile=='D' and args.level==2:
        empty_variant = 'rounded'
    if args.route=='figure-eight' and args.attachment_profile=='D' and args.level==2:
        empty_variant = 'coast' if args.method=='allocated' else 'turns'
    if mode=='loaded' and not args.plan_only and not spot:
        empty_root = Path(args.empty_evidence) if args.empty_evidence else root
        empty_method = 'sharing' if args.method=='wrench' else args.method
        empty = development_pass(empty_root,'empty',args.route,args.level,empty_variant,args.lead,empty_method,args.preview,
                                 attachment_profile=args.attachment_profile)
        evidence = empty/'indi-response-v4' if empty and args.route=='figure-eight' and args.attachment_profile=='D' else empty
        if not evidence or not (evidence/'predictions.json').exists():
            raise ValueError('Matching empty development and prediction evidence required')
        prediction = read(evidence/'predictions.json')
        if any(prediction[key]['cases']!=10 or prediction[key]['rejected'] for key in ('measured','planned')):
            raise ValueError('Empty development prediction failed')
    development = None
    short_response = args.indi_response or short_window_model(args.route,mode,args.attachment_profile)
    if short_response:
        probes = read(root/'diagnostics'/'indi-response-v4'/mode/'summary.json')
        if any(probes[key]['cases']!=count or probes[key]['rejected'] for key,count in
               [('7200000',60),('7230000',10),('7240000',10)]):
            raise ValueError('Second-order response validation failed')
    if args.review and not spot:
        if getattr(args,'payload_scenarios',None) and not circle_review_pass(
                root,mode,args.variant,args.lead,args.method,args.preview,args.preopen,args.shared_nodes,
                args.level,args.attachment_profile,args.payload_mass,args.route,args.contact_model):
            raise ValueError('Stage 6 requires the matching Stage 5 paired review')
        development = development_pass(root,mode,args.route,args.level,args.variant,args.lead,args.method,args.preview,args.preopen,
                                       args.shared_nodes,args.attachment_profile,args.payload_mass,args.contact_model)
        if not development:
            raise ValueError('Missing development flight')
        evidence = development/'indi-response-v4' if short_response else development
        prediction = read(evidence/'predictions.json')
        if any(prediction[key]['cases']!=10 or prediction[key]['rejected'] for key in ('measured','planned')):
            raise ValueError('Flight prediction failed')
    stats = read(candidate/'audit.json')
    if stats.get('shared_nodes',False)!=args.shared_nodes or stats.get('contact_model','legacy')!=args.contact_model:
        raise ValueError('Reference replay used a different endpoint contact model')
    if (stats['mode'],stats['route'],stats['level'])!=(mode,args.route,args.level) or stats['rejected'] or not stats['converged']:
        raise ValueError('No feasible reference')
    if len(stats['gradients'])<10 or max(stats['gradients'])>1e-4:
        raise ValueError('Gradient audit failed')
    check_model(root,source,mode,args.level,args.shared_nodes,args.contact_model)
    if not matches_physics(read(source/'model/msd'/mode/'windows.json'),args.attachment_profile,args.payload_mass,args.contact_model):
        raise ValueError('Model physics differs from flight')
    plan_file = candidate/'plan.npz'
    plan = dict(np.load(plan_file if plan_file.exists() else Path(stats['source'])/'plan.npz'))
    if profile(plan)!=profile(vars(args)) or not np.isclose(plan['weights'].sum(),.4+args.payload_mass):
        raise ValueError('Reference physics differs from flight')
    if development:
        frozen = np.load(development/'plan.npz')
        for key,value in plan.items():
            np.testing.assert_array_equal(value,frozen[key])
    diagnostic = getattr(args,'diagnostic_level',None) is not None
    if diagnostic:
        scale = slow_reference(plan,args.diagnostic_level)
    total = plan['durations'].sum()
    dense = np.linspace(0.,total,int(np.ceil(total*2000))+1)
    fields = balanced_reference(plan,dense)
    audit = screen(plan,fields,dense)
    for key,limit,value in [('chord_error',.005,abs(norm(fields['chord'])-.915).max()),
                            ('endpoint_mismatch',.02,norm(fields['chord']-.915*fields['direction']).max()),
                            ('balance',.1,norm(fields['balance']).max()),('rope',.1,norm(fields['rope_error']).max()),
                            ('end_velocity',.01,norm(fields['commands'][[0,-1],1]).max()),
                            ('end_acceleration',.1,norm(fields['commands'][[0,-1],2]).max())]:
        audit[key] = value
        if not value<=limit:
            audit['rejected'].append(key)
    count = int(np.ceil(total/.008))
    clock = np.minimum(np.arange(count+1)*.008,total)
    samples = {key:CubicSpline(dense,fields[key])(clock) for key in ('commands','corners','reference','force','normal')}
    reference = samples['reference']
    reference[:,0] -= reference[0,0].copy()
    commands = tracking(samples,args.lead,args.preview)
    commands[[0,-1],1:] = 0.
    scene = next(load_scene(calibration_folders(source,mode)[0]))
    if (not matches_physics(scene[-1],args.attachment_profile,args.payload_mass,args.contact_model)
            or scene[-1].get('shared_nodes',False)!=args.shared_nodes):
        raise ValueError('Contact model differs from calibration')
    vertical_trim = args.variant in ('verticaltrim','softtrim','spreadtrim') or (args.variant=='holdspan' and args.route=='spatial')
    if diagnostic:
        audit.update(diagnostic_level=args.diagnostic_level,duration_scale=scale)
    elif tangent_adjustment or vertical_trim or 'turn_delay' in plan or 'reversal_delay' in plan or plan.get('tracking_correction',0.)>0 or args.variant in ('compensated','windowarc','smootharc','payloadtrim','nettrim'):
        if vertical_trim:
            baseline = plan.copy()
            if args.variant=='spreadtrim' and baseline.pop('preload_scale')!=1.05:
                raise ValueError('Unexpected spatial preload')
            correction,audit['development_source'] = vertical_correction(root,baseline,clock)
            if args.variant=='softtrim':
                correction *= .6
        elif args.variant in ('braketrim','halftrim'):
            from research.transport.braking import braking_correction
            correction = braking_correction(root,plan,.5 if args.variant=='halftrim' else 1.)
            audit['development_source'] = '7312300/1 turns, nettrim, turnbrake, coast (2/1 ms)'
        elif 'turn_delay' in plan or 'reversal_delay' in plan:
            original = dict(np.load(Path(stats['source'])/'plan.npz'))
            original_total = original['durations'].sum()
            original_clock = np.minimum(np.arange(int(np.ceil(original_total/.008))+1)*.008,original_total)
            if 'reversal_delay' in plan:
                initial,audit['development_source'] = vertical_correction(root,original,original_clock)
            else:
                initial,audit['development_source'] = development_correction(root,original,original_clock,mode,False)
            mapped = np.interp(clock,np.r_[0.,plan['durations'].cumsum()],np.r_[0.,original['durations'].cumsum()])
            correction = CubicSpline(original_clock,initial)(mapped)
            if args.variant=='coast':
                fade = np.clip((total-clock-2.)/1.25,0.,1.)
                correction *= (fade**2*(3.-2.*fade))[:,None]
            if args.variant=='liftarc':
                for center in plan['durations'].cumsum()[[2,14]]:
                    phase = (clock-center+.10)/.16
                    correction[:,2] += .9*(1.-phase**2)*np.exp(-.5*phase**2)
            correction[[0,-1]] = 0.
            if args.variant in ('spreadarc','earlyspread','fullspread','widespread'):
                correction = spread_turns(plan,clock,correction,0. if args.variant=='spreadarc' else .45,
                                          args.variant=='fullspread',.8 if args.variant=='widespread' else .45)
        elif args.variant in ('payloadtrim','nettrim'):
            correction,audit['development_source'] = development_correction(root,plan,clock,mode,args.variant=='payloadtrim')
        elif tangent_adjustment:
            interval = .008 if args.variant in ('alongtrack','loadlead') else (-.016 if args.level==4 else -.008)
            if args.variant=='looptrim':
                interval = -.012
            correction = 5.1*interval*reference[:,1]
            correction[:,2] = 0.
            correction[[0,-1]] = 0.
        else:
            correction = command_correction(root,scene,commands,reference)
            if 'tracking_correction' in plan:
                correction *= float(plan['tracking_correction'])
            elif args.variant=='windowarc':
                correction *= .5
            elif args.variant=='smootharc':
                correction *= .25
        if args.variant=='holdspan':
            correction = hold_span(plan,clock,correction)
        if development:
            np.testing.assert_array_equal(correction,frozen['correction'])
        plan['correction'] = correction
        commands[:,2] += correction[:,None,:] if correction.ndim==2 else correction
        audit['correction_peak'] = norm(correction).max()
        if audit['correction_peak']>1.5 or audit['thrust']+2.06*audit['correction_peak']>.85*56.1795:
            audit['rejected'].append('correction')
    if not diagnostic and args.variant in TURN_SHIFTS:
        shift = plan['turn_shift'] = turn_shift(plan,clock,args.variant)
        if development:
            np.testing.assert_array_equal(shift,frozen['turn_shift'])
        commands += shift[:,:,None]
        audit['shift_thrust_bound'] = audit['thrust']+2.06*(audit['correction_peak']+norm(shift[:,2]).max())
        if audit['shift_thrust_bound']>.85*56.1795:
            audit['rejected'].append('shift_thrust')
    replay = [trial(root,scene,commands,reference,steps,args.indi_response) for steps in (8,16)]
    audit.update(replay=replay,source=str(candidate),net='msd',mode=mode,lead=args.lead)
    for test in replay:
        if test['tip']>=TIP_WARNING or test['depth']>.045 or test['rmse']>.1 or (mode=='loaded' and test['support']<.1):
            audit['rejected'].append('command_replay')
    write(folder/'audit.json',audit)
    if audit['rejected']:
        raise ValueError(f"Independent audit failed: {audit['rejected']}")
    plan['corridor'] = corridor(root/'planner/minco',args.route,args.level)
    if development:
        if 'corridor' in frozen:
            np.testing.assert_array_equal(plan['corridor'],frozen['corridor'])
        cases = []
        for slot in range(args.count):
            transform = rotation(args,slot)
            start,offset = review_start(args,slot,plan['knots'][0,0,:3])
            locations = fields['commands'][:,0]-plan['knots'][0,0,:3]
            if (args.base+slot)%2:
                locations[:,:,1] *= -1
            margin = np.min([35.,30.,14.]-np.abs(start+locations@transform))
            if margin<5.02:
                raise ValueError('Insufficient clearance after rotation')
            cases.append(dict(scene=args.base+slot,start=start.tolist(),rotation=transform.tolist(),
                              mirror=(args.base+slot)%2,clearance=margin,spread=formation_noise(args,slot).tolist(),
                              offset=offset.tolist() if mode=='loaded' else None))
            if mode=='loaded':
                cases[-1]['payload_rotation'] = (transform if args.rotate_payload else np.eye(3)).tolist()
                if getattr(args,'payload_scenarios',None):
                    case = args.payload_scenarios[slot]
                    cases[-1].update(payload=case,offset=case['offset'])
                    cases[-1].pop('payload_rotation')
        write(folder/'scenes.json',cases)
    np.savez(folder/'plan.npz',**plan)
    plan.update(commands=commands,reference=reference,force=samples['force'],normal=samples['normal'])
    return plan


def formation_noise(args,slot):
    return np.random.default_rng(args.base+slot+800000).uniform(-.01,.01,(4,2))


def flight_tables(plan,args,seconds):
    ticks = np.clip(np.arange(len(seconds))-625,0,len(plan['commands'])-1)
    commands,reference,forces = [np.repeat(plan[key][ticks,None],args.count,axis=1)
                                 for key in ('commands','reference','force')]
    for slot in range(args.count):
        if (args.base+slot)%2:
            reference[:,slot,:,1] *= -1
            for data in (commands,forces):
                data[:,slot] = data[:,slot][...,[2,3,0,1],:]
                data[:,slot,...,1] *= -1
        if getattr(args,'review',False):
            for data in (commands,reference,forces):
                data[:,slot] = data[:,slot]@rotation(args,slot)
    return commands,reference,forces


def normal_table(plan,args,seconds):
    ticks = np.clip(np.arange(len(seconds))-625,0,len(plan['normal'])-1)
    normal = np.repeat(plan['normal'][ticks,None],args.count,axis=1)
    for slot in range(args.count):
        if (args.base+slot)%2:
            normal[:,slot,1] *= -1
        normal[:,slot] = normal[:,slot]@rotation(args,slot)
    return normal/norm(normal)[...,None]


def tracking_inputs(folder):
    from types import SimpleNamespace
    config = read(folder/'config.json')
    if config['planner']!='dynamic-minco' or config['method'] not in ('allocated','predictive','separated','damped','sharing','wrench') or config['net']!='msd':
        raise ValueError('Expected dynamic MSD flight')
    trace = np.load(folder/'trace.npz')
    data = trace['data']
    plan = dict(np.load(folder/'plan.npz'))
    duration = plan['durations'].sum()
    grid = np.linspace(0.,duration,int(np.ceil(duration*2000))+1)
    fields = balanced_reference(plan,grid)
    clock = np.minimum(np.arange(int(np.ceil(duration/.008))+1)*.008,duration)
    samples = {key:CubicSpline(grid,fields[key])(clock) for key in ('commands','corners','reference','force')}
    plan.update(commands=tracking(samples,config['lead'],config.get('preview',0),plan.get('correction')),
                reference=samples['reference'],force=samples['force'])
    plan['commands'][[0,-1],1:] = 0.
    if 'turn_shift' in plan:
        plan['commands'] += plan['turn_shift'][:,:,None]
    commands = flight_tables(plan,SimpleNamespace(**config),np.arange(len(data)+1))[0][1:]
    commands[:,:,0] += data[0,:,84:96].reshape(-1,4,3)
    if config.get('preopen'):
        opening = np.array([[-.22,.22],[.22,.22],[-.22,-.22],[.22,-.22]])
        for slot in range(config['count']):
            commands[:,slot,0,:,:2] -= opening@rotation(SimpleNamespace(**config),slot)[:2,:2]
    commands[:,:,0,:,2] += .09 if config['mode']=='loaded' else .44
    if config['review']:
        for slot in range(config['count']):
            commands[:,slot,0,:,:2] += formation_noise(SimpleNamespace(**config),slot)
    np.testing.assert_allclose(commands[499:,:,0].reshape(-1,config['count'],12),data[499:,:,84:96],atol=3e-5,rtol=0.)
    payload = np.zeros((*data.shape[:2],7))
    payload[...,0] = 1.
    if config['mode']=='loaded':
        payload = contact_state(folder,config)
    return config,data,trace['origins'],payload,commands


def check_tracking(root,folder,output=None,indi=False):
    from research.transport.payload_cases import physical_config
    config,data,origins,payload,commands = tracking_inputs(folder)
    if indi:
        output = folder/'indi-response-v4'
        output.mkdir()
    output = output or folder
    results = {}
    for driven in (True,False):
        records = []
        margin = .40 if config.get('variant') in ('guarded','hspatial','tangent',*EVEN_TURNS,'bankfilter','verticaltrim','softtrim','spreadtrim','reversal') and not driven else .15
        if config.get('variant') in ('reversalguard','holdspan') and not driven:
            margin = .50
        for slot in range(config['count']):
            scene = config['base']+slot,data[:,slot].astype(float),origins[slot],payload[:,slot],physical_config(config,slot)
            records.append(evaluate(rollout_function(root,config,indi),scene,driven,projection(np.empty((108,0))),steps=8,
                                    warning_margin=margin,flight_command=commands[:,slot].reshape(-1,36)))
        drive = records[0]['drive']
        save_csv(output/f'{drive}.csv',records)
        results[drive] = dict(summarize(records),warning_margin_n=margin,
                              missed_cap_windows=sum(row['missed_cap'] for row in records),
                              false_cap_windows=sum(row['false_cap'] for row in records))
    write(output/'predictions.json',results)
    return results
