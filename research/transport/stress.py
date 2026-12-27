"""Compare reduced predictions with an independent full-order moving-endpoint bench."""

import argparse
from pathlib import Path

import numpy as np

from omni_drones.planning.net_attachment import profile, PROFILES, TIP_WARNING
from omni_drones.planning.net_minco import LEVELS
from omni_drones.planning.net_dynamics import CORNERS, MASS, equilibrium, interface_modes, strain
from research.common.runtime import save_csv
from research.transport.prediction import calibration_folders, fit_basis, inputs, load_scene, predict, projection, rollout_function


def pulse(axis, sign, acceleration, steps, start):
    time = np.arange(500*steps) * (.008/steps)
    phase = np.clip((time-.5)/2.,0.,1.)
    displacement = np.sin(np.pi*phase)**4 * sign * acceleration / np.pi**2
    shift = np.zeros((len(time),4,3))
    if axis < 3:
        shift[:,:,axis] = displacement[:,None]
    elif axis == 3:
        shift[:,:,0] = sign * displacement[:,None]
        shift[:,:,1] = (displacement * np.cos(np.pi*phase))[:,None]
    else:
        shift[:,:,2] = .1 * displacement[:,None] * np.array([1.,0.,0.,-1.])
    command = np.zeros((len(time),36))
    command[:,:12] = start + shift.reshape(-1,12)
    command[:,12:24] = np.gradient(command[:,:12],.008/steps,axis=0)
    return command.reshape(-1,steps,36)


def first_alarm(value, threshold):
    found = np.flatnonzero(value >= threshold)
    return int(found[0]+1) if len(found) else 0


def risk(actual, estimate, limit=2.):
    truth = first_alarm(actual[:,13:17].max(1),.12)
    predicted = first_alarm(estimate[:,13:17].max(1),.12)
    alarm = first_alarm(estimate[:,13:17].max(1),TIP_WARNING)
    saturated = first_alarm(actual[:,18],limit)
    warning = first_alarm(estimate[:,18],limit)
    horizon = min(truth or len(actual), first_alarm(actual[:,17],.045) or len(actual),
                  first_alarm(estimate[:,17],.045) or len(actual))
    common = actual[:horizon]
    trial = estimate[:horizon]
    force_error = (common[:,9:13]-trial[:,9:13])/common[0,9:13]
    return dict(truth=truth, alarm=alarm, predicted_crossing=predicted, saturated=saturated, warning=warning,
                missed=int(bool(truth and not alarm)), false_alarm=int(bool(alarm and not truth)),
                late=int(bool(truth and alarm>truth)), missed_cap=int(bool(saturated and not warning)),
                actual_depth=actual[:,17].max(), predicted_depth=estimate[:,17].max(),
                actual_tip=actual[:,13:17].max(), predicted_tip=estimate[:,13:17].max(),
                tension=np.sqrt((force_error**2).mean(0)).max(),
                center=np.sqrt(np.sum((common[:,:3]-trial[:,:3])**2,axis=1).mean()),
                relative=np.sqrt(np.sum((common[:,3:6]-trial[:,3:6])**2,axis=1).mean()))


def stress(root, mode, output):
    folders = calibration_folders(root,mode)
    basis, shape = fit_basis(folders,60)
    _, trace, origin, contact, config = next(load_scene(folders[0]))
    function = rollout_function(root,config)
    connector = profile(config)
    for period in (.002,.001,.0005):
        print(decay_balance(period,connector))
    state = inputs(trace, origin, contact, config['ms'], 4, True)[0][549]
    matrices = {'full':projection(basis[:,:0]), 'fixed12':projection(interface_modes(shape,80.,12)[0])}
    for count in (4,8,12,24,36,60):
        matrices[f'multi{count}'] = projection(basis[:,:12+count])
    rows = []
    for axis in range(5):
        for sign in (-1,1):
            for level,(_,acceleration) in enumerate(LEVELS):
                command = pulse(axis,sign,acceleration,4,state[216:228])
                actual = predict(function,state,command,config,True,matrices['full'])
                for name, matrix in matrices.items():
                    boundary = pulse(axis,sign,acceleration,8,state[216:228]) if name=='full' else command
                    estimate = predict(function,state,boundary,config,True,matrix)
                    rows.append(dict(slot=len(rows),mode=mode,variant='fine' if name=='full' else name,
                                     axis=axis,sign=sign,level=level,**risk(actual,estimate,connector.max_force)))
    save_csv(output,rows)
    for name in sorted(set(row['variant'] for row in rows)):
        group = [row for row in rows if row['variant']==name]
        print(mode,name,'truth,missed,late,spurious,miss-cap,hard-stop',
              [sum(bool(row[key]) for row in group) for key in ('truth','missed','late','false_alarm','missed_cap')],
              sum(row['predicted_depth']>.045 for row in group),
              'worst center / tension',max(row['center'] for row in group),max(row['tension'] for row in group))


def decay_balance(period,connector=PROFILES['A']):
    tips = np.array([[-1,1,0],[1,1,0],[-1,-1,0],[1,-1,0]])*.4
    nodes = equilibrium(tips, 80.,connector=connector)
    nodes[14,2] += .03
    from omni_drones.planning.net_dynamics import rollout
    path,_ = rollout(nodes,np.repeat(tips[None],round(1./period)+1,axis=0),80.,.2,period,connector=connector)
    extension, direction = strain(path)
    velocity = np.diff(path,axis=0,prepend=path[:1])/period
    energy = 9.81*(path[:,:,2]@MASS) + .5*((velocity**2).sum(2)@MASS)
    energy += 40.*(extension.clip(min=0.)**2).sum(1) + .5*connector.stiffness*((path[:,CORNERS]-tips)**2).sum((1,2))
    from omni_drones.planning.net_dynamics import INCIDENCE
    rate = ((INCIDENCE @ velocity)*direction).sum(2)
    elastic = 80.*extension.clip(min=0.)
    actual = (80.*extension+.2*rate).clip(min=0.)*(extension>0.)
    loss = ((actual-elastic)*rate).sum(1)+connector.damping*(velocity[:,CORNERS]**2).sum((1,2))
    residual = energy[1:]-energy[0]+period*loss[:-1].cumsum()
    return dict(dt=period,delta=energy[-1]-energy[0],loss=period*loss[:-1].sum(),max_drift=abs(residual).max())


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('mode',choices=['empty','loaded'])
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    stress(args.root,args.mode,args.output)
