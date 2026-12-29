"""Generate and verify continuous references for isolated loaded forest crossings."""

import numpy as np
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize

from omni_drones.planning.net_minco import Solver,ARMS
from omni_drones.planning.net_search import ConfigurationSearch,STEP
from omni_drones.planning.net_clearance import Forest
from research.capture.stage7.reference import DT,curve,derivatives,smooth
from research.capture.stage8.plans import BINARY
from .forest import WIDTHS,MARGIN
from research.common.runtime import read,save_csv


def refine(columns,positions,times,narrow):
    samples = np.linspace(0.,times[-1],181)
    kernel = CubicSpline(times,np.eye(len(times)),bc_type='clamped')
    matrix = kernel(samples)
    acceleration = kernel(samples,2)
    center = matrix@positions[:,:2]
    tangent = np.linspace(-1.,1.,9)
    footprint = np.concatenate([np.stack((tangent,np.full_like(tangent,sign)),1)[:,::order]
                                for sign in (-1.,1.) for order in (-1,1)])
    half = np.tile([.93,.93],(len(center),1))
    if narrow:
        half[:,1] -= .09*smooth((center[:,0]-2.)/4.)*smooth((18.-center[:,0])/4.)
    points = center[:,None]+half[:,None]*footprint
    nearby = np.linalg.norm(np.asarray(columns)[:,None,:2]-center[None],axis=-1).min(1)<2.7
    forest = Forest(np.asarray(columns)[nearby])
    def objective(offset):
        moved = points.copy()
        moved[:,:,1] += (matrix[:,1:-1]@offset)[:,None]
        gap,normal = forest.distance(moved,True)
        violation = (gap-.075).clip(max=0.)
        bend = acceleration@positions[:,1]+acceleration[:,1:-1]@offset
        cost = 180.*(violation**2).sum()+offset@offset+.03*bend@bend
        grad = 360.*matrix[:,1:-1].T@(violation*normal[:,:,1]).sum(1)+2.*offset+.06*acceleration[:,1:-1].T@bend
        return cost,grad
    result = minimize(objective,np.zeros(len(times)-2),method='L-BFGS-B',jac=True,
                      bounds=[(-.45,.45)]*(len(times)-2),options={'maxiter':22})
    positions[1:-1,1] += result.x


def crossing(columns,route,speed=1.,retry=False,flying=False):
    if not route or any(state[2] for state in route):
        raise ValueError('Expected a verified unrotated path')
    narrow = any(state[3] for state in route)
    points = np.asarray(route)[:,:2]*STEP
    stations = np.arange(0.,20.1,2.)
    lateral = np.interp(stations,points[:,0],points[:,1])
    if narrow:
        lateral[3:8] = lateral[5]
    else:
        lateral[4:7] = lateral[5]
    positions = np.column_stack((stations,lateral,np.zeros(len(stations))))
    duration = np.linalg.norm(np.diff(positions,axis=0),axis=1)/speed
    duration[[0,-1]] *= 2
    if flying:
        duration[0] *= .5
    times = np.r_[0.,duration.cumsum()]
    if retry:
        refine(columns,positions,times,narrow)
    seed = CubicSpline(times,positions,bc_type='clamped')
    knots = np.zeros((len(times),3,15))
    for order in range(3):
        knots[:,order,:3] = seed(times,order)
    knots[[0,-1],1:] = 0.
    if flying:
        knots[0,1,0] = speed
    knots[4:7,1:,1] = 0.
    solver = Solver(BINARY)
    try:
        clock = np.arange(0.,times[-1]+12.,DT)
        path = curve(solver,times,knots,clock-6.)[:,:,:3]
    finally:
        solver.close()
    progress = path[:,0,0]
    fraction = smooth((progress-2.)/4.)*smooth((18.-progress)/4.)*narrow
    half = np.array(WIDTHS[0])/2+MARGIN-fraction[:,None]*np.array([0.,.09])
    search = ConfigurationSearch(columns,WIDTHS,MARGIN)
    stride = 1 if retry else 4
    gap = min(search.gap(point,0.,size) for point,size in zip(path[::stride,0,:2],half[::stride]))
    lower = gap-stride*.5*DT*(np.linalg.norm(path[:,1],axis=1).max()+.2)
    if lower<=0 and not retry:
        return crossing(columns,route,speed,True,flying)
    if lower<=0:
        raise ValueError(f'Unsafe smoothing: {lower:.4f}')
    position = np.repeat(path[:,0,None],4,axis=1)
    position[:,:,1] -= .15*fraction[:,None]*ARMS[:,1]
    position[:,:,:2] += .12*path[:,2,None,:2]
    command = derivatives(position)
    command[:,2,:,:2] += .8*path[:,2,None,:2]-.2*command[:,1,:,:2]
    command[:,2,:,:2] += .18*gaussian_filter1d(np.gradient(command[:,2,:,:2],DT,axis=0),6,axis=0)
    return (path,command,(clock>=6.)&(clock<=6.+times[-1]),np.zeros(len(clock))),float(lower)


def verify(filename):
    data = read(filename)
    rows = []
    for method,route in data['paths'].items():
        reason = ''
        margin = None
        if not route:
            reason = 'no_path'
        else:
            try:
                _,margin = crossing(data['columns'],route)
            except ValueError as error:
                reason = str(error)
        rows.append(dict(slot=int(filename.stem)*2+int(method[-1]),seed=filename.stem,method=method,
                         feasible=int(not reason),reason=reason,margin=margin))
    return rows


if __name__=='__main__':
    folder = Path(sys.argv[1])
    with ProcessPoolExecutor(6) as pool:
        rows = [row for pair in pool.map(verify,sorted(folder.glob('*.json'))) for row in pair]
    save_csv(Path(sys.argv[2]),rows)
