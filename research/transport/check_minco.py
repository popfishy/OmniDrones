"""Deterministic exporter regressions and directional derivative checks."""

import argparse
from pathlib import Path

import numpy as np

from research.common.runtime import write
from research.marts.planner import paper_config, plan, transport
from omni_drones.planning.net_minco import ARMS, Problem, build


def check(folder):
    binary = folder/'minco'
    if not binary.exists():
        build(binary)
    results = {'P0':transport().audit()}
    params = paper_config(.2,525.)
    params.update(DroneNum=4,MinDistance=1.,RelCostTol=1e-5)
    angle = np.linspace(0.,2*np.pi,9)
    circle = np.stack((1.5*np.cos(angle),1.5*np.sin(angle),np.full_like(angle,2.)),1)
    line = [[0.,0.,2.],[3.,0.,2.],[6.,0.,2.]]
    for index,points in enumerate(([[0.,0.,2.],[.5,0.,2.],[1.,0.,2.]],line,circle,line),1):
        boundary = None
        if index==4:
            boundary = np.zeros((4,15))
            boundary[0,:3] = points[0]
            boundary[0,3::3] = params['InifinAngT'][0]*np.pi
            boundary[0,5::3] = [1.12,.88,1.12,.88]
            boundary[1,:3] = [.1,.05,0.]
        curve = plan(points,params,boundary)
        stats = curve.audit()
        ends = curve.sample([0.,curve.duration])
        stats['endpoint'] = float(abs(ends['load']-np.array(points)[[0,-1]]).max())
        stats['initial_tensions'] = np.linalg.norm(ends['force'][0],axis=-1).tolist()
        stats['velocity_error'] = float(abs(ends['load_vel'][0]-(0. if boundary is None else boundary[1,:3])).max())
        stats['acceleration_error'] = float(abs(ends['load_acc']).max())
        results[f'P{index}'] = stats
    rng = np.random.default_rng(624)
    for route in ('paper-circle','spatial','figure-eight'):
        problem = Problem(binary,route,3,.6,ARMS*.4,True)
        errors = []
        try:
            for _ in range(10):
                vector = problem.initial+rng.normal(0.,.02,problem.initial.shape)
                direction = rng.normal(size=len(vector))
                _,gradient = problem.evaluate(vector)
                delta = 1e-5*direction
                finite = (problem.evaluate(vector+delta)[0]-problem.evaluate(vector-delta)[0])/2e-5
                analytic = gradient@direction
                errors.append(float(abs(finite-analytic)/max(1.,abs(finite),abs(analytic))))
        finally:
            problem.solver.close()
        results[route] = errors
    write(folder/'regressions.json',results)
    for key,value in results.items():
        print(key,max(value) if isinstance(value,list) else (value['max_balance_N'],value['max_c2_jump'],value.get('velocity_error')))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    check(parser.parse_args().folder)
