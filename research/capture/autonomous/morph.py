"""Compact-sphere probes for the 6 by 6 open net."""

from itertools import product

import numpy as np
from scipy.ndimage import map_coordinates

from omni_drones.planning.net_search import gap_grid,grid_path
from research.capture.stage7.reference import DT, derivatives, smooth
from .splice import rotated


DIAMETERS = (.28,.30,.32)
PROBE_SIZES = tuple(product(DIAMETERS,(.10,.20,.30)))
SPAN_LIMITS = (.90,1.68)


def envelope(spans):
    return .39*spans+.30


def local_surface(points):
    grid = np.arange(36).reshape(6,6)
    lower,across,along,upper = (part.ravel() for part in
                                (grid[:-1,:-1],grid[:-1,1:],grid[1:,:-1],grid[1:,1:]))
    faces = np.column_stack((np.r_[lower,upper],np.r_[across,along],np.r_[along,across]))
    vertices = points[:,1:][:,faces]-points[:,0,None,None]
    first,second,third = np.moveaxis(vertices,2,0)
    normals = np.cross(second-first,third-first)
    tiny = abs(normals[...,2])<1.e-8
    area = np.where(tiny,1.,normals[...,2])
    weights = (np.cross(first,second)[...,2],np.cross(second,third)[...,2],np.cross(third,first)[...,2])
    inside = np.logical_and.reduce([weight/area>=0. for weight in weights])&~tiny
    signed = np.sum(normals*first,axis=-1)*np.sign(area)/np.maximum(np.linalg.norm(normals,axis=-1),1.e-8)
    seen = inside.any(1)
    bottom = np.where(inside,signed,np.inf).min(1)
    return np.where(seen,bottom,-np.inf),seen


def aperture(points):
    from omni_drones.planning.net_dynamics import EDGES

    nodes = points[:,1:]
    return np.linalg.norm(nodes[:,EDGES[:,0]]-nodes[:,EDGES[:,1]],axis=-1).max(1)


def guide_morph(columns,start,goal,initial,pace,bounds,fixed,refine,start_span):
    from .transport import schedule,shape_path,stations

    minimum,maximum = SPAN_LIMITS
    aligned = initial if fixed else round(initial/(np.pi/2))*np.pi/2
    step = .075 if refine else .10
    half = envelope(np.full(2,maximum if fixed else minimum+.035))
    field = gap_grid(columns,bounds,step,aligned,half)
    route = grid_path(field-.055,start,goal,step,.10)
    if not len(route):
        raise ValueError('no_path')
    route[[0,-1]] = start,goal
    points = stations(shape_path(route,field,step,refine),.48 if refine else .65)
    if not fixed and start_span is None:
        displacement = points-start
        advance = np.linalg.norm(displacement,axis=1)
        settle = advance<1.50
        points[settle] = start+displacement[settle]*(.25+.75*smooth(advance[settle]/1.50))[:,None]
    center = np.array(field.shape)//2
    gaps = map_coordinates(field,(points/step+center).T,order=1,cval=-1.)
    limits = np.clip(.95+3.*gaps,.65,pace)
    times = schedule(points,limits,pace,pace=(1.,1.1))
    if not fixed and start_span is None:
        times += 2.2*smooth(np.linalg.norm(points-start,axis=1)/1.50)
    poses = np.column_stack((np.full(len(points),aligned),np.full((len(points),2),maximum)))
    if fixed:
        return points,times,limits,poses
    sizes = [(minimum+.04,minimum+.04),(minimum+.04,1.62),(1.62,minimum+.04),
             (1.40,1.40),(maximum-.02,maximum-.02)]
    for widths in sizes:
        available = gap_grid(columns,bounds,step,aligned,envelope(np.asarray(widths)))
        fits = map_coordinates(available,(points/step+center).T,order=1,cval=-1.)>.075
        if widths==sizes[0]:
            poses[:,1:] = widths
        else:
            poses[fits,1:] = widths
    start_width = np.array([1.25,1.25]) if start_span is None else start_span
    if start_span is None:
        poses[:,0] += (initial-aligned)*(1.-smooth(times/1.55))
    poses[[0,-1]] = [[initial,*start_width],[aligned,maximum,maximum]]
    for widths,clock in ((poses[:,1:],times),(poses[::-1,1:],-times[::-1])):
        for index in range(1,len(clock)-1):
            widths[index] = np.minimum(widths[index],widths[index-1]+.14*(clock[index]-clock[index-1]))
    return points,times,limits,poses


def drone_spans(positions):
    first = positions[..., (1,3,2,3), :2]
    second = positions[..., (0,2,0,1), :2]
    edges = np.linalg.norm(first-second,axis=-1)
    return edges.reshape(*edges.shape[:-1],2,2).mean(-1)


def probe_morph(plan):
    start = plan['forest_entry']
    clock = (np.arange(len(plan['command']))-start)*DT
    opened = smooth((clock-3.3)/3.6)
    pinched = smooth((clock-8.)/4.3)*smooth((20.-clock)/4.3)
    spans = 1.25+opened[:,None]*np.array([.43,.39])+pinched[:,None]*np.array([-.77,0.])
    heading = np.full(len(clock),plan['forest_yaw'])
    arms = rotated(heading,spans)-rotated(heading,np.full_like(spans,1.25))
    plan['command'][...,:2] += derivatives(arms)
    plan.update(forest_spans=spans,forest_heading=heading)
