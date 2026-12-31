"""First returns from vertical columns and a persistent horizontal free-space map."""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.sparse.csgraph import dijkstra

from omni_drones.planning.net_search import grid_graph


RESOLUTION = .05
BOUNDS = np.array([20.,29.])
ORIGIN = np.rint(BOUNDS/RESOLUTION).astype(np.int32)
AZIMUTH = np.arange(720)*np.pi/360
RAYS = np.stack([np.cos(AZIMUTH),np.sin(AZIMUTH)],1)
TILT = np.deg2rad(np.linspace(-10.,45.,16))
RANGE = 10.


@dataclass
class Scan:
    time: float
    origins: np.ndarray
    ranges: np.ndarray

    def horizontal(self):
        distances = self.ranges*np.cos(TILT)
        count = np.isfinite(distances).sum(-1)
        median = np.take_along_axis(np.sort(distances),count[...,None]//2,axis=-1)[...,0]
        return np.where(count>=3,median,RANGE)


def intersections(origin,columns):
    delta = columns[:,:2]-origin[:2]
    width,depth,yaw = columns[:,2:].T
    square = (delta**2).sum(1)
    nearby = square<(RANGE+.4)**2
    ranges = np.full(len(RAYS),np.inf)
    for boxes in (False,True):
        use = nearby & ((depth>0)==boxes)
        if not use.any():
            continue
        bearing = np.arctan2(*delta[use,::-1].T)
        radius = np.hypot(width[use],depth[use])
        distance = np.sqrt(square[use])
        arc = np.arcsin(np.minimum(1.,radius/np.maximum(distance,1e-6)))
        extent = np.ceil(np.where(distance>radius,arc,np.pi)*360/np.pi).astype(int)
        offsets = np.arange(-extent.max(),extent.max()+1)
        trees,indices = np.nonzero(abs(offsets)<=extent[:,None])
        rays = (np.rint(bearing[trees]*360/np.pi).astype(int)+offsets[indices])%len(RAYS)
        trees = np.flatnonzero(use)[trees]
        centers,directions = delta[trees],RAYS[rays]
        if boxes:
            cosine,sine = np.cos(yaw[trees]),np.sin(yaw[trees])
            rotation = np.stack([cosine,sine,-sine,cosine],1).reshape(-1,2,2)
            local = np.einsum('nij,nj->ni',rotation,centers)
            beam = np.einsum('nij,nj->ni',rotation,directions)
            half = columns[trees,2:4]
            inverse = 1./np.where(abs(beam)<1e-12,1e-12,beam)
            left,right = (local-half)*inverse,(local+half)*inverse
            entry = np.minimum(left,right).max(1).clip(min=0.)
            hit = np.where(np.maximum(left,right).min(1)>=entry,entry,np.inf)
        else:
            along = (centers*directions).sum(1)
            discriminant = along**2-square[trees]+width[trees]**2
            hit = np.where(discriminant>=0.,along-np.sqrt(discriminant.clip(min=0.)),np.inf)
        np.minimum.at(ranges,rays,hit)
    return ranges


class Scanner:
    def __init__(self,columns,seed):
        self.columns = np.asarray(columns).reshape(-1,5)
        self.noise = np.random.default_rng(seed+840000)

    def scan(self,time,origins):
        ground = np.array([intersections(origin,self.columns) for origin in origins])[:,:,None]
        length = ground/np.cos(TILT)
        height = origins[:,None,2,None]+ground*np.tan(TILT)
        valid = (height>=0.) & (height<=14.) & (length<=RANGE)
        length[valid] += self.noise.normal(0.,.02,valid.sum())
        return Scan(time,origins.copy(),np.where(valid,length,np.inf))


def pixel(points):
    return np.rint(np.array(points)/RESOLUTION).astype(np.int32)+ORIGIN


class LocalMap:
    def __init__(self):
        self.free = np.zeros(tuple(2*ORIGIN+1),np.uint8)
        self.hits = np.zeros_like(self.free)
        self.points = np.empty((0,2))

    def update(self,scan):
        ranges = scan.horizontal()
        tips = scan.origins[:,None,:2]+ranges[...,None]*RAYS
        for origin,depth in zip(scan.origins,ranges):
            edges = np.minimum(np.minimum(depth,np.roll(depth,1)),np.roll(depth,-1))
            polygon = pixel(origin[:2]+np.maximum(0.,edges-.04)[:,None]*RAYS)
            cv2.fillPoly(self.free,[polygon[:,::-1].copy()],1)
        self.points = tips[ranges<RANGE]
        east,north = pixel(self.points).T
        inside = (east>=0)&(north>=0)&(east<len(self.hits))&(north<self.hits.shape[1])
        self.hits[east[inside],north[inside]] = 1

    def reveal(self,columns):
        self.free.fill(1)
        for east,north,width,depth,yaw in columns:
            center = (np.array([north,east])/RESOLUTION+ORIGIN[::-1]).tolist()
            if depth:
                corners = cv2.boxPoints((center,(2*depth/RESOLUTION,2*width/RESOLUTION),-np.rad2deg(yaw)))
                cv2.fillConvexPoly(self.hits,np.rint(corners).astype(np.int32),1)
            else:
                cv2.circle(self.hits,tuple(np.rint(center).astype(np.int32)),round(width/RESOLUTION),1,-1)

    def clearances(self):
        mask = 1-self.hits
        mask[[0,-1],:] = 0
        mask[:,[0,-1]] = 0
        guide = cv2.distanceTransform(mask,cv2.DIST_C,3)*RESOLUTION
        safe = cv2.distanceTransform(mask*self.free,cv2.DIST_C,3)*RESOLUTION
        return guide,safe


def search(guide,safe,start,goal,compact,expanded=False):
    lower = np.maximum(pixel(np.minimum(start,goal)-[10.,4.])//2*2,0)
    upper = pixel(np.maximum(start,goal)+[10.,4.])
    if expanded:
        lower = np.zeros(2,dtype=int)
        upper = 2*ORIGIN
    region = tuple(slice(left,right+1,2) for left,right in zip(lower,upper))
    margin = guide[region]-(.855 if compact else .945)
    clearance = np.where(safe[region]>.95,margin,np.minimum(margin,.53))
    source,target = np.rint((pixel([start,goal])-lower)/2).astype(int)
    if min(clearance[tuple(source)],clearance[tuple(target)])<=0.:
        return np.empty((0,2))
    graph = grid_graph(clearance,.1,.18)
    first,last = np.ravel_multi_index(np.array([source,target]).T,clearance.shape)
    distance,parents = dijkstra(graph,directed=False,indices=first,return_predecessors=True)
    if not np.isfinite(distance[last]):
        return np.empty((0,2))
    chain = [last]
    while chain[-1]!=first:
        chain.append(parents[chain[-1]])
    route = (np.array(np.unravel_index(chain[::-1],clearance.shape)).T*2+lower-ORIGIN)*RESOLUTION
    route[0],route[-1] = start,goal
    return route
