"""Metric clearance for full-height columns in a known map (world XY, metres)."""

import numpy as np
from scipy.ndimage import map_coordinates


def axes(yaw):
    cosine,sine = np.cos(yaw),np.sin(yaw)
    return np.array([[cosine,sine],[-sine,cosine]])


def corners(center,half,yaw):
    return np.array([[-1,-1],[1,-1],[1,1],[-1,1]])*half@axes(yaw)+center


def segment_distance(points,first,last):
    span = last-first
    offset = points-first
    phase = np.sum(offset*span,-1)/np.maximum(1e-16,np.sum(span*span,-1))
    return np.linalg.norm(offset-phase.clip(0.,1.)[...,None]*span,axis=-1)


class Forest:
    def __init__(self,columns):
        self.columns = np.asarray(columns,dtype=float).reshape(-1,5)
        if not len(self.columns) or not np.isfinite(self.columns).all() or (self.columns[:,2]<=0).any() or (self.columns[:,3]<0).any():
            raise ValueError('Expected x,y,radius,0,0 or x,y,half_x,half_y,yaw')
        self.grid = None

    def distance(self,points,gradient=False):
        points = np.asarray(points,dtype=float)
        best = np.full(points.shape[:-1],np.inf)
        direction = np.zeros_like(points)
        for east,north,width,height,yaw in self.columns:
            rotation = axes(yaw)
            local = (points-[east,north])@rotation.T
            if height:
                excess = abs(local)-[width,height]
                exterior = np.maximum(excess,0.)
                length = np.linalg.norm(exterior,axis=-1)
                distance = length+np.minimum(excess.max(-1),0.)
                if gradient:
                    outward = np.where((length>0)[...,None],exterior/length.clip(1e-12)[...,None],np.eye(2)[excess.argmax(-1)])
                    normal = outward*np.where(local<0.,-1.,1.)
            else:
                length = np.linalg.norm(local,axis=-1)
                distance = length-width
                if gradient:
                    normal = local/length.clip(1e-12)[...,None]
            if gradient:
                direction = np.where((distance<best)[...,None],normal@rotation,direction)
            best = np.minimum(best,distance)
        return (best,direction) if gradient else best

    def field(self,points):
        if self.grid is None:
            self.grid = self.distance(np.mgrid[-350:351,-300:301].transpose(1,2,0)*.1)
        points = np.asarray(points,dtype=float)
        coords = points.reshape(-1,2)*10.+[350.,300.]
        values = map_coordinates(self.grid,coords.T,order=1,cval=-np.inf)
        return values.reshape(points.shape[:-1])

    def capsules(self,first,last,radius):
        first,last = np.asarray(first),np.asarray(last)
        best = np.full(first.shape[:-1],np.inf)
        for east,north,width,height,yaw in self.columns:
            center = np.array([east,north])
            if not height:
                gap = segment_distance(center,first,last)-width
            else:
                rotation = axes(yaw)
                half = np.array([width,height])
                left,right = (first-center)@rotation.T,(last-center)@rotation.T
                span = right-left
                parallel = abs(span)<1e-12
                safe = np.where(parallel,1.,span)
                lower,upper = (-half-left)/safe,(half-left)/safe
                enter = np.where(parallel,-np.inf,np.minimum(lower,upper)).max(-1)
                leave = np.where(parallel,np.inf,np.maximum(lower,upper)).min(-1)
                hit = (np.maximum(0.,enter)<=np.minimum(1.,leave)) & ~(parallel & (abs(left)>half)).any(-1)
                endpoints = np.minimum(*[np.linalg.norm(np.maximum(abs(point)-half,0.),axis=-1) for point in (left,right)])
                gap = np.where(hit,0.,endpoints)
                for vertex in corners(np.zeros(2),half,0.):
                    gap = np.minimum(gap,segment_distance(vertex,left,right))
            best = np.minimum(best,gap)
        return best-radius

    def polygon(self,vertices):
        vertices = np.asarray(vertices)
        following = np.roll(vertices,-1,axis=-2)
        result = self.capsules(vertices,following,0.).min(-1)
        edges = following-vertices
        for center in self.columns[:,:2]:
            delta = center-vertices
            cross = edges[...,0]*delta[...,1]-edges[...,1]*delta[...,0]
            inside = (cross>=0.).all(-1)|(cross<=0.).all(-1)
            result = np.where(inside,np.minimum(result,0.),result)
        return result

    def sweep(self,first,last,radius,tolerance=.001):
        first,last = np.asarray(first),np.asarray(last)
        if first.ndim!=2 or first.shape!=last.shape or first.shape[1]!=2 or not len(first):
            raise ValueError('One XY segment per time sample')
        gap = self.capsules(first,last,radius)
        if len(first)==1 or gap.min()<=0.:
            return float(gap.min())
        start,end = np.stack((first,last),1)[:-1],np.stack((first,last),1)[1:]
        distance = np.minimum(gap[:-1],gap[1:])
        bound = np.linalg.norm(end-start,axis=-1).max(-1)/2
        lower = distance-bound
        uncertain = (lower<=0.) & (bound>tolerance)
        answer = lower[~uncertain].min(initial=np.inf)
        for left,right in zip(start[uncertain],end[uncertain]):
            refined = np.stack((left,(left+right)*.5,right))
            answer = min(answer,self.sweep(refined[:,0],refined[:,1],radius,tolerance))
            if answer<=0.:
                break
        return float(answer)
