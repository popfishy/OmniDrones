"""Search horizontal position, yaw and rectangular envelope in forest coordinates."""

from heapq import heappop,heappush
import math

import numpy as np

from .net_clearance import axes


STEP = .25
ANGLE = np.pi/12


class ConfigurationSearch:
    def __init__(self,columns,widths,margin=.17,bounds=None,step=STEP,angle_step=ANGLE):
        self.step = step
        self.angle_step = angle_step
        self.headings = round(np.pi/angle_step)
        self.columns = np.array(columns,dtype=float).reshape(-1,5)
        self.half = np.asarray(widths)/2+margin
        self.resize_cost = (2.*np.max(abs(self.half[:,None]-self.half),axis=2)).tolist()
        self.centers = self.columns[:,:2]
        self.frames = np.array([axes(angle) for angle in self.columns[:,4]])
        self.sizes = self.columns[:,2:4]
        self.circles = self.sizes[:,1]==0
        self.radii = np.linalg.norm(self.sizes,axis=1)
        self.cache = {}
        self.bounds = None if bounds is None else np.asarray(bounds)

    def gap(self,center,yaw,half):
        center = np.asarray(center)
        delta = self.centers-center
        bound = np.linalg.norm(delta,axis=1)-self.radii-np.linalg.norm(half)
        gap = min(1.,10.-abs(center[1])-abs(axes(yaw)[:,1])@half)
        if self.bounds is not None:
            gap = min(1.,(self.bounds-abs(center)-abs(axes(yaw)).T@half).min())
        near = bound<gap
        if not near.any():
            return gap
        rotation = axes(yaw)
        local = delta[near]@rotation.T
        excess = abs(local)-half
        adjacent = self.circles[near]
        if adjacent.any():
            distance = np.linalg.norm(excess[adjacent].clip(min=0.),axis=1)-self.radii[near][adjacent]
            gap = min(gap,distance.min())
        if not adjacent.all():
            frames = self.frames[near][~adjacent]
            extent = self.sizes[near][~adjacent]
            project = abs(frames@rotation.T)
            along = excess[~adjacent]-np.einsum('ni,nij->nj',extent,project)
            across = abs(np.einsum('nij,nj->ni',frames,delta[near][~adjacent]))-extent-project@half
            gap = min(gap,np.maximum(along.max(1),across.max(1)).min())
        return gap

    def pose(self,state):
        east,north,angle,index = state
        return np.array([east*self.step,north*self.step]),angle*self.angle_step,self.half[index]

    def distance(self,state):
        if state not in self.cache:
            self.cache[state] = self.gap(*self.pose(state))
        return self.cache[state]

    def edge(self,first,second):
        left,yaw,half = self.pose(first)
        right,heading,other = self.pose(second)
        if self.distance(first)<=0 or self.distance(second)<=0:
            return False
        delta = (heading-yaw+np.pi/2)%np.pi-np.pi/2
        if not delta:
            envelope = np.maximum(half,other)+abs((right-left)@axes(yaw).T)/2
            return self.gap((left+right)/2,yaw,envelope)>0.
        samples = max(1,math.ceil(abs(delta)/.04))
        radius = np.linalg.norm(np.maximum(half,other))
        padding = (np.linalg.norm(right-left)+abs(delta)*radius)/(2*samples)
        for fraction in (np.arange(samples)+.5)/samples:
            if self.gap(left+(right-left)*fraction,yaw+delta*fraction,np.maximum(half,other)+padding)<=0:
                return False
        return True

    def search(self,start=(0,0,0,0),end=(80,0,0,0),max_expansions=None,remaining=None):
        if min(self.distance(start),self.distance(end))<=0:
            return []
        if remaining is not None:
            origin = np.array(remaining.shape)//2
        def heuristic(state):
            if remaining is not None:
                return 1.6*remaining[state[0]+origin[0],state[1]+origin[1]]
            return self.step*math.hypot(end[0]-state[0],end[1]-state[1])
        queue = [(heuristic(start),0.,start)]
        parent,cost = {start:None},{start:0.}
        expanded = 0
        while queue:
            _,value,state = heappop(queue)
            if value>cost[state]:
                continue
            if state==end:
                route = []
                while state is not None:
                    route.append(state)
                    state = parent[state]
                return route[::-1]
            if max_expansions is not None and expanded>=max_expansions:
                return []
            expanded += 1
            east,north,angle,index = state
            neighbors = [(east+dx,north+dy,angle,index) for dx,dy in
                         ((1,0),(1,1),(1,-1),(0,1),(0,-1),(-1,0),(-1,1),(-1,-1))]
            neighbors.extend((east,north,(angle+step)%self.headings,index) for step in (-1,1))
            neighbors.extend((east,north,angle,other) for other in range(len(self.half)) if other!=index)
            for candidate in neighbors:
                if self.bounds is None and not (0<=candidate[0]<=80 and abs(candidate[1])<=37):
                    continue
                length = self.step*math.hypot(candidate[0]-east,candidate[1]-north)
                penalty = .35*(angle!=candidate[2])+.85*(index!=candidate[3])+.01*bool(index)
                if remaining is not None:
                    penalty = .08*(angle!=candidate[2])+self.resize_cost[index][candidate[3]]
                    penalty += .01*bool(index)
                candidate_cost = value+length+penalty
                if cost.get(candidate,np.inf)<=candidate_cost:
                    continue
                gap = self.distance(candidate)
                if gap<=0:
                    continue
                candidate_cost += .002/(gap+.035)
                if cost.get(candidate,np.inf)<=candidate_cost:
                    continue
                if min(self.distance(state),gap)<.4 and not self.edge(state,candidate):
                    continue
                cost[candidate],parent[candidate] = candidate_cost,state
                heappush(queue,(candidate_cost+heuristic(candidate),candidate_cost,candidate))
        return []


def grid_graph(clearance,step,weight):
    from scipy.sparse import coo_matrix
    valid = clearance>0.
    cells = np.arange(valid.size).reshape(valid.shape)
    nodes,neighbors,costs = [],[],[]
    for east,north in ((0,1),(1,0),(1,1),(1,-1)):
        rows,cols = np.nonzero(valid)
        inside = (rows+east<len(valid))&(cols+north>=0)&(cols+north<valid.shape[1])
        rows,cols = rows[inside],cols[inside]
        usable = valid[rows+east,cols+north]&valid[rows,cols+north]&valid[rows+east,cols]
        rows,cols = rows[usable],cols[usable]
        gap = np.minimum(clearance[rows,cols],clearance[rows+east,cols+north])
        nodes.append(cells[rows,cols])
        neighbors.append(cells[rows+east,cols+north])
        costs.append(step*math.hypot(east,north)*(1.+weight/(gap+.08)))
    return coo_matrix((np.concatenate(costs),(np.concatenate(nodes),np.concatenate(neighbors))),
                      shape=(valid.size,valid.size)).tocsr()


def grid_path(clearance, start, goal, step, weight=0.):
    from scipy.sparse.csgraph import dijkstra
    origin = np.array(clearance.shape)//2
    source,target = np.rint(np.asarray([start,goal])/step).astype(int)+origin
    if clearance[tuple(source)]<=0. or clearance[tuple(target)]<=0.:
        return np.empty((0,2))
    graph = grid_graph(clearance,step,weight)
    first,last = np.ravel_multi_index(np.array([source,target]).T,clearance.shape)
    distance,parents = dijkstra(graph,directed=False,indices=first,return_predecessors=True)
    if not np.isfinite(distance[last]):
        return np.empty((0,2))
    route = [last]
    while route[-1]!=first:
        route.append(parents[route[-1]])
    return (np.array(np.unravel_index(route[::-1],clearance.shape)).T-origin)*step


def gap_grid(columns,bounds,step,yaw,half):
    counts = np.rint(np.asarray(bounds)/step).astype(int)
    east_axis,north_axis = [np.arange(-count,count+1)*step for count in counts]
    rotation = axes(yaw)
    radius = abs(rotation).T@half
    result = np.minimum(bounds[0]-abs(east_axis[:,None])-radius[0],bounds[1]-abs(north_axis)-radius[1])
    for east,north,width,depth,angle in columns:
        center = np.array([east,north])
        lower,upper = np.rint((center+np.array([[-3.5],[3.5]]))/step).astype(int)+counts
        region = tuple(slice(max(0,left),right+1) for left,right in zip(lower,upper))
        horizontal = east_axis[region[0],None]-east
        vertical = north_axis[region[1]]-north
        if yaw:
            first = abs(horizontal*rotation[0,0]+vertical*rotation[0,1])-half[0]
            second = abs(horizontal*rotation[1,0]+vertical*rotation[1,1])-half[1]
        else:
            first,second = abs(horizontal)-half[0],abs(vertical)-half[1]
        if depth:
            frame = axes(angle)
            project = abs(frame@rotation.T)
            extent = project@half
            along = np.array([width,depth])@project
            gap = np.maximum(first-along[0],second-along[1])
            for axis,size in enumerate((width,depth)):
                across = abs(horizontal*frame[axis,0]+vertical*frame[axis,1])-size-extent[axis]
                np.maximum(gap,across,out=gap)
        else:
            gap = np.sqrt(first.clip(min=0.)**2+second.clip(min=0.)**2)-width
        np.minimum(result[region],gap,out=result[region])
    return result
