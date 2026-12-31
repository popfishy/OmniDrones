"""Receding-horizon time and formation search on observed free space."""

import numpy as np

from .rolling import DT,Navigator,at,curve,norm,search,segment,smooth


def stopping_speed(distance,deceleration,delay):
    lag = deceleration*delay
    return np.sqrt(lag**2+2.*deceleration*np.maximum(distance,0.))-lag


def projected_half(span,heading):
    width = .93-.30*(1.25-span)
    cosine,sine = abs(np.cos(heading)),abs(np.sin(heading))
    return np.stack((cosine*width[:,0]+sine*width[:,1],sine*width[:,0]+cosine*width[:,1]),1)


def margin(field,points,half):
    small = half.min(1)
    delta = half-small[:,None]
    return np.minimum(at(field,points+delta),at(field,points-delta))-small


def corridor(solver,state,route,distances,guide,pace):
    tight = at(guide,route)<.96
    changes = np.diff(np.r_[0,tight,0])
    for left,right in zip(np.flatnonzero(changes==1),np.flatnonzero(changes==-1)):
        if distances[right-1]<.55 or distances[right-1]-distances[left]<.5:
            continue
        start,end = route[left],route[right-1]
        axis = np.sign(end-start)*(abs(end-start)==abs(end-start).max())
        if norm(axis)!=1. or np.ptp(route[left:right]@(1.-abs(axis)))>.13:
            continue
        across = 1.-abs(axis)
        middle = np.median(route[left:right]@across)
        start = start+across*(middle-start@across)
        end = end+across*(middle-end@across)
        if left<6:
            for reach in (1.25,.80,.40):
                stop = end+reach*axis
                for speed in (min(2.05,pace),min(1.6,pace)):
                    yield segment(solver,state,stop,speed,True),distances[right-1]+reach*.3
            continue
        entry = start-.09*axis
        exit_point = end+.09*axis
        approach = norm(entry-state[0,:2])
        if approach<.65 or (entry-state[0,:2])@axis<.35*approach:
            continue
        length = norm(exit_point-entry)
        for speed in (min(2.15,pace),min(1.72,pace),1.22):
            braking = max(1.2,speed*.86)
            extent = speed*braking*.5
            incoming = max(0.,state[1,:2]@axis)
            duration = max(.85,approach/min(pace,.68*(speed+incoming)+.15),
                           np.sqrt(2.7*norm(entry-state[0,:2]-axis*((entry-state[0,:2])@axis))))
            knots = np.zeros((4,3,15))
            knots[0,:,:2] = state[:,:2]
            knots[1,0,:2] = entry
            knots[2,0,:2] = exit_point
            knots[1:3,1,:2] = axis*speed
            knots[3,0,:2] = exit_point+extent*axis
            times = np.cumsum([0.,duration,length/speed,braking])
            trial = curve(solver,times,knots,np.arange(0.,times[-1]+DT,DT))[:,:,:3]
            yield trial,distances[right-1]+extent
        break


class AgileNavigator(Navigator):
    interval = 25
    lead = 32
    tracking = 0.
    sway = 0.
    cruise = 3.
    risk = 0.
    align_until = 0

    def formations(self,tick,route,distances,guide,mass,offset):
        width = self.span[tick]
        yaw = self.heading[tick]
        aligned = round(yaw/(np.pi/2))*np.pi/2
        yield self.span[tick:],self.heading[tick:],self.last_resize,'advance'
        if tick<self.last_resize or self.bridge or tick<self.align_until:
            return
        look = min(9.,max(6.5,3.*norm(self.path[tick,1])+1.))
        ahead = route[distances<=look]
        gaps = at(guide,ahead)
        tight = gaps.min()<1.045
        if tight:
            next_gap = int(gaps.argmin())
            direction = ahead[min(next_gap+6,len(ahead)-1)]-ahead[max(next_gap-6,0)]
            axis = int(abs(direction[1])>abs(direction[0]))
            longitudinal = (axis+round(aligned/(np.pi/2)))%2
            target = np.full(2,.95)
            target[longitudinal] = 1.035
            angle = np.arctan2(direction[1],direction[0])
            correction = (angle+np.pi/4)%(np.pi/2)-np.pi/4
            options = [(target,aligned),(np.full(2,.95),aligned)]
            if width.max()<1.05 and abs(yaw-aligned)<.001:
                if width.max()>.96:
                    options = options[1:]
                else:
                    return
            if .04<abs(correction)<.35 and gaps.min()>.97:
                options.insert(0,(target,aligned+np.clip(correction,-.075,.075)))
        elif gaps.min()>1.12 or norm(route[0]-self.goal[:2])<1.:
            options = [(np.full(2,1.25),aligned)]
        else:
            return
        for target,angle in options:
            delta = np.max(abs(target-width))
            if delta<.001 and abs(yaw-angle)<.001:
                continue
            rate = np.clip(.275-.32*max(mass-.15,0.)-.3*norm(offset)-.10*self.sway,.15,.275)
            duration = max(1.3,1.875*delta/rate,1.875*abs(yaw-angle)/.28)
            count = int(np.ceil(duration/DT))
            if tick+count+125>=len(self.path):
                continue
            phase = smooth(np.arange(len(self.path)-tick)/count)
            sizes = width+(target-width)*phase[:,None]
            angles = yaw+(angle-yaw)*phase
            yield sizes,angles,tick+count,'contract' if tight else 'expand'

    def choose(self,tick,safe,guide,mass,offset):
        state = self.path[tick].copy()
        start = state[0,:2]
        goal = self.goal[:2]
        if abs(self.heading[tick]-round(self.heading[tick]/(np.pi/2))*np.pi/2)>.10 or self.status=='align' and tick<self.last_resize:
            return super().choose(tick,safe,guide,mass,offset)
        done = norm(start-goal)<.025 and norm(state[1])<.04
        if done and tick>=self.last_resize and self.span[tick].min()>1.24:
            self.arrival = tick
            return 'hold',None
        settling = not done and norm(self.path[self.stop,0,:2]-goal)<.01
        route = start[None] if done else search(guide,safe,start,goal,True)
        if not len(route) and self.detour:
            route = search(guide,safe,start,goal,True,expanded=True)
        if not len(route):
            return 'blocked',None
        distances = np.r_[0.,norm(np.diff(route,axis=0)).cumsum()]
        profiles = list(self.formations(tick,route,distances,guide,mass,offset))
        self.risk = min(.09,.11*self.tracking+.025*self.sway+.05*norm(offset))
        tight = at(guide,route[distances<7.]).min()<1.045
        if len(profiles)>1:
            profiles = profiles[1:]+profiles[:1]
        unseen = np.flatnonzero(at(safe,route)<=.855)
        limit = 2.45 if self.bridge else 8.75
        last = min(unseen[0]-1 if len(unseen) else len(route)-1,np.searchsorted(distances,limit))
        if last<=0 and not done and not settling:
            return 'occluded',None
        chosen = None
        best = -np.inf
        if not done and not settling:
            far = np.unique(np.r_[np.arange(last,0,-4),np.arange(1,min(last,8)+1)])[::-1]
            samples = start+(route[far,None]-start)*np.linspace(0.,1.,200)[None,:,None]
            indices = far[(at(safe,samples.reshape(-1,2)).reshape(len(far),-1)>.855).all(1)]
            capacity = np.clip(2.68-2.*max(mass-.18,0.)-self.sway*.35,2.,2.68)
            if tight and not self.bridge:
                for trial,progress in corridor(self.solver,state,route[:last+1],distances,guide,self.cruise):
                    end = tick+len(trial)-1
                    if end+125>=len(self.path) or norm(trial[-1,0,:2]-start)<norm(self.path[self.stop,0,:2]-start)+.25:
                        continue
                    if norm(trial[:,2]).max()>capacity or norm(trial[:,1]).max()>self.cruise+.2 or norm(np.diff(trial[:,2],axis=0)).max()>11.*DT:
                        continue
                    for sizes,angles,resize,mode in profiles:
                        count = len(trial)
                        half = projected_half(sizes[:count],angles[:count])
                        extra = self.risk*np.exp(-np.arange(count)*DT/.65)+.0025*norm(trial[:,1])**2
                        if (margin(safe,trial[:,0,:2],half)<=.015+extra).any():
                            continue
                        if end<resize:
                            continue
                        chosen = trial,sizes,angles,resize,mode,progress
                        best = progress-.3*count*DT
                        break
                    if chosen:
                        break
            for index in indices:
                delta = route[index]-start
                remaining = norm(delta)
                if remaining<.001 or remaining<.07 and norm(route[index]-goal)>.001:
                    continue
                if self.stop>tick and norm(route[index]-goal)>.001 and remaining<norm(self.path[self.stop,0,:2]-start)+.30:
                    break
                if chosen and distances[index]<chosen[-1]-.45:
                    break
                bend = norm(state[1,:2]-delta*(state[1,:2]@delta)/remaining**2)
                pace = min(self.cruise,stopping_speed(remaining,capacity*.75,.42),
                           3.1-1.5*abs(mass-.18)-norm(offset)-.5*bend,np.sqrt(1.55*remaining))
                if self.bridge:
                    pace = min(pace,1.75)
                for speed in (pace,.79*pace,min(pace,1.3)):
                    trial = segment(self.solver,state,route[index],max(.65,speed),not self.bridge)
                    end = tick+len(trial)-1
                    if end+125>=len(self.path):
                        continue
                    accel = norm(trial[:,2])
                    velocity = norm(trial[:,1])
                    jerk = norm(np.diff(trial[:,2],axis=0))/DT
                    if accel.max()>capacity or velocity.max()>self.cruise+.20 or jerk.max()>11.:
                        continue
                    for sizes,angles,resize,mode in profiles:
                        count = len(trial)
                        half = projected_half(sizes[:count],angles[:count])
                        clearance = margin(safe,trial[:,0,:2],half)
                        extra = self.risk*np.exp(-np.arange(count)*DT/.65)+.0025*velocity**2
                        if (clearance<=.015+extra).any():
                            continue
                        if resize>end:
                            tail = projected_half(sizes[count-1:resize-tick+1],angles[count-1:resize-tick+1])
                            if margin(safe,trial[-1:,0,:2],tail).min()<=.015:
                                continue
                        effort = np.mean(accel**2)+.04*np.mean(jerk**2)
                        penalty = norm(sizes[-1]-(.95 if tight else 1.25))
                        score = distances[index]-.30*count*DT-.045*effort-1.2*penalty
                        score += .18*min(.3,clearance.min())+.14*(np.ptp(sizes[-1])>.04)
                        if score>best:
                            chosen = trial,sizes,angles,resize,mode,distances[index]
                            best = score
                    if chosen:
                        break
        if chosen:
            trial,sizes,angles,resize,mode,_ = chosen
            self.stop = tick+len(trial)-1
            trial[:,0,2] = self.start[2]
            self.path[tick:self.stop+1] = trial
            self.path[self.stop+1:] = trial[-1]
            self.span[tick:],self.heading[tick:],self.last_resize = sizes,angles,resize
            return mode,max(self.stop,resize)
        for sizes,angles,resize,mode in profiles:
            if mode=='advance':
                continue
            if mode=='contract' and self.span[tick].max()<1.05 and not done:
                continue
            end = max(self.stop,resize)
            half = projected_half(sizes[:end-tick+1],angles[:end-tick+1])
            if margin(safe,self.path[tick:end+1,0,:2],half).min()>.015:
                self.span[tick:],self.heading[tick:],self.last_resize = sizes,angles,resize
                return mode,end
        return ('commit' if self.stop>tick else 'brake'),None
