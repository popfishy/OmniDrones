"""Conservative swept world bounds at every physics substep for vertical trees."""

import numpy as np
import torch

from omni_drones.planning.net_clearance import Forest
from omni_drones.utils.torch import quaternion_to_rotation_matrix


def plant(env,forests,natural=False):
    import omni.usd
    from pxr import Gf,UsdGeom,UsdPhysics,UsdLux,Sdf
    stage = omni.usd.get_context().get_stage()
    display = env.enable_viewport and len(forests)==1
    if display:
        from pxr import UsdShade
        for prim in stage.Traverse():
            if prim.GetTypeName().endswith('Light'):
                UsdGeom.Imageable(prim).MakeInvisible()
        sky = UsdLux.DomeLight.Define(stage,'/World/ForestSky')
        sky.CreateIntensityAttr(650.)
        UsdLux.ShadowAPI.Apply(sky.GetPrim()).CreateShadowEnableAttr(False)
        material = UsdShade.Material.Define(stage,'/World/FieldMaterial')
        surface = UsdShade.Shader.Define(stage,'/World/FieldMaterial/Surface')
        surface.CreateIdAttr('UsdPreviewSurface')
        surface.CreateInput('emissiveColor',Sdf.ValueTypeNames.Color3f).Set((.31,.34,.36))
        surface.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set((.08,.08,.08))
        surface.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(1.)
        material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(),'surface')
        floor = stage.GetPrimAtPath(env.envs_prim_paths[0]+'/Floor')
        UsdShade.MaterialBindingAPI.Apply(floor).Bind(material)
    for slot,(path,columns) in enumerate(zip(env.envs_prim_paths,forests)):
        if slot:
            stage.OverridePrim(path+'/Forest0').SetActive(False)
        root = f'{path}/Forest{slot}'
        UsdGeom.Xform.Define(stage,root)
        if display:
            UsdGeom.Xform.Define(stage,f'{path}/Canopy')
        for index,(east,north,width,depth,yaw) in enumerate(columns):
            heights = [(14.,True)]
            if display:
                heights.append((6. if not natural else 5.3+.7*np.sin(east*3.1+north*1.9),False))
            for height,physical in heights:
                name = f'{root}/Column{index}' if physical else f'{path}/Canopy/Column{index}'
                if depth:
                    tree = UsdGeom.Cube.Define(stage,name)
                    tree.CreateSizeAttr(2.)
                    tree.AddTranslateOp().Set((east,north,height/2))
                    tree.AddRotateZOp().Set(float(np.rad2deg(yaw)))
                    tree.AddScaleOp().Set(Gf.Vec3f(width,depth,height/2))
                else:
                    tree = UsdGeom.Cylinder.Define(stage,name)
                    tree.CreateHeightAttr(height)
                    tree.CreateRadiusAttr(width)
                    tree.AddTranslateOp().Set((east,north,height/2))
                color = (.22,.13,.065) if natural else (.018,.095,.049) if index%2 else (.028,.13,.076)
                tree.CreateDisplayColorAttr([color])
                if physical:
                    UsdPhysics.CollisionAPI.Apply(tree.GetPrim())
                    if display:
                        tree.MakeInvisible()
                else:
                    tree.GetPrim().CreateAttribute('primvars:doNotCastShadows',Sdf.ValueTypeNames.Bool).Set(True)
        active = [child for child in stage.GetPrimAtPath(path).GetChildren() if child.GetName().startswith('Forest')]
        if len(active)!=1 or len(active[0].GetChildren())!=len(columns):
            raise RuntimeError('Cross-environment forest inheritance')


class SweptBounds:
    def __init__(self,env,forests,component_bounds=None,entry_ticks=None):
        count = max(map(len,forests))
        trees = np.full((len(forests),count,5),0.)
        trees[:,:,0] = 100.
        for slot,columns in enumerate(forests):
            trees[slot,:len(columns)] = columns
        yaw = trees[:,:,4]
        width,depth = trees[:,:,2],trees[:,:,3]
        extent = np.stack((abs(np.cos(yaw))*width+abs(np.sin(yaw))*depth,
                           abs(np.sin(yaw))*width+abs(np.cos(yaw))*depth),2)
        extent[depth==0] = 0.
        self.centers = env.start.new_tensor(trees[:,:,:2])
        self.extent = env.start.new_tensor(extent)
        self.radius = env.start.new_tensor(np.where(depth==0,width,0.))
        self.bounds = None if component_bounds is None else env.start.new_tensor(component_bounds)
        self.entry_ticks = entry_ticks
        self.forests = forests
        self.broad = env.start.new_zeros(len(forests))
        self.previous = None
        self.closest = env.start.new_full((len(forests),),float('inf'))
        self.non_body = self.closest.clone()
        self.body_samples = None
        self.net_samples = None
        self.envelope = env.start.new_zeros((len(forests),))
        self.first = env.start.new_zeros((len(forests),))
        self.count = 0
        self.horizons = env.start.new_full((len(forests),),float('inf'))

    def __call__(self,env):
        nodes,_,ropes,rotation = env._link_poses()
        minimum,maximum = env._bounds(env.drone.pos,nodes,ropes,rotation)
        center,quat = env.cube.get_world_poses(clone=False)
        center = center-env.envs_positions
        matrix = quaternion_to_rotation_matrix(quat)
        half = env.half_payload[:,0]
        extent = torch.where(env.spheres,half,(matrix.abs()@half[...,None]).squeeze(-1))
        if self.bounds is None:
            low = torch.stack((minimum.amin(1),center-extent),1)[:,:,:2]
            high = torch.stack((maximum.amax(1),center+extent),1)[:,:,:2]
        else:
            low = torch.cat((minimum,(center-extent)[:,None]),1)[:,:,:2]
            high = torch.cat((maximum,(center+extent)[:,None]),1)[:,:,:2]
        if self.previous is not None:
            active = self.count<=self.horizons
            before,after = self.previous
            swept_low,swept_high = torch.minimum(low,before),torch.maximum(high,after)
            excess = torch.maximum(swept_low[:,:,None]-self.centers[:,None],self.centers[:,None]-swept_high[:,:,None])-self.extent[:,None]
            gap = excess.clamp_min(0.).norm(dim=3)+excess.amax(3).clamp_max(0.)-self.radius[:,None]
            closest = (gap.amin((1,2))-.002).masked_fill(~active,float('inf'))
            if self.body_samples is not None:
                self.non_body = torch.minimum(self.non_body,(gap[:,4:].amin((1,2))-.002).masked_fill(~active,float('inf')))
            if self.bounds is not None:
                outside = (torch.maximum(-swept_low,swept_high)>self.bounds).any((1,2))
                if self.entry_ticks is not None:
                    entered = self.count>=self.entry_ticks
                    outside |= entered & ((swept_low[:,:,1]<2.) | (swept_high[:,:,1]>22.)).any(1)
                env.fail[:,3] |= active & outside
                suspect = active & (closest<=0.)
                self.broad += suspect
                if suspect.any():
                    for slot in suspect.nonzero().flatten().tolist():
                        pairs = (gap[slot]<=.002).nonzero().cpu().numpy()
                        distance = float(gap[slot].masked_fill(gap[slot]<=.002,float('inf')).min())-.002
                        for component,tree in pairs:
                            column = self.forests[slot][tree]
                            if component<4:
                                start = (before[slot,component]+after[slot,component])/2
                                stop = (low[slot,component]+high[slot,component])/2
                                clearance = Forest([column]).capsules(start.cpu().numpy(),stop.cpu().numpy(),env.drone_envelope_radius_m)
                            else:
                                clearance = float(gap[slot,component,tree])
                            distance = min(distance,float(clearance)-.002)
                        closest[slot] = distance
            self.closest = torch.minimum(self.closest,closest)
            gate = 16. if env.pickup else 10.
            within = (low[:,0,0]<gate+1.) & (high[:,0,0]>gate-1.) & active
            self.envelope = torch.maximum(self.envelope,(high[:,:,1].amax(1)-low[:,:,1].amin(1))*within)
            self.first = torch.where((self.first==0)&(closest<=0),self.count*env.dt,self.first)
            env.fail[:,5] |= closest<=0
        if self.body_samples is not None:
            self.body_samples.append(env.drone.pos[...,:2].clone())
        if self.net_samples is not None:
            self.net_samples.append(torch.cat((center[:,None],nodes),1))
        self.previous = low,high
        self.count += 1
