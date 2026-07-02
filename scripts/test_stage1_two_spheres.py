"""
Stage 1: Two spheres connected by a FixedJoint.
All prims created in _design_scene() — BEFORE sim.reset().

Run: train && conda run -n sim python scripts/test_stage1_two_spheres.py
"""
import ctypes
ctypes.CDLL("libX11.so.6").XInitThreads()

import os, numpy as np, torch

from omni_drones import init_simulation_app
from omegaconf import OmegaConf

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
task_cfg = OmegaConf.load(os.path.join(project_root, "cfg/task/NetCapture/NetCapture.yaml"))
base_env = OmegaConf.load(os.path.join(project_root, "cfg/base/env_base.yaml"))
base_sim = OmegaConf.load(os.path.join(project_root, "cfg/base/sim_base.yaml"))
task_cfg = OmegaConf.merge(base_env, base_sim, task_cfg)
task_cfg.env.num_envs = 1

cfg = OmegaConf.create({
    "headless": True, "sim": task_cfg.sim, "env": task_cfg.env, "task": task_cfg,
    "viewer": {"eye": [3., 3., 3.], "lookat": [0., 0., 1.5], "resolution": [1280, 720]},
})
init_simulation_app(cfg)

import omni.usd
from pxr import UsdGeom, UsdPhysics, Gf, Sdf
import omni.physx.scripts.utils as script_utils
from omni_drones.envs.isaac_env import IsaacEnv
from tensordict.tensordict import TensorDict
from torchrl.data import CompositeSpec, UnboundedContinuousTensorSpec


class Stage1Env(IsaacEnv):
    """Test env: two spheres + FixedJoint."""

    def __init__(self, cfg, headless):
        self.test_sphere_a = None  # set in _design_scene
        self.test_sphere_b = None
        super().__init__(cfg, headless)

    def _design_scene(self):
        import omni_drones.utils.scene as scene_utils
        scene_utils.design_scene()

        stage = omni.usd.get_context().get_stage()
        m = "/World/envs/env_0"

        # Sphere A — anchor, no gravity
        sa = UsdGeom.Sphere.Define(stage, f"{m}/sphere_a")
        sa.CreateRadiusAttr(0.1)
        sa.AddTranslateOp().Set(Gf.Vec3f(0, 0, 2.0))
        UsdPhysics.RigidBodyAPI.Apply(sa.GetPrim())
        UsdPhysics.MassAPI.Apply(sa.GetPrim()).CreateMassAttr().Set(100.0)
        sa.GetPrim().CreateAttribute("physics:disableGravity", Sdf.ValueTypeNames.Bool, False).Set(True)

        # Sphere B — hanging
        sb = UsdGeom.Sphere.Define(stage, f"{m}/sphere_b")
        sb.CreateRadiusAttr(0.08)
        sb.AddTranslateOp().Set(Gf.Vec3f(0, 0, 1.5))
        UsdPhysics.RigidBodyAPI.Apply(sb.GetPrim())
        UsdPhysics.MassAPI.Apply(sb.GetPrim()).CreateMassAttr().Set(0.1)

        # FixedJoint
        joint = script_utils.createJoint(stage, "Fixed", sb.GetPrim(), sa.GetPrim())
        joint.GetAttribute("physics:excludeFromArticulation").Set(True)

        self.test_sphere_a = sa
        self.test_sphere_b = sb
        return ["/World/defaultGroundPlane"]

    def _set_specs(self):
        self.observation_spec = CompositeSpec({"d": UnboundedContinuousTensorSpec((1,))}).expand(self.num_envs).to(self.device)
        self.action_spec = CompositeSpec({"d": UnboundedContinuousTensorSpec((1,))}).expand(self.num_envs).to(self.device)
        self.reward_spec = CompositeSpec({"d": UnboundedContinuousTensorSpec((1,))}).expand(self.num_envs).to(self.device)

    def _reset_idx(self, env_ids): pass
    def _pre_sim_step(self, td): pass
    def _compute_state_and_obs(self): return TensorDict({}, self.batch_size)
    def _compute_reward_and_done(self): return TensorDict({"done": torch.zeros(self.num_envs, 1, dtype=torch.bool)}, self.batch_size)


env = Stage1Env(cfg, headless=True)
sa = env.test_sphere_a
sb = env.test_sphere_b

xcache = UsdGeom.XformCache()
def world_pos(prim): return np.array(xcache.GetLocalToWorldTransform(prim).ExtractTranslation())

frames = []
total_steps = 150
print("Stage 1: Two spheres + FixedJoint")
for i in range(total_steps):
    xcache.Clear()
    env.sim.step(render=True)
    frames.append(env.render(mode="rgb_array").copy())
    if i % 30 == 0:
        pa = world_pos(sa.GetPrim())
        pb = world_pos(sb.GetPrim())
        print(f"  step {i:3d}: sphere_a=({pa[0]:.3f},{pa[1]:.3f},{pa[2]:.3f})  "
              f"sphere_b=({pb[0]:.3f},{pb[1]:.3f},{pb[2]:.3f})  dist={np.linalg.norm(pb-pa):.3f}m")

xcache.Clear()
fd = np.linalg.norm(world_pos(sb.GetPrim()) - world_pos(sa.GetPrim()))
print(f"\nFinal distance: {fd:.3f}m")
print(f"{'PASS' if fd < 0.6 else 'FAIL'}")

out_dir = os.path.join(os.path.dirname(__file__), "_outputs")
os.makedirs(out_dir, exist_ok=True)
import imageio
imageio.mimsave(os.path.join(out_dir, "test_stage1_two_spheres.mp4"), np.stack(frames), fps=30, codec="libx264")
print(f"Video saved: {out_dir}/test_stage1_two_spheres.mp4")
env.close()
