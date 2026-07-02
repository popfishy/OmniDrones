"""
Stage 2: Drone (de-articulated) + sphere connected by FixedJoint.
All prims in _design_scene() — BEFORE sim.reset().

Run: train && conda run -n sim python scripts/test_stage2_drone_sphere.py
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
    "viewer": {"eye": [3., 3., 4.], "lookat": [0., 0., 2.5], "resolution": [1280, 720]},
})
init_simulation_app(cfg)

import omni.usd
from pxr import UsdGeom, UsdPhysics, Gf
import omni.physx.scripts.utils as script_utils
import omni.isaac.core.utils.prims as prim_utils
from omni_drones.envs.isaac_env import IsaacEnv
from tensordict.tensordict import TensorDict
from torchrl.data import CompositeSpec, UnboundedContinuousTensorSpec


class Stage2Env(IsaacEnv):
    def __init__(self, cfg, headless):
        self.drone_base_link = None
        self.test_sphere = None
        super().__init__(cfg, headless)

    def _design_scene(self):
        import omni_drones.utils.scene as scene_utils
        scene_utils.design_scene()

        stage = omni.usd.get_context().get_stage()
        m = "/World/envs/env_0"

        # Drone from USD
        drone_path = f"{m}/drone"
        drone_usd = os.path.join(project_root, "omni_drones/robots/assets/usd/differential_uav.usd")
        prim_utils.create_prim(drone_path, usd_path=drone_usd, translation=(0, 0, 3.0))

        # Remove ArticulationRootAPI (matching production code)
        drone_root = stage.GetPrimAtPath(drone_path)
        drone_root.RemoveAPI(UsdPhysics.ArticulationRootAPI)

        # Sphere at same position
        sphere = UsdGeom.Sphere.Define(stage, f"{m}/test_sphere")
        sphere.CreateRadiusAttr(0.08)
        sphere.AddTranslateOp().Set(Gf.Vec3f(0, 0, 3.0))
        UsdPhysics.RigidBodyAPI.Apply(sphere.GetPrim())
        UsdPhysics.MassAPI.Apply(sphere.GetPrim()).CreateMassAttr().Set(0.1)

        # FixedJoint: sphere → drone base_link
        base_link = stage.GetPrimAtPath(f"{drone_path}/base_link")
        joint = script_utils.createJoint(stage, "Fixed", sphere.GetPrim(), base_link)
        joint.GetAttribute("physics:excludeFromArticulation").Set(True)

        self.drone_base_link = base_link
        self.test_sphere = sphere
        return ["/World/defaultGroundPlane"]

    def _set_specs(self):
        self.observation_spec = CompositeSpec({"d": UnboundedContinuousTensorSpec((1,))}).expand(self.num_envs).to(self.device)
        self.action_spec = CompositeSpec({"d": UnboundedContinuousTensorSpec((1,))}).expand(self.num_envs).to(self.device)
        self.reward_spec = CompositeSpec({"d": UnboundedContinuousTensorSpec((1,))}).expand(self.num_envs).to(self.device)
    def _reset_idx(self, env_ids): pass
    def _pre_sim_step(self, td): pass
    def _compute_state_and_obs(self): return TensorDict({}, self.batch_size)
    def _compute_reward_and_done(self): return TensorDict({"done": torch.zeros(self.num_envs, 1, dtype=torch.bool)}, self.batch_size)


env = Stage2Env(cfg, headless=True)
bl = env.drone_base_link
sp = env.test_sphere

# Helper: read WORLD position using XformCache
xcache = UsdGeom.XformCache()
def world_pos(prim):
    return np.array(xcache.GetLocalToWorldTransform(prim).ExtractTranslation())

print("Stage 2: Drone (no Articulation) + Sphere FixedJoint")
frames = []
for i in range(150):
    xcache.Clear()  # positions change each step
    env.sim.step(render=True)
    frames.append(env.render(mode="rgb_array").copy())
    if i % 30 == 0:
        dp = world_pos(bl)
        sp_pos = world_pos(sp.GetPrim())
        print(f"  step {i:3d}: drone=({dp[0]:.2f},{dp[1]:.2f},{dp[2]:.2f})  "
              f"sphere=({sp_pos[0]:.2f},{sp_pos[1]:.2f},{sp_pos[2]:.2f})  "
              f"dist={np.linalg.norm(sp_pos-dp):.3f}m")

xcache.Clear()
fd = np.linalg.norm(world_pos(sp.GetPrim()) - world_pos(bl))
print(f"\nFinal distance: {fd:.3f}m  →  {'PASS' if fd < 0.2 else 'FAIL'}")

out_dir = os.path.join(os.path.dirname(__file__), "_outputs")
os.makedirs(out_dir, exist_ok=True)
import imageio
imageio.mimsave(os.path.join(out_dir, "test_stage2_drone_sphere.mp4"), np.stack(frames), fps=30, codec="libx264")
print(f"Video saved: {out_dir}/test_stage2_drone_sphere.mp4")
env.close()
