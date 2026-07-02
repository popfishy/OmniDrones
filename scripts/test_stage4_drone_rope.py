"""
Stage 4: Single drone + rope chain + weight sphere.
All prims in _design_scene() — BEFORE sim.reset().

drone_base_link → FixedJoint → seg_0 → D6×11 → seg_11 → FixedJoint → weight

Run: train && conda run -n sim python scripts/test_stage4_drone_rope.py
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
    "viewer": {"eye": [3., 3., 4.], "lookat": [0., 0., 2.0], "resolution": [1280, 720]},
})
init_simulation_app(cfg)

import omni.usd
from pxr import UsdGeom, UsdPhysics, Gf, PhysxSchema
import omni.physx.scripts.utils as script_utils
import omni.isaac.core.utils.prims as prim_utils
from omni_drones.envs.isaac_env import IsaacEnv
from omni_drones.utils.scene import _lock_d6_trans_and_rotx
from tensordict.tensordict import TensorDict
from torchrl.data import CompositeSpec, UnboundedContinuousTensorSpec

N, L, R = 12, 0.06, 0.02
j_off = L / 2 - L / 8
damp, stiff = 10.0, 1.0
drone_z = 3.0
rope_z_offset = (N - 1) * L * 0.75  # 0.495


class Stage4Env(IsaacEnv):
    def __init__(self, cfg, headless):
        self.base_link = None
        self.links = None
        self.weight_prim = None
        super().__init__(cfg, headless)

    def _design_scene(self):
        import omni_drones.utils.scene as scene_utils
        scene_utils.design_scene()

        stage = omni.usd.get_context().get_stage()
        m = "/World/envs/env_0"

        # Drone
        drone_path = f"{m}/drone"
        drone_usd = os.path.join(project_root, "omni_drones/robots/assets/usd/differential_uav.usd")
        prim_utils.create_prim(drone_path, usd_path=drone_usd, translation=(0, 0, drone_z))
        drone_root = stage.GetPrimAtPath(drone_path)
        drone_root.RemoveAPI(UsdPhysics.ArticulationRootAPI)
        base_link = stage.GetPrimAtPath(f"{drone_path}/base_link")

        # Rope xform
        rp = f"{m}/rope"
        rx = UsdGeom.Xform.Define(stage, rp)
        rx.AddTranslateOp().Set(Gf.Vec3f(0, 0, drone_z))
        rx.AddRotateXYZOp().Set(Gf.Vec3f(0, 90, 0))

        # Segments
        links = []
        for i in range(N):
            lp = f"{rp}/seg_{i}"
            c = UsdGeom.Capsule.Define(stage, lp)
            c.CreateHeightAttr(L / 2); c.CreateRadiusAttr(R); c.CreateAxisAttr("X")
            c.AddTranslateOp().Set((i * (L - L / 4), 0, 0))
            c.AddOrientOp().Set(Gf.Quatf(1.0))
            UsdPhysics.RigidBodyAPI.Apply(c.GetPrim())
            UsdPhysics.MassAPI.Apply(c.GetPrim()).CreateMassAttr().Set(0.01)
            UsdPhysics.CollisionAPI.Apply(c.GetPrim())
            PhysxSchema.PhysxCollisionAPI.Apply(c.GetPrim())
            if links:
                j = script_utils.createJoint(stage, "D6", links[-1], c.GetPrim())
                j.GetAttribute("physics:localPos0").Set((j_off, 0, 0))
                j.GetAttribute("physics:localPos1").Set((-j_off, 0, 0))
                _lock_d6_trans_and_rotx(j)
                for dof in ("rotY", "rotZ"):
                    j.GetAttribute(f"limit:{dof}:physics:low").Set(-110)
                    j.GetAttribute(f"limit:{dof}:physics:high").Set(110)
                    UsdPhysics.DriveAPI.Apply(j, dof)
                    j.GetAttribute(f"drive:{dof}:physics:damping").Set(damp)
                    j.GetAttribute(f"drive:{dof}:physics:stiffness").Set(stiff)
            links.append(c.GetPrim())

        # Weight
        w_z = drone_z - rope_z_offset  # 2.505
        w = UsdGeom.Sphere.Define(stage, f"{m}/weight")
        w.CreateRadiusAttr(0.1)
        w.AddTranslateOp().Set(Gf.Vec3f(0, 0, w_z))
        UsdPhysics.RigidBodyAPI.Apply(w.GetPrim())
        UsdPhysics.MassAPI.Apply(w.GetPrim()).CreateMassAttr().Set(0.1)

        # FixedJoints
        jd = script_utils.createJoint(stage, "Fixed", links[0], base_link)
        jd.GetAttribute("physics:excludeFromArticulation").Set(True)
        jw = script_utils.createJoint(stage, "Fixed", links[-1], w.GetPrim())
        jw.GetAttribute("physics:excludeFromArticulation").Set(True)

        self.base_link = base_link
        self.links = links
        self.weight_prim = w
        return ["/World/defaultGroundPlane"]

    def _set_specs(self):
        self.observation_spec = CompositeSpec({"d": UnboundedContinuousTensorSpec((1,))}).expand(self.num_envs).to(self.device)
        self.action_spec = CompositeSpec({"d": UnboundedContinuousTensorSpec((1,))}).expand(self.num_envs).to(self.device)
        self.reward_spec = CompositeSpec({"d": UnboundedContinuousTensorSpec((1,))}).expand(self.num_envs).to(self.device)
    def _reset_idx(self, env_ids): pass
    def _pre_sim_step(self, td): pass
    def _compute_state_and_obs(self): return TensorDict({}, self.batch_size)
    def _compute_reward_and_done(self): return TensorDict({"done": torch.zeros(self.num_envs, 1, dtype=torch.bool)}, self.batch_size)


env = Stage4Env(cfg, headless=True)
bl = env.base_link
links = env.links
w = env.weight_prim

xcache = UsdGeom.XformCache()
def wpos(p): return np.array(xcache.GetLocalToWorldTransform(p).ExtractTranslation())

print("Stage 4: Drone + Rope + Weight")
print("Initial positions:")
xcache.Clear()
for name, p in [("drone_base_link", bl), ("seg_0", links[0]), ("seg_11", links[-1]),
                ("weight", w.GetPrim())]:
    print(f"  {name}: {wpos(p)}")

frames = []
for i in range(150):
    xcache.Clear()
    env.sim.step(render=True)
    frames.append(env.render(mode="rgb_array").copy())
    if i % 30 == 0:
        print(f"  step {i:3d}: drone={wpos(bl)}  seg_0={wpos(links[0])}  "
              f"seg_11={wpos(links[-1])}  w={wpos(w.GetPrim())}")

xcache.Clear()
d2s0 = np.linalg.norm(wpos(bl) - wpos(links[0]))
sg = max(np.linalg.norm(wpos(links[i]) - wpos(links[i-1])) for i in range(1, len(links)))
sn2w = np.linalg.norm(wpos(links[-1]) - wpos(w.GetPrim()))

print(f"\ndrone↔seg_0: {d2s0:.3f}m  max_D6_gap: {sg:.3f}m  seg_11↔weight: {sn2w:.3f}m")
ok = d2s0 < 0.2 and sg < 0.1 and sn2w < 0.1
print(f"{'PASS' if ok else 'FAIL'}")
if d2s0 > 0.2: print("  → drone↔seg_0 FixedJoint BROKEN!")
if sg > 0.1: print("  → D6 joints BROKEN!")
if sn2w > 0.1: print("  → seg_11↔weight FixedJoint BROKEN!")

out_dir = os.path.join(os.path.dirname(__file__), "_outputs")
os.makedirs(out_dir, exist_ok=True)
import imageio
imageio.mimsave(os.path.join(out_dir, "test_stage4_drone_rope.mp4"), np.stack(frames), fps=30, codec="libx264")
print(f"Video saved: {out_dir}/test_stage4_drone_rope.mp4")
env.close()
