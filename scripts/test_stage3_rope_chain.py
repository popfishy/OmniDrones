"""
Stage 3: Isolated 12-segment D6 rope chain hanging from anchor.
All prims in _design_scene() — BEFORE sim.reset().

Run: train && conda run -n sim python scripts/test_stage3_rope_chain.py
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
    "viewer": {"eye": [3., 3., 3.5], "lookat": [0., 0., 2.0], "resolution": [1280, 720]},
})
init_simulation_app(cfg)

import omni.usd
from pxr import UsdGeom, UsdPhysics, Gf, PhysxSchema, Sdf
import omni.physx.scripts.utils as script_utils
from omni_drones.envs.isaac_env import IsaacEnv
from omni_drones.utils.scene import _lock_d6_trans_and_rotx
from tensordict.tensordict import TensorDict
from torchrl.data import CompositeSpec, UnboundedContinuousTensorSpec

N, L, R = 12, 0.06, 0.02
j_off = L / 2 - L / 8
damp, stiff = 10.0, 1.0
anchor_z = 3.0


class Stage3Env(IsaacEnv):
    def __init__(self, cfg, headless):
        self.links = None
        self.anchor_prim = None
        self.weight_prim = None
        super().__init__(cfg, headless)

    def _design_scene(self):
        import omni_drones.utils.scene as scene_utils
        scene_utils.design_scene()

        stage = omni.usd.get_context().get_stage()
        m = "/World/envs/env_0"

        # Anchor sphere (no gravity)
        a = UsdGeom.Sphere.Define(stage, f"{m}/anchor")
        a.CreateRadiusAttr(0.12)
        a.AddTranslateOp().Set(Gf.Vec3f(0, 0, anchor_z))
        UsdPhysics.RigidBodyAPI.Apply(a.GetPrim())
        UsdPhysics.MassAPI.Apply(a.GetPrim()).CreateMassAttr().Set(100.0)
        a.GetPrim().CreateAttribute("physics:disableGravity", Sdf.ValueTypeNames.Bool, False).Set(True)

        # Rope xform
        rp = f"{m}/rope"
        rx = UsdGeom.Xform.Define(stage, rp)
        rx.AddTranslateOp().Set(Gf.Vec3f(0, 0, anchor_z))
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

        # Weight sphere
        w_z = anchor_z - (N - 1) * L * 0.75
        w = UsdGeom.Sphere.Define(stage, f"{m}/weight")
        w.CreateRadiusAttr(0.1)
        w.AddTranslateOp().Set(Gf.Vec3f(0, 0, w_z))
        UsdPhysics.RigidBodyAPI.Apply(w.GetPrim())
        UsdPhysics.MassAPI.Apply(w.GetPrim()).CreateMassAttr().Set(0.1)

        # End FixedJoints
        jt = script_utils.createJoint(stage, "Fixed", a.GetPrim(), links[0])
        jt.GetAttribute("physics:excludeFromArticulation").Set(True)
        jb = script_utils.createJoint(stage, "Fixed", links[-1], w.GetPrim())
        jb.GetAttribute("physics:excludeFromArticulation").Set(True)

        self.links = links
        self.anchor_prim = a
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


env = Stage3Env(cfg, headless=True)
links = env.links

xcache = UsdGeom.XformCache()
def wp(p): return np.array(xcache.GetLocalToWorldTransform(p).ExtractTranslation())

print("Stage 3: Isolated rope chain")
frames = []
for i in range(150):
    xcache.Clear()
    env.sim.step(render=True)
    frames.append(env.render(mode="rgb_array").copy())
    if i % 30 == 0:
        s0 = wp(links[0]); sn = wp(links[-1]); wpos = wp(env.weight_prim.GetPrim())
        print(f"  step {i:3d}: seg_0=({s0[0]:.2f},{s0[1]:.2f},{s0[2]:.2f})  "
              f"seg_11=({sn[0]:.2f},{sn[1]:.2f},{sn[2]:.2f})  w=({wpos[0]:.2f},{wpos[1]:.2f},{wpos[2]:.2f})")

xcache.Clear()
sg = max(np.linalg.norm(wp(links[i]) - wp(links[i-1])) for i in range(1, len(links)))
ag = np.linalg.norm(wp(links[0]) - wp(env.anchor_prim.GetPrim()))
wg = np.linalg.norm(wp(links[-1]) - wp(env.weight_prim.GetPrim()))

print(f"\nMax D6 gap: {sg:.3f}m  anchor↔seg_0: {ag:.3f}m  seg_11↔weight: {wg:.3f}m")
ok = sg < 0.1 and ag < 0.1 and wg < 0.1
print(f"{'PASS' if ok else 'FAIL'}")

out_dir = os.path.join(os.path.dirname(__file__), "_outputs")
os.makedirs(out_dir, exist_ok=True)
import imageio
imageio.mimsave(os.path.join(out_dir, "test_stage3_rope_chain.mp4"), np.stack(frames), fps=30, codec="libx264")
print(f"Video saved: {out_dir}/test_stage3_rope_chain.mp4")
env.close()
