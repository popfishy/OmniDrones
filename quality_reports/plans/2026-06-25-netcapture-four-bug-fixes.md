# NetCapture Four Bug Fixes — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fix four independent bugs that together prevent the NetCapture multi-drone rope-net RL environment from running. Bugs span RL logic, PhysX physics, joint configuration, and visual prim handling.

**Architecture:** The NetCapture environment (IsaacEnv) spawns 4 DifferentialUAV drones connected via rope chains to a 3×3 net grid. Drones are individual articulations; ropes and net nodes are standalone RigidBodies connected by D6 joints; FixedJoints connect rope endpoints to drones and net corners.

**Tech Stack:** Isaac Sim 4.1.0, PhysX 5, USD, PyTorch, TorchRL

**Branch:** `net_capture`

**Status:** All fixes applied, pending verification.

---

## Bug Inventory

| # | File | Severity | Symptom | Root Cause |
|---|------|----------|---------|------------|
| 1 | `net_capture.py` | CRITICAL | Video frozen on frame 0 | `reset_thres=2.0` < initial net→target distance (2.16–3.5 m) |
| 2 | `net_capture.py` | WARNING | PhysX warning on every `get_world_poses()` | Target/arrow prims have `RigidBodyAPI` but no mass/collision |
| 3 | `utils.py` | CRITICAL | FixedJoint 16.5 cm offset → NaN explosion | `z_drone` formula missing `*0.75` overlap factor and half-capsule offset |
| 4 | `scene.py` | CRITICAL | Rope collapses to short pillars at net corners | D6 joints between rope segments missing `transX/Y/Z` and `rotX` locks |

---

### Task 1: Fix Frame-0 Suicide Loop (`reset_thres`)

**Files:**
- Modify: `omni_drones/envs/net_capture/net_capture.py:151-155`

**Root cause analysis:**

The net is at z ≈ 2.34 (group z=3.0, rope vertical length ≈ 0.66 m downward). Target spawns at z ∈ [4.5, 5.5]. Minimum initial distance = 4.5 − 2.34 = 2.16 m, maximum ≈ 3.5 m. `reset_thres` defaults to 2.0 from config, so EVERY episode terminates on frame 0. The RL `auto_reset` loop resets endlessly → video appears completely frozen.

**Fix:** Override `reset_thres` to guarantee it exceeds the maximum possible initial net→target distance.

**Step 1: Apply the fix**

In `NetCapture.__init__()`, after `self.alpha = 0.8` (line 151), add:

```python
# Ensure reset_thres > initial net→target distance so the episode
# doesn't terminate on frame 0.  Net is at z≈2.34; target spawns at
# z ∈ [4.5, 5.5] → initial dist ≥ 2.16 m.
self.reset_thres = max(self.reset_thres, 10.0)
```

**Step 2: Verify**

```bash
python train.py algo=mappo headless=true task=NetCapture/NetCapture \
  total_frames=1000 wandb.mode=offline
```

Expected: Episodes no longer terminate on frame 0. Video shows drones + net visible for multiple frames.

**Step 3: Commit**

```bash
git add omni_drones/envs/net_capture/net_capture.py
git commit -m "fix: prevent frame-0 termination by increasing reset_thres to 10.0

Net is at z≈2.34, target spawns at z∈[4.5,5.5] → min dist 2.16m > old
reset_thres 2.0. Every episode terminated immediately, causing frozen video."
```

---

### Task 2: Fix PhysX Warnings for Visual-Only Prims

**Files:**
- Modify: `omni_drones/envs/net_capture/net_capture.py:38,42,116-127,174-201,341-349`

**Root cause analysis:**

The `target` sphere and `target_heading` arrow capsule are visual-only prims (no physics simulation needed). They were incorrectly configured as `RigidPrimView` with `UsdPhysics.RigidBodyAPI` applied but no mass or collision geometry specified. PhysX ignores such malformed rigid bodies and emits a warning on every `get_world_poses()` call. Changing to `XFormPrimView` gives pose-setting without physics involvement.

**Fix:** Replace `RigidPrimView` with `XFormPrimView` for target and heading arrow; strip all `UsdPhysics` API calls from their prim creation; change `set_world_poses` kwargs from `env_indices` to `indices` (XFormPrimView API convention).

**Step 1: Add XFormPrimView import**

At the top of `net_capture.py` (after the torchrl imports, line 38):

```python
from omni.isaac.core.prims import XFormPrimView
```

**Step 2: Remove unused imports**

Remove the now-unused `RigidPrimView` from the `omni_drones.views` import and the `kit_utils` import:

```python
# Remove: import omni_drones.utils.kit as kit_utils
# Remove: RigidPrimView from omni_drones.views import line
```

**Step 3: Switch target views to XFormPrimView**

In `__init__()` (lines 116-127):

```python
self.target = XFormPrimView(
    "/World/envs/.*/target",
    reset_xform_properties=True,
)
self.target.initialize()

self.target_heading_view = XFormPrimView(
    "/World/envs/.*/target_heading",
    reset_xform_properties=True,
)
self.target_heading_view.initialize()
```

**Step 4: Strip UsdPhysics from target/arrow prims**

In `_design_scene()`, remove all `UsdPhysics.RigidBodyAPI`, `UsdPhysics.CollisionAPI`, `kit_utils.set_collision_properties`, and `kit_utils.set_rigid_body_properties` calls. Keep the bare `create_prim` for the sphere and `UsdGeom.Capsule.Define` for the arrow.

**Step 5: Fix set_world_poses kwargs**

In `_reset_idx()` (lines 341-349), change `env_indices=` to `indices=`:

```python
self.target.set_world_poses(positions=world_pos, indices=env_ids)
self.target_heading_view.set_world_poses(
    positions=arrow_world_pos,
    orientations=heading_quat,
    indices=env_ids,
)
```

**Step 6: Verify**

Run training and confirm no PhysX warnings about target/arrow prims.

**Step 7: Commit**

```bash
git add omni_drones/envs/net_capture/net_capture.py
git commit -m "fix: switch target/arrow to XFormPrimView to eliminate PhysX warnings

Visual-only prims had RigidBodyAPI without mass/collision, causing PhysX
to warn on every get_world_poses(). XFormPrimView handles pose updates
without requiring physics body configuration."
```

---

### Task 3: Fix Rope FixedJoint Anchor Misalignment (`z_drone`)

**Files:**
- Modify: `omni_drones/envs/net_capture/utils.py:140-145`

**Root cause analysis (geometric trace):**

The `create_rope()` function creates `N` capsule segments along local +X. The rope xform has `RotateXYZ(0, 90, 0)`, rotating local +X → world −Z. Each segment `i` is at local position `(i * 0.75 * link_length, 0, 0)` (25% overlap between adjacent capsules). A FixedJoint connects `links[0]` to the drone base_link and `links[-1]` to the net corner — both anchor at the prim centers (no localPos offset).

With `rope_links=12, link_length=0.06`:
- Segment center spacing = `0.75 * 0.06 = 0.045` m
- `links[-1]` center at local x = `11 * 0.045 = 0.495`
- After xform rotation: world z (group-relative) = `z_drone − 0.495`
- Net corner at world z (group-relative) = 0

| Formula | `z_drone` | `links[−1]` center Z | Offset |
|---------|-----------|---------------------|--------|
| `(N−1) × link_length` (broken) | 0.660 | +0.165 | **0.165 m** ✗ |
| `(N−1) × link_length × 0.75 + link_length/2` (fix) | 0.525 | +0.030 | 0.030 m ✓ |

The 16.5 cm offset causes PhysX to apply extreme forces through the FixedJoint, tearing the rope apart and generating NaN velocities.

**Fix:** Correct the `z_drone` formula to account for both the 25% segment overlap and the half-capsule offset from the last segment center to its bottom face.

**Step 1: Apply the fix**

In `utils.py`, `spawn()` method (line 144), replace:

```python
z_drone = (self.rope_links - 1) * self.rope_link_length
```

With:

```python
z_drone = (self.rope_links - 1) * self.rope_link_length * 0.75 + (self.rope_link_length / 2.0)
```

And update the comment block to accurately describe the geometry:

```python
# Rope chain effective length:
#   Each segment i is at local x = i * 0.75 * link_length
#   (25% overlap between adjacent capsules).
#   N-1 gaps between N segment centers + half-capsule to reach
#   the FixedJoint anchor at the net corner surface.
#   After xform rotation (0, 90, 0): local +X → world -Z (downward).
```

**Step 2: Verify**

Run training. Expected: no NaN in `hasnan` check, no rope tearing at initialization. Drones and net should remain connected through the rope chains.

**Step 3: Commit**

```bash
git add omni_drones/envs/net_capture/utils.py
git commit -m "fix: correct z_drone formula for rope-net FixedJoint anchor alignment

The removed *0.75 factor caused a 16.5 cm offset between the last rope
segment center and the net corner anchor, triggering FixedJoint explosion
and NaN velocities. Restored 0.75 overlap factor and added half-capsule
offset for surface-level alignment."
```

---

### Task 4: Lock Missing DOFs on Rope D6 Joints

**Files:**
- Modify: `omni_drones/utils/scene.py:151-152`

**Root cause analysis:**

The D6 joints between adjacent rope segments are configured with:
- `localPos0` / `localPos1` — anchor positions ✓
- `rotY` / `rotZ` limits (±110°) and spring drives (stiffness=1.0, damping=10.0) ✓
- **Missing:** `transX`, `transY`, `transZ`, `rotX` locks ✗

In PhysX USD, an unconfigured D6 DOF defaults to FREE. Without translational locks:
- Each rope segment can independently translate in X, Y, Z
- Under gravity, all 12 segments collapse to the net corner
- The rope appears as "short black pillars" at the net corners

The net's D6 joints call `_lock_d6_trans_and_rotx()` (defined at `scene.py:248-256`) which locks transX/Y/Z and rotX by setting `LimitAPI.low > high` (PhysX lock convention). The rope's D6 joints were migrated from a custom joint-creation path (commented-out code at lines 109-146) to `script_utils.createJoint` but the lock call was accidentally dropped during migration.

**Fix:** Add `_lock_d6_trans_and_rotx(joint)` call after joint creation.

**Step 1: Apply the fix**

In `scene.py`, `create_rope()` function, after the `localPos1` attribute set (line 151), add:

```python
# Lock transX/Y/Z (keep segments chained) and rotX (prevent twist)
_lock_d6_trans_and_rotx(joint)
# rotY/rotZ: free to bend with spring drives for rope-like dynamics
```

Resulting code block (lines 147-161):

```python
joint: Usd.Prim = script_utils.createJoint(
    stage, "D6", links[-1], capsuleGeom.GetPrim()
)
joint.GetAttribute("physics:localPos0").Set((joint_offset, 0.0, 0.0))
joint.GetAttribute("physics:localPos1").Set((-joint_offset, 0.0, 0.0))
# Lock transX/Y/Z (keep segments chained) and rotX (prevent twist)
_lock_d6_trans_and_rotx(joint)
# rotY/rotZ: free to bend with spring drives for rope-like dynamics
joint.GetAttribute("limit:rotY:physics:low").Set(-110)
joint.GetAttribute("limit:rotY:physics:high").Set(110)
joint.GetAttribute("limit:rotZ:physics:low").Set(-110)
joint.GetAttribute("limit:rotZ:physics:high").Set(110)
UsdPhysics.DriveAPI.Apply(joint, "rotY")
UsdPhysics.DriveAPI.Apply(joint, "rotZ")
joint.GetAttribute("drive:rotY:physics:damping").Set(rope_damping)
joint.GetAttribute("drive:rotY:physics:stiffness").Set(rope_stiffness)
joint.GetAttribute("drive:rotZ:physics:damping").Set(rope_damping)
joint.GetAttribute("drive:rotZ:physics:stiffness").Set(rope_stiffness)
```

**Step 2: Verify**

Run training. Expected: rope segments remain chained in a continuous flexible chain from drone to net corner. No segment collapse. D6 joints bend at rotY/rotZ to form smooth curves when drones fly.

**Step 3: Commit**

```bash
git add omni_drones/utils/scene.py
git commit -m "fix: add missing _lock_d6_trans_and_rotx to rope D6 joints

Rope D6 joints had unlocked transX/Y/Z and rotX DOFs, causing all 12
segments to freely collapse under gravity instead of forming a chained
rope. The net's D6 joints already had these locks via _configure_edge_joint;
the rope's createJoint migration from the commented-out path accidentally
dropped them."
```

---

## Verification

### Integration test

```bash
python train.py algo=mappo headless=true task=NetCapture/NetCapture \
  total_frames=1000 wandb.mode=offline
```

**Acceptance criteria:**

| Criterion | Before | After |
|-----------|--------|-------|
| Episodes run > 0 frames | ✗ (frame-0 suicide) | ✓ (10+ frames) |
| PhysX warnings about target/arrow | ✗ (per-frame warning spam) | ✓ (silent) |
| Rope chains intact at spawn | ✗ (collapse / NaN) | ✓ (flexible chains) |
| Drones connected to net via ropes | ✗ (disconnected) | ✓ (connected) |
| No NaN in drone states | ✗ (triggered by joint forces) | ✓ (clean) |

### Video inspection

Run with `headless=false` and inspect:
1. Frame 0: 4 drones at z ≈ 3.53, net at z ≈ 3.0, 4 rope chains visibly connecting drone corners to net corners
2. Frame 1-N: Drones begin moving, ropes flex but remain attached, net follows drone movement
3. No physics explosion, no bodies teleporting, no disconnected components

---

## Related Changes (same branch, previous sessions)

These changes from prior debugging sessions are part of the same branch and should be committed together:

- `omni_drones/views/__init__.py`: Custom `RigidPrimView.set_world_poses()` with GPU/CPU fallback for when `_physics_view` is None (Isaac Sim timeline STOP clears it)
- `omni_drones/utils/scene.py:303`: Added `AddOrientOp()` to net node spheres (`reset_xform_properties` support)
- `utils.py:209-227`: Changed `reset_xform_properties=False` → `True` for net_nodes_view, net_edges_view, rope_segs_view
- `utils.py:30`: Changed import from Isaac Sim's `RigidPrimView` to custom `omni_drones.views.RigidPrimView` (fallback support)
