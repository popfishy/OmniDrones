# MIT License
#
# Copyright (c) 2023 Botian Xu, Tsinghua University
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.


from typing import Sequence, Union, Optional

import carb
import omni.isaac.core.utils.prims as prim_utils
import omni.isaac.core.utils.stage as stage_utils
import omni.physx.scripts.utils as script_utils
import torch

from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation

import omni_drones.utils.kit as kit_utils


def design_scene(
    ground_restitution: float = 0.8,
    ground_collision: bool = True,
):
    kit_utils.create_ground_plane(
        "/World/defaultGroundPlane",
        static_friction=0.5,
        dynamic_friction=0.5,
        restitution=ground_restitution,
        collision=ground_collision,
        improve_patch_friction=True,
    )
    prim_utils.create_prim(
        "/World/Light/GreySphere",
        "SphereLight",
        translation=(4.5, 3.5, 10.0),
    )
    # Lights-2
    prim_utils.create_prim(
        "/World/Light/WhiteSphere",
        "SphereLight",
        translation=(-4.5, 3.5, 10.0),
    )


def create_rope(
    xform_path: str = "/World/rope",
    translation=(0, 0, 0),
    from_prim: Union[str, Usd.Prim] = None,
    to_prim: Union[str, Usd.Prim] = None,
    num_links: int = 24,
    link_length: float = 0.06,
    link_radius: float = 0.02,
    from_local_pos: Sequence[float] = (0.0, 0.0, 0.0),
    to_local_pos: Sequence[float] = (0.0, 0.0, 0.0),
    rope_damping: float = 10.0,
    rope_stiffness: float = 1.0,
    color=(0.4, 0.2, 0.1),
    enable_collision: bool = False,
    exclude_from_articulation: bool = True,
    joint_name_prefix: Optional[str] = None,
    link_mass: float = 0.01,
):
    if isinstance(from_prim, str):
        from_prim = prim_utils.get_prim_at_path(from_prim)
    if isinstance(to_prim, str):
        to_prim = prim_utils.get_prim_at_path(to_prim)
    if isinstance(translation, torch.Tensor):
        translation = translation.tolist()

    stage = stage_utils.get_current_stage()
    ropeXform = UsdGeom.Xform.Define(stage, xform_path)
    ropeXform.AddTranslateOp().Set(Gf.Vec3f(*translation))
    ropeXform.AddRotateXYZOp().Set(Gf.Vec3f(0, 90, 0))
    joint_offset = link_length / 2 - link_length / 8
    endpoint_offset = link_length / 4 + link_radius

    links = []
    if joint_name_prefix is not None:
        UsdGeom.Scope.Define(stage, f"{xform_path}/joints")
    for i in range(num_links):
        link_path = f"{xform_path}/seg_{i}"
        location = (i * (link_length - link_length / 4), 0, 0)

        capsuleGeom = UsdGeom.Capsule.Define(stage, link_path)
        capsuleGeom.CreateHeightAttr(link_length / 2)
        capsuleGeom.CreateRadiusAttr(link_radius)
        capsuleGeom.CreateAxisAttr("X")
        capsuleGeom.AddTranslateOp().Set(location)
        capsuleGeom.AddOrientOp().Set(Gf.Quatf(1.0))
        capsuleGeom.AddScaleOp().Set(Gf.Vec3f(1.0, 1.0, 1.0))
        capsuleGeom.CreateDisplayColorAttr().Set([color])

        UsdPhysics.RigidBodyAPI.Apply(capsuleGeom.GetPrim())
        massAPI = UsdPhysics.MassAPI.Apply(capsuleGeom.GetPrim())
        massAPI.CreateMassAttr().Set(link_mass)

        UsdPhysics.CollisionAPI.Apply(capsuleGeom.GetPrim())
        physxCollisionAPI = PhysxSchema.PhysxCollisionAPI.Apply(capsuleGeom.GetPrim())
        # physxCollisionAPI.CreateRestOffsetAttr().Set(0.0)
        # physxCollisionAPI.CreateContactOffsetAttr().Set(0.02)
        capsuleGeom.GetPrim().GetAttribute("physics:collisionEnabled").Set(
            enable_collision
        )

        if len(links) > 0:
            # jointPath = f"{link_path}/joint_{i}"
            # joint = UsdPhysics.Joint.Define(stage, jointPath)
            # joint.CreateBody0Rel().SetTargets([links[-1].GetPath()])
            # joint.CreateBody1Rel().SetTargets([link_path])

            # joint.CreateLocalPos0Attr().Set(Gf.Vec3f(joint_offset, 0, 0))
            # joint.CreateLocalRot0Attr().Set(Gf.Quatf(1.0))
            # joint.CreateLocalPos1Attr().Set(Gf.Vec3f(-joint_offset, 0, 0))
            # joint.CreateLocalRot1Attr().Set(Gf.Quatf(1.0))

            # # locked DOF (lock - low is greater than high)
            # d6Prim = joint.GetPrim()
            # limitAPI = UsdPhysics.LimitAPI.Apply(d6Prim, "transX")
            # limitAPI.CreateLowAttr(1.0)
            # limitAPI.CreateHighAttr(-1.0)
            # limitAPI = UsdPhysics.LimitAPI.Apply(d6Prim, "transY")
            # limitAPI.CreateLowAttr(1.0)
            # limitAPI.CreateHighAttr(-1.0)
            # limitAPI = UsdPhysics.LimitAPI.Apply(d6Prim, "transZ")
            # limitAPI.CreateLowAttr(1.0)
            # limitAPI.CreateHighAttr(-1.0)
            # limitAPI = UsdPhysics.LimitAPI.Apply(d6Prim, "rotX")
            # limitAPI.CreateLowAttr(1.0)
            # limitAPI.CreateHighAttr(-1.0)

            # # Moving DOF:
            # dofs = ["rotY", "rotZ"]
            # for d in dofs:
            #     limitAPI = UsdPhysics.LimitAPI.Apply(d6Prim, d)
            #     limitAPI.CreateLowAttr(-110)
            #     limitAPI.CreateHighAttr(110)

            #     # joint drives for rope dynamics:
            #     driveAPI = UsdPhysics.DriveAPI.Apply(d6Prim, d)
            #     driveAPI.CreateTypeAttr("force")
            #     driveAPI.CreateDampingAttr(rope_damping)
            #     driveAPI.CreateStiffnessAttr(rope_stiffness)
            if joint_name_prefix is None:
                joint: Usd.Prim = script_utils.createJoint(
                    stage, "D6", links[-1], capsuleGeom.GetPrim()
                )
            else:
                joint = _create_d6_joint(
                    stage,
                    f"{xform_path}/joints/{joint_name_prefix}_segment_{i - 1:02d}_{i:02d}",
                    links[-1],
                    capsuleGeom.GetPrim(),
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

        links.append(capsuleGeom.GetPrim())

    if from_prim is not None:
        # Point attachment between the net corner and rope bottom. Locking all
        # rotations would force the capsule orientation to match the spherical
        # net node and over-constrain the first/last rope joint.
        if joint_name_prefix is None:
            joint: Usd.Prim = script_utils.createJoint(
                stage, "D6", from_prim, links[-1]
            )
        else:
            joint = _create_d6_joint(
                stage,
                f"{xform_path}/joints/{joint_name_prefix}_anchor",
                from_prim,
                links[-1],
            )
        joint.GetAttribute("physics:excludeFromArticulation").Set(exclude_from_articulation)
        joint.GetAttribute("physics:localPos0").Set(Gf.Vec3f(*from_local_pos))
        joint.GetAttribute("physics:localPos1").Set(
            Gf.Vec3f(endpoint_offset, 0.0, 0.0)
        )
        # Lock translation and twist, while allowing rope-like bending.
        _lock_d6_trans_and_rotx(joint)
        for dof in ("rotY", "rotZ"):
            joint.GetAttribute(f"limit:{dof}:physics:low").Set(-110.0)
            joint.GetAttribute(f"limit:{dof}:physics:high").Set(110.0)
            UsdPhysics.DriveAPI.Apply(joint, dof)
            joint.GetAttribute(f"drive:{dof}:physics:damping").Set(rope_damping)
            joint.GetAttribute(f"drive:{dof}:physics:stiffness").Set(rope_stiffness)

    if to_prim is not None:
        # Point attachment between the drone and rope top. Preserve the
        # automatically computed joint rotations so the vertical capsule is not
        # forced to share the drone body's orientation.
        if joint_name_prefix is None:
            joint = script_utils.createJoint(stage, "D6", to_prim, links[0])
        else:
            joint = _create_d6_joint(
                stage,
                f"{xform_path}/joints/{joint_name_prefix}_drone",
                to_prim,
                links[0],
            )
        joint.GetAttribute("physics:excludeFromArticulation").Set(exclude_from_articulation)
        joint.GetAttribute("physics:localPos0").Set(Gf.Vec3f(*to_local_pos))
        joint.GetAttribute("physics:localPos1").Set(
            Gf.Vec3f(-endpoint_offset, 0.0, 0.0)
        )
        _lock_d6_trans_and_rotx(joint)
        for dof in ("rotY", "rotZ"):
            joint.GetAttribute(f"limit:{dof}:physics:low").Set(-110.0)
            joint.GetAttribute(f"limit:{dof}:physics:high").Set(110.0)
            UsdPhysics.DriveAPI.Apply(joint, dof)
            joint.GetAttribute(f"drive:{dof}:physics:damping").Set(rope_damping)
            joint.GetAttribute(f"drive:{dof}:physics:stiffness").Set(rope_stiffness)

    return links


def _create_d6_joint(
    stage: Usd.Stage,
    joint_path: str,
    body0: Usd.Prim,
    body1: Usd.Prim,
) -> Usd.Prim:
    """Create a D6 joint with a deterministic, articulation-unique name.

    ``omni.physx.scripts.utils.createJoint`` always uses the leaf name
    ``D6Joint``.  A rope contains many of those joints, which makes the GPU
    articulation metatype expose duplicate joint and DOF names.  This helper
    preserves the utility's relative-frame calculation while letting callers
    supply stable names.
    """
    joint = UsdPhysics.Joint.Define(stage, joint_path)
    prim = joint.GetPrim()
    for limit_name in ("transX", "transY", "transZ", "rotX", "rotY", "rotZ"):
        limit = UsdPhysics.LimitAPI.Apply(prim, limit_name)
        limit.CreateLowAttr(1.0)
        limit.CreateHighAttr(-1.0)

    xform_cache = UsdGeom.XformCache()
    body0_pose = xform_cache.GetLocalToWorldTransform(body0)
    body1_pose = xform_cache.GetLocalToWorldTransform(body1)
    relative_pose = (body1_pose * body0_pose.GetInverse()).RemoveScaleShear()

    joint.CreateBody0Rel().SetTargets([body0.GetPath()])
    joint.CreateBody1Rel().SetTargets([body1.GetPath()])
    joint.CreateLocalPos0Attr().Set(
        Gf.Vec3f(relative_pose.ExtractTranslation())
    )
    joint.CreateLocalRot0Attr().Set(
        Gf.Quatf(relative_pose.ExtractRotationQuat())
    )
    joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0))
    joint.CreateLocalRot1Attr().Set(Gf.Quatf(1.0))
    joint.CreateBreakForceAttr().Set(3.402823466e38)
    joint.CreateBreakTorqueAttr().Set(3.402823466e38)
    return prim


def create_bar(
    prim_path: str,
    length: float,
    translation=(0, 0, 0),
    from_prim: str = None,
    to_prim: str = None,
    mass: float = 0.02,
    enable_collision=False,
    color=(0.4, 0.4, 0.2),
):
    if isinstance(from_prim, str):
        from_prim = prim_utils.get_prim_at_path(from_prim)
    if isinstance(to_prim, str):
        to_prim = prim_utils.get_prim_at_path(to_prim)
    if isinstance(translation, torch.Tensor):
        translation = translation.tolist()

    stage = stage_utils.get_current_stage()

    capsuleGeom = UsdGeom.Capsule.Define(stage, f"{prim_path}/Capsule")
    capsuleGeom.CreateHeightAttr(length)
    capsuleGeom.CreateRadiusAttr(0.012)
    capsuleGeom.CreateAxisAttr("Z")
    capsuleGeom.AddTranslateOp().Set(Gf.Vec3f(*translation))
    capsuleGeom.AddOrientOp().Set(Gf.Quatf(1.0))
    capsuleGeom.AddScaleOp().Set(Gf.Vec3f(1.0, 1.0, 1.0))
    capsuleGeom.CreateDisplayColorAttr().Set([color])

    UsdPhysics.RigidBodyAPI.Apply(capsuleGeom.GetPrim())
    massAPI = UsdPhysics.MassAPI.Apply(capsuleGeom.GetPrim())
    massAPI.CreateMassAttr().Set(mass)

    UsdPhysics.CollisionAPI.Apply(capsuleGeom.GetPrim())
    prim: Usd.Prim = capsuleGeom.GetPrim()
    prim.GetAttribute("physics:collisionEnabled").Set(enable_collision)

    if from_prim is not None:
        sphere = prim_utils.create_prim(
            f"{prim_path}/Sphere",
            "Sphere",
            translation=(0, 0, -length),
            attributes={"radius": 0.02},
        )
        UsdPhysics.RigidBodyAPI.Apply(sphere)
        UsdPhysics.CollisionAPI.Apply(sphere)
        sphere.GetAttribute("physics:collisionEnabled").Set(False)

        script_utils.createJoint(stage, "Fixed", from_prim, sphere)
        joint: Usd.Prim = script_utils.createJoint(stage, "D6", prim, sphere)
        joint.GetAttribute("limit:rotX:physics:low").Set(-120)
        joint.GetAttribute("limit:rotX:physics:high").Set(120)
        joint.GetAttribute("limit:rotY:physics:low").Set(-120)
        joint.GetAttribute("limit:rotY:physics:high").Set(120)
        UsdPhysics.DriveAPI.Apply(joint, "rotX")
        UsdPhysics.DriveAPI.Apply(joint, "rotY")
        joint.GetAttribute("drive:rotX:physics:damping").Set(0.0002)
        joint.GetAttribute("drive:rotY:physics:damping").Set(0.0002)

    if to_prim is not None:
        joint: Usd.Prim = script_utils.createJoint(stage, "D6", prim, to_prim)
        joint.GetAttribute("limit:rotX:physics:low").Set(-120)
        joint.GetAttribute("limit:rotX:physics:high").Set(120)
        joint.GetAttribute("limit:rotY:physics:low").Set(-120)
        joint.GetAttribute("limit:rotY:physics:high").Set(120)
        UsdPhysics.DriveAPI.Apply(joint, "rotX")
        UsdPhysics.DriveAPI.Apply(joint, "rotY")
        joint.GetAttribute("drive:rotX:physics:damping").Set(0.0002)
        joint.GetAttribute("drive:rotY:physics:damping").Set(0.0002)

    return prim


def _lock_d6_trans_and_rotx(joint: Usd.Prim):
    """Lock transX/Y/Z and rotX on a D6 joint (low > high = locked in PhysX).

    Call this ONCE per D6 joint before setting the desired rotY/rotZ limits/drives.
    """
    for dof in ("transX", "transY", "transZ", "rotX"):
        limit_api = UsdPhysics.LimitAPI.Apply(joint, dof)
        limit_api.CreateLowAttr(1.0)
        limit_api.CreateHighAttr(-1.0)


def create_net(
    xform_path: str = "/World/net",
    rows: int = 5,
    cols: int = 5,
    spacing: float = 0.5,
    node_radius: float = 0.02,
    node_mass: float = 0.01,
    corner_mass: float = 0.02,
    edge_damping: float = 10.0,
    edge_stiffness: float = 1.0,
    color: tuple = (0.3, 0.3, 0.3),
    enable_collision: bool = True,
) -> dict:
    """Create a 2D net grid of sphere nodes connected by Capsule+D6 joint edges.

    Capsule edges are placed between adjacent nodes with D6 joints anchored
    at the node centres and capsule end-faces — no gap, no overlap trick.

    Returns:
        dict with keys ``nodes`` (list of lists of Usd.Prim),
        ``edges_h``, ``edges_v``.
    """
    stage = stage_utils.get_current_stage()
    net_xform = UsdGeom.Xform.Define(stage, xform_path)
    net_xform.AddTranslateOp().Set(Gf.Vec3f(0, 0, 0))

    # Centre the net around origin in XY
    x_offset = -(cols - 1) * spacing / 2.0
    y_offset = (rows - 1) * spacing / 2.0

    # ---- 1.  Create nodes ----
    node_prims: list = []
    for r in range(rows):
        row_prims: list = []
        for c in range(cols):
            node_path = f"{xform_path}/node_{r}_{c}"
            pos_x = x_offset + c * spacing
            pos_y = y_offset - r * spacing

            sphere = UsdGeom.Sphere.Define(stage, node_path)
            sphere.CreateRadiusAttr(node_radius)
            sphere.AddTranslateOp().Set(Gf.Vec3f(pos_x, pos_y, 0))
            sphere.AddOrientOp().Set(Gf.Quatf(1.0))
            sphere.CreateDisplayColorAttr().Set([color])

            script_utils.setRigidBody(sphere.GetPrim(), "convexHull", False)

            is_corner = (r == 0 or r == rows - 1) and (c == 0 or c == cols - 1)
            mass_val = corner_mass if is_corner else node_mass
            mass_api = UsdPhysics.MassAPI.Apply(sphere.GetPrim())
            mass_api.CreateMassAttr().Set(mass_val)

            sphere.GetPrim().GetAttribute("physics:collisionEnabled").Set(enable_collision)
            row_prims.append(sphere.GetPrim())
        node_prims.append(row_prims)

    link_radius = 0.015
    half_len = spacing / 2.0  # capsule half-length

    # Helper: apply rotY/Z drive + lock other DOFs on a D6 joint.
    def _configure_edge_joint(joint: Usd.Prim):
        _lock_d6_trans_and_rotx(joint)
        joint.GetAttribute("limit:rotY:physics:low").Set(-110)
        joint.GetAttribute("limit:rotY:physics:high").Set(110)
        joint.GetAttribute("limit:rotZ:physics:low").Set(-110)
        joint.GetAttribute("limit:rotZ:physics:high").Set(110)
        UsdPhysics.DriveAPI.Apply(joint, "rotY")
        UsdPhysics.DriveAPI.Apply(joint, "rotZ")
        joint.GetAttribute("drive:rotY:physics:damping").Set(edge_damping)
        joint.GetAttribute("drive:rotY:physics:stiffness").Set(edge_stiffness)
        joint.GetAttribute("drive:rotZ:physics:damping").Set(edge_damping)
        joint.GetAttribute("drive:rotZ:physics:stiffness").Set(edge_stiffness)

    # ---- 2.  Horizontal edges  ----
    edges_h: list = []
    for r in range(rows):
        for c in range(cols - 1):
            edge_path = f"{xform_path}/edge_h_{r}_{c}"
            a = node_prims[r][c]       # left node
            b = node_prims[r][c + 1]   # right node

            # Xform at midpoint — capsules are oriented along X by default
            edge_xform = UsdGeom.Xform.Define(stage, edge_path)
            edge_xform.AddTranslateOp().Set(
                Gf.Vec3f(x_offset + c * spacing + half_len,
                         y_offset - r * spacing, 0))

            capsule = UsdGeom.Capsule.Define(stage, f"{edge_path}/capsule")
            capsule.CreateHeightAttr(spacing)
            capsule.CreateRadiusAttr(link_radius)
            capsule.CreateAxisAttr("X")               # capsule along X
            capsule.CreateDisplayColorAttr().Set([color])

            UsdPhysics.RigidBodyAPI.Apply(capsule.GetPrim())
            UsdPhysics.MassAPI.Apply(capsule.GetPrim()).CreateMassAttr().Set(0.005)
            UsdPhysics.CollisionAPI.Apply(capsule.GetPrim())
            capsule.GetPrim().GetAttribute("physics:collisionEnabled").Set(False)

            # Joint left  node (a) → capsule: anchor at node centre & capsule -X end
            j_a: Usd.Prim = script_utils.createJoint(stage, "D6", a, capsule.GetPrim())
            j_a.GetAttribute("physics:localPos0").Set((0.0, 0.0, 0.0))   # node centre
            j_a.GetAttribute("physics:localPos1").Set((-half_len, 0.0, 0.0))  # capsule -X end
            _configure_edge_joint(j_a)

            # Joint capsule → right node (b): anchor at capsule +X end & node centre
            j_b: Usd.Prim = script_utils.createJoint(stage, "D6", capsule.GetPrim(), b)
            j_b.GetAttribute("physics:localPos0").Set((half_len, 0.0, 0.0))    # capsule +X end
            j_b.GetAttribute("physics:localPos1").Set((0.0, 0.0, 0.0))          # node centre
            _configure_edge_joint(j_b)

            edges_h.append((capsule.GetPrim(), a, b))

    # ---- 3.  Vertical edges  ----
    edges_v: list = []
    for r in range(rows - 1):
        for c in range(cols):
            edge_path = f"{xform_path}/edge_v_{r}_{c}"
            a = node_prims[r][c]       # upper node
            b = node_prims[r + 1][c]   # lower node

            # Xform at midpoint, rotated 90° around Z so capsule-X = world-Y
            edge_xform = UsdGeom.Xform.Define(stage, edge_path)
            edge_xform.AddTranslateOp().Set(
                Gf.Vec3f(x_offset + c * spacing,
                         y_offset - r * spacing - half_len, 0))
            edge_xform.AddRotateXYZOp().Set(Gf.Vec3f(0, 0, 90))

            capsule = UsdGeom.Capsule.Define(stage, f"{edge_path}/capsule")
            capsule.CreateHeightAttr(spacing)
            capsule.CreateRadiusAttr(link_radius)
            capsule.CreateAxisAttr("X")               # capsule along X → world-Y after xform rotation
            capsule.CreateDisplayColorAttr().Set([color])

            UsdPhysics.RigidBodyAPI.Apply(capsule.GetPrim())
            UsdPhysics.MassAPI.Apply(capsule.GetPrim()).CreateMassAttr().Set(0.005)
            UsdPhysics.CollisionAPI.Apply(capsule.GetPrim())
            capsule.GetPrim().GetAttribute("physics:collisionEnabled").Set(False)

            # Joint upper node (a) → capsule:
            #   capsule local +X → world +Y → toward upper node
            j_a: Usd.Prim = script_utils.createJoint(stage, "D6", a, capsule.GetPrim())
            j_a.GetAttribute("physics:localPos0").Set((0.0, 0.0, 0.0))      # node centre
            j_a.GetAttribute("physics:localPos1").Set((half_len, 0.0, 0.0))  # capsule +X end
            _configure_edge_joint(j_a)

            # Joint capsule → lower node (b):
            #   capsule local -X → world -Y → toward lower node
            j_b: Usd.Prim = script_utils.createJoint(stage, "D6", capsule.GetPrim(), b)
            j_b.GetAttribute("physics:localPos0").Set((-half_len, 0.0, 0.0))  # capsule -X end
            j_b.GetAttribute("physics:localPos1").Set((0.0, 0.0, 0.0))         # node centre
            _configure_edge_joint(j_b)

            edges_v.append((capsule.GetPrim(), a, b))

    return {"nodes": node_prims, "edges_h": edges_h, "edges_v": edges_v}
