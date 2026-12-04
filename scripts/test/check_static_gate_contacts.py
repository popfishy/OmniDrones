"""Check the static gate using manually placed tray and sphere probes in PhysX."""

from pathlib import Path

from omni_drones import init_simulation_app


def check_contacts():
    import carb
    import omni.usd
    from omni.isaac.version import get_version
    from omni.physx import get_physx_interface, get_physx_scene_query_interface
    from pxr import UsdPhysics

    version = get_version()
    print(f"Isaac Sim {version[0]} ({version[-1]})", flush=True)
    gate_path = Path(__file__).resolve().parents[2] / "quality_reports/static_gate_preview.usda"
    context = omni.usd.get_context()
    if not context.open_stage(str(gate_path)):
        raise RuntimeError(f"Could not open {gate_path}")

    stage = context.get_stage()
    UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    physx = get_physx_interface()
    physx.start_simulation()
    try:
        physx.update_simulation(1.0 / 60.0, 0.0)
        physx.update_transformations(True, True, True, True)
        query = get_physx_scene_query_interface()
        # The package body is already beyond the gate in all fixtures.
        body_center = carb.Float3(0.9, 2.6, 3.0)
        identity = carb.Float4(0.0, 0.0, 0.0, 1.0)
        for name, tray_center_y, ball_center_y, expected in (
            ("all clear", 2.6, 2.6, set()),
            ("tray touches, body clear", 2.85, 2.6, {("tray", "/World/Post2")}),
            ("sphere touches, body clear", 2.6, 2.85, {("sphere", "/World/Post2")}),
            ("sphere touches opposite post", 2.6, -2.85, {("sphere", "/World/Post1")}),
        ):
            contacts = set()

            def report_for(probe):
                def report(hit):
                    contacts.add((probe, str(hit.rigid_body)))
                    return True

                return report

            query.overlap_box(
                carb.Float3(0.2, 0.2, 0.2), body_center, identity, report_for("body"), False
            )
            query.overlap_box(
                carb.Float3(0.5, 0.2, 0.05),
                carb.Float3(0.1, tray_center_y, 3.0),
                identity,
                report_for("tray"),
                False,
            )
            query.overlap_sphere(
                0.2, carb.Float3(0.0, ball_center_y, 3.25), report_for("sphere"), False
            )
            if contacts != expected:
                raise AssertionError(f"{name}: expected {sorted(expected)}, got {sorted(contacts)}")
            print(f"PASS {name}: {sorted(contacts)}", flush=True)

        # Both ends of each probe's straight translation are clear of the posts.
        # A contact midway through the translation must still register.
        direction = carb.Float3(1.0, 0.0, 0.0)
        tray_half_extent = carb.Float3(0.5, 0.2, 0.05)
        for label, y, expected in (
            ("clear middle", 2.6, None),
            ("right post between clear endpoints", 2.85, "/World/Post2"),
            ("left post between clear endpoints", -2.85, "/World/Post1"),
        ):
            def has_overlap(_):
                return False

            for x in (-2.0, 2.0):
                tray_end = carb.Float3(x, y, 3.0)
                sphere_end = carb.Float3(x, y, 3.25)
                if query.overlap_box(tray_half_extent, tray_end, identity, has_overlap, True):
                    raise AssertionError(f"{label}: tray endpoint {x} overlaps")
                if query.overlap_sphere(0.2, sphere_end, has_overlap, True):
                    raise AssertionError(f"{label}: sphere endpoint {x} overlaps")

            tray_hit = query.sweep_box_closest(
                tray_half_extent, carb.Float3(-2.0, y, 3.0), identity, direction, 4.0
            )
            sphere_hit = query.sweep_sphere_closest(
                0.2, carb.Float3(-2.0, y, 3.25), direction, 4.0
            )
            for probe, hit in (("tray", tray_hit), ("sphere", sphere_hit)):
                post = str(hit["rigidBody"]) if hit["hit"] else None
                if post != expected:
                    raise AssertionError(f"{label}, {probe}: expected {expected}, got {post}")
                if hit["hit"] and not 0.0 < hit["distance"] < 4.0:
                    raise AssertionError(f"{label}, {probe}: hit outside the open sweep interval")
                print(f"PASS sweep {label}, {probe}: {post}", flush=True)
    finally:
        physx.reset_simulation()


if __name__ == "__main__":
    app = init_simulation_app({"headless": True, "record_video": False})
    try:
        check_contacts()
    finally:
        app.close()
