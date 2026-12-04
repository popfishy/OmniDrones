"""Export a standalone static USD exhibit, with no vehicle or simulation logic."""

import argparse
import math
from pathlib import Path

FIELD_SIZE = 30.0
POST_Y = (-3.25, 3.25)
POST_RADIUS = 0.25
POST_HEIGHT = 6.0


def classify_example(start_x, end_x, y_bounds):
    """Classify a 2 m long rectangular exhibit swept along x inside post height."""
    half_length = 1.0
    lower, upper = y_bounds
    sweep_min = min(start_x, end_x) - half_length
    sweep_max = max(start_x, end_x) + half_length
    dx = max(sweep_min, -sweep_max, 0.0)
    for post_y in POST_Y:
        dy = max(lower - post_y, post_y - upper, 0.0)
        if math.hypot(dx, dy) <= POST_RADIUS:
            return "contact"
    if (
        start_x + half_length < -POST_RADIUS
        and end_x - half_length > POST_RADIUS
        and POST_Y[0] + POST_RADIUS < lower <= upper < POST_Y[1] - POST_RADIUS
    ):
        return "passed"
    return "incomplete"


def build_stage():
    """Create the preview stage without starting Kit or advancing physics."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(root.GetPrim())

    def box(name, center, size, color):
        geom = UsdGeom.Cube.Define(stage, f"/World/{name}")
        geom.CreateSizeAttr(1.0)
        geom.AddTranslateOp().Set(Gf.Vec3d(*center))
        geom.AddScaleOp().Set(Gf.Vec3f(*size))
        geom.CreateDisplayColorAttr([Gf.Vec3f(*color)])

    half = FIELD_SIZE / 2.0
    line_width = 0.06
    line_center = half - line_width / 2.0
    line_color = (0.94, 0.87, 0.30)
    box("Floor", (0, 0, -0.05), (FIELD_SIZE, FIELD_SIZE, 0.10), (0.23, 0.27, 0.32))
    for side, sign in (("Negative", -1), ("Positive", 1)):
        edge = sign * line_center
        box(f"X{side}Line", (edge, 0, 0.005), (line_width, FIELD_SIZE, 0.01), line_color)
        box(f"Y{side}Line", (0, edge, 0.005), (FIELD_SIZE - 2 * line_width, line_width, 0.01), line_color)

    for index, y in enumerate(POST_Y, start=1):
        post = UsdGeom.Cylinder.Define(stage, f"/World/Post{index}")
        post.CreateAxisAttr(UsdGeom.Tokens.z)
        post.CreateRadiusAttr(POST_RADIUS)
        post.CreateHeightAttr(POST_HEIGHT)
        post.AddTranslateOp().Set(Gf.Vec3d(0, y, POST_HEIGHT / 2.0))
        post.CreateDisplayColorAttr([Gf.Vec3f(0.25, 0.64, 0.87)])
        UsdPhysics.CollisionAPI.Apply(post.GetPrim())
    return stage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new .usda file to open in Isaac Sim")
    output = parser.parse_args().output
    if output.suffix != ".usda" or output.exists():
        parser.error("output must be a new .usda file")
    if not build_stage().GetRootLayer().Export(str(output)):
        parser.exit(1, f"Could not export {output}\n")
    print(output)


if __name__ == "__main__":
    main()
