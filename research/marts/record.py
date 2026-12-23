"""Record the running PhysX batch using Isaac's RTX camera, never a trace."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import traceback

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from research.marts.planner import Plan
from research.marts.reproduce import safe, save


def record(folder, case, mode):
    from omni.isaac.core.utils.extensions import enable_extension
    enable_extension('omni.replicator.isaac')
    import omni.replicator.core as rep
    from omni.isaac.core.utils.stage import get_current_stage
    from omni.isaac.core.utils.viewports import set_camera_view
    from pxr import Gf, UsdGeom, UsdLux
    from research.marts.simulation import CONTROL, Scene, run, summarize

    params = json.loads((folder / f'{case}.json').read_text())
    if params['violations']:
        raise ValueError('Rejected trajectory')
    route = Plan(np.load(folder / f'{case}.npy'), params['params'], 0.)
    output = folder / 'video'
    output.mkdir(exist_ok=True)
    movie = output / f'{case}-{mode}.mp4'
    if movie.exists() or shutil.disk_usage(folder).free < 30 * 1024**3:
        raise RuntimeError('Movie exists or insufficient disk space')
    masses = np.array([.2])
    scene = Scene(masses)
    stage = get_current_stage()
    UsdLux.DomeLight.Define(stage, '/World/sky').CreateIntensityAttr(1100.)
    offset = scene.offset[0]
    floor = UsdGeom.Cube.Define(stage, '/World/floor')
    floor.CreateSizeAttr(1.)
    floor.AddScaleOp().Set(Gf.Vec3f(60., 60., .01))
    floor.CreateDisplayColorAttr([(.19, .24, .29)])
    for marker in range(-3, 11):
        stripe = UsdGeom.Cube.Define(stage, f'/World/mark_{marker+3}')
        stripe.CreateSizeAttr(1.)
        stripe.AddTranslateOp().Set(Gf.Vec3d(*(offset + [marker, 0., .008])))
        stripe.AddScaleOp().Set(Gf.Vec3f(.028, 12., .005))
        stripe.CreateDisplayColorAttr([(.38, .48, .57)])
    strands = []
    for corner in range(4):
        root = f'/World/set_000/body_{corner}'
        sphere = UsdGeom.Sphere.Get(stage, root)
        sphere.CreateDisplayColorAttr([(.97, .34, .04) if corner == 3 else (.04, .29, .48)])
        if corner == 3:
            continue
        for rotor in range(4):
            disk = UsdGeom.Cylinder.Define(stage, root + f'/disk_{rotor}')
            disk.CreateHeightAttr(.008)
            disk.CreateRadiusAttr(.046)
            disk.AddTranslateOp().Set(Gf.Vec3d(.05 * (-1)**rotor, .05 * (-1)**(rotor//2), .04))
            disk.CreateDisplayColorAttr([(.1, .65, .81)])
        strand = UsdGeom.BasisCurves.Define(stage, f'/World/cable_{corner}')
        strand.CreateTypeAttr('linear')
        strand.CreateCurveVertexCountsAttr([2])
        strand.CreateWidthsAttr([.006, .006])
        strand.CreateDisplayColorAttr([(.95, .68, .25)])
        strands.append(strand)
    render = rep.create.render_product('/OmniverseKit_Persp', (1920, 1080))
    camera = rep.AnnotatorRegistry.get_annotator('rgb', device='cpu')
    camera.attach([render])
    font = ImageFont.truetype('DejaVuSans.ttf', 23)
    ticks = []
    clock = scene.sim.current_time
    with imageio.get_writer(movie, fps=1 / (.003 * 11), codec='libx264', macro_block_size=None,
                            quality=None, output_params=['-crf', '16', '-preset', 'fast', '-threads', '4']) as writer:
        def frame(index, times, positions):
            if index % 11 and index != len(times) - 1:
                return
            actual = positions[0] + offset
            for corner, strand in enumerate(strands):
                strand.GetPointsAttr().Set([Gf.Vec3f(*actual[corner].tolist()), Gf.Vec3f(*actual[3].tolist())])
            focus = actual[3] + [.15, 0., .42]
            set_camera_view(eye=(focus + [1.6, -3.65, .95]).tolist(), target=focus.tolist())
            for _ in range(8 if index == 0 else 1):
                scene.sim.render()
            rgb = camera.get_data()[..., :3].copy()
            if rgb.shape != (1080, 1920, 3) or not np.ptp(rgb):
                raise ValueError('No RTX camera output')
            image = Image.fromarray(rgb)
            draw = ImageDraw.Draw(image)
            draw.rounded_rectangle((22, 965, 965, 1058), 6, fill=(15, 22, 31))
            phase = 'Hover' if times[index] < 1.2 else ('Flight' if times[index] < 1.2 + route.duration else 'Recovery')
            draw.text((38, 978), f'Isaac Sim 4.1  |  MARTS  |  {mode}  |  {case}  |  200 g  |  PhysX 1 ms', font=font)
            draw.text((38, 1016), f'{times[index]:.3f} s   {phase}   |   Load height: {actual[3, 2]:.3f} m', font=font)
            writer.append_data(np.asarray(image))
            ticks.append(index)

        times, history = run(scene, route, masses, [mode], [1], monitor=frame)
    elapsed = scene.sim.current_time - clock
    result = summarize(times, history[:, 0], .2, False)
    if ticks[0] or ticks[-1] != len(times)-1 or abs(elapsed - times[-1]) > .0001:
        raise ValueError(f'Incomplete recording: {elapsed}, expected {times[-1]}')
    subprocess.run(['ffmpeg', '-v', 'error', '-xerror', '-i', movie, '-f', 'null', '-'], check=True)
    count = subprocess.check_output(['ffprobe', '-v', 'error', '-count_frames', '-select_streams', 'v:0',
                                     '-show_entries', 'stream=nb_read_frames', '-of', 'csv=p=0', movie])
    if int(count) != len(ticks):
        raise ValueError('Frame count mismatch')
    save(movie.with_suffix('.json'), dict(scene=case, repeat=1, actual_kg=.2, planned_kg=route.params['MassL'],
         mode=mode, physics_ms=1, control_ms=3, score_s=float(times[-1]), end_s=elapsed, frames=len(ticks),
         native_camera=True, decoded=True, passed=safe(result), result=result))
    print('VERIFIED', movie, safe(result), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--case', choices=['nominal_0', 'uncertainty_140', 'uncertainty_260'], default='uncertainty_140')
    parser.add_argument('--mode', choices=['P1', 'P2'], required=True)
    args = parser.parse_args()
    args.folder = args.folder.resolve()
    os.environ['DISPLAY'] = ''
    from omni_drones import init_simulation_app
    app = init_simulation_app({'headless': True, 'record_video': True, 'viewer': {'resolution': [1920, 1080]}})
    try:
        record(args.folder, args.case, args.mode)
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        app.close()
