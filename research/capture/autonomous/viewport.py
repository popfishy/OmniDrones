"""Interactive target selection in the native Isaac viewport."""

import numpy as np


def intersect(start,stop,height):
    ray = stop-start
    if abs(ray[2])<1.e-8:
        return None
    return start+ray*((height-start[2])/ray[2])


class Panel:
    def __init__(self,env):
        import omni.ui as ui
        from omni.ui import scene
        import omni.usd
        from omni.kit.viewport.utility import get_active_viewport_window
        from pxr import UsdGeom,Gf
        window = get_active_viewport_window()
        self.api = window.viewport_api
        self.layer = window.get_frame('Net transport goals')
        self.origin = env.envs_positions[0].cpu().numpy()
        self.pending = []
        self.follow = False
        self.exit = False
        stage = omni.usd.get_context().get_stage()
        self.camera = UsdGeom.Camera.Get(stage,str(self.api.camera_path))
        self.camera.CreateProjectionAttr(UsdGeom.Tokens.orthographic)
        class GoalClick(scene.ClickGesture):
            def on_ended(gesture):
                east,north = gesture.sender.gesture_payload.mouse[:2]
                matrix = self.api.ndc_to_world
                points = [np.asarray(matrix.Transform(Gf.Vec3d(east,north,depth)))-self.origin for depth in (0.,.5)]
                goal = intersect(*points,self.altitude.as_float)
                if goal is not None:
                    self.pending.append(goal.tolist())
        with self.layer:
            self.view = scene.SceneView()
            with self.view.scene:
                scene.Screen(gestures=[GoalClick()])
        self.api.add_scene_view(self.view)
        self.controls = ui.Window('Net transport',width=335,height=140)
        with self.controls.frame:
            with ui.VStack(spacing=5):
                ui.Label('Left click: redirect | Z (m)')
                self.altitude = ui.FloatSlider(min=2.8,max=4.5,step=.05).model
                self.altitude.set_value(3.2)
                with ui.HStack():
                    ui.Button('Follow',clicked_fn=self.toggle)
                    ui.Button('Return',clicked_fn=lambda:self.pending.append('home'))
                    ui.Button('Hold',clicked_fn=lambda:self.pending.append('hold'))
                    ui.Button('End',clicked_fn=lambda:setattr(self,'exit',True))
                self.status = ui.Label('Seating payload')

    def toggle(self):
        self.follow = not self.follow

    def consume(self):
        commands,self.pending = self.pending,[]
        return commands

    def update(self,env,events,path,drive):
        from omni.isaac.core.utils.viewports import set_camera_view
        width = 13. if self.follow else 46.
        self.camera.CreateHorizontalApertureAttr(width*10.)
        self.camera.CreateVerticalApertureAttr(width*10.*9/16)
        focus = self.origin+(env.net_center[0].cpu().numpy() if self.follow else np.array([0.,0.,3.2]))
        set_camera_view(eye=(focus+[0.,-.01,40.]).tolist(),target=focus.tolist(),camera_prim_path=str(self.api.camera_path))
        env.debug_draw.clear()
        start = env.envs_positions[0]+env.start[0]
        route = path[::10,0]+start
        env.debug_draw.segments(route[:-1],route[1:],color=(.15,.56,1.,1.),size=3.)
        tracks = drive[::10,0]+env.formation[0]+start
        env.debug_draw.segments(tracks[:-1],tracks[1:],color=(.86,.48,.06,1.),size=1.)
        self.status.text = (f"#{events[-1]['id']} {events[-1]['status']}" if events else 'Running')+f' | {float(env.net_velocity[0].norm()):.2f} m/s'
        env.sim.render()

    def close(self):
        self.api.remove_scene_view(self.view)
        self.layer.clear()
        self.controls.visible = False
