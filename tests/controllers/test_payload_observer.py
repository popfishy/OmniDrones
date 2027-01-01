import json
from pathlib import Path
import unittest
from types import SimpleNamespace

import torch

from omni_drones.controllers.net_transport import TransportControl
from omni_drones.controllers.payload_observer import PayloadObserver
from omni_drones.controllers.reduced_net_observer import ReducedNetObserver
from omni_drones.planning.net_dynamics import perimeter_sag


CALIBRATION = json.loads((Path(__file__).resolve().parents[2]/'cfg/net/perimeter_observer.json').read_text())


class PayloadObserverTest(unittest.TestCase):
    def test_reserve_unload_keeps_slew_feasible(self):
        from omni_drones.controllers.net_indi import reserve_unload, PredictiveAllocator
        base = torch.tensor([[[4.,0.,6.],[0.,0.,5.],[30.,0.,5.],[0.,0.,28.]]])
        direction = torch.zeros_like(base)
        direction[...,2] = 1.
        allocator = PredictiveAllocator(base,.008,2.5)
        allocator.previous.fill_(.422)
        previous = allocator.previous.clone()
        bounded = reserve_unload(base,direction,previous,allocator.step,.3,20.-.001)
        torch.testing.assert_close(bounded[:,:2],base[:,:2])
        available = (400.-bounded[...,:2].square().sum(-1)).sqrt()-bounded[...,2]-.3
        self.assertTrue((available>=previous-allocator.step).all())
        force = torch.tensor([[0.,0.,6.]])
        result,_,_ = allocator.solve(base*0,direction,force,force*0,available,available>0.)
        self.assertTrue(((previous-result).abs()<=allocator.step+1.e-6).all())
        self.assertTrue((result<=available).all())

    def test_shortening_chord_starts_unload_before_slack(self):
        from omni_drones.controllers.continuous_pickup import ContinuousPickup
        observer = ContinuousPickup('S4',[120,121],self.flight,self.group,110,4)
        observer.use_perimeter(CALIBRATION)
        observer.forward = torch.tensor([[1.,0.,0.]]).expand(2,3)
        observer.position = self.body
        observer.age_ticks.fill_(30)
        observer.chord_rate.fill_(-.30)
        direction = self.body.clone()
        direction[...,2] = 1.
        previous = torch.full((2,4),1.88)
        allocator = SimpleNamespace(previous=previous,step=.144)
        limit = observer.predict_release(torch.full_like(previous,.892),direction,.915,allocator,previous+1.)
        self.assertTrue(((limit<previous)&(limit>=previous-allocator.step)).all())

    def test_following_target_does_not_select_static_weight_trigger(self):
        from omni_drones.controllers.continuous_pickup import ContinuousPickup
        observer = ContinuousPickup('S4',[120,121],self.flight,self.group,110,4)
        observer.use_perimeter(CALIBRATION)
        observer.speed = torch.tensor([4.8,4.8])
        observer.reduced.reference_closing = torch.tensor([3.8,4.9])
        observer.extension_rate = torch.zeros_like(observer.filtered_rate)
        observer.reduced.suspect = observer.lost = torch.zeros(2,dtype=torch.bool)
        observer.contact_evidence = torch.tensor([False,True])
        vertical = torch.tensor([True,False])
        self.assertTrue(torch.equal(observer.detect(~observer.lost,vertical),observer.contact_evidence))

    def test_vertical_momentum_is_causal_and_translation_invariant(self):
        corners = torch.tensor([[[-.4,.4,0.],[.4,.4,0.],[-.4,-.4,0.],[.4,-.4,0.]]])
        forward = torch.tensor([[1.,0.,0.]])
        zero = torch.zeros(1)
        for drift in (torch.zeros(1,3),torch.tensor([[.7,-.2,-.9]])):
            observer = ReducedNetObserver(zero,CALIBRATION)
            for load in (9.81,15.):
                reaction = torch.zeros_like(corners)
                reaction[...,2] = load*.1
                _,velocity,_ = observer.step(corners,drift[:,None].expand_as(corners),reaction,
                    corners*0,forward,forward,5.+drift[:,0],zero.bool(),zero,drift)
                vertical = (velocity-drift)[0,2].item()
                if load==9.81:
                    self.assertAlmostEqual(vertical,0.,places=5)
                else:
                    self.assertGreater(vertical,0.)
            observer.reset()
            self.assertIsNone(observer.momentum_velocity)

    def test_static_sag_interpolates_fixed_corner_elastic_equilibrium(self):
        observer = ReducedNetObserver(torch.zeros(3,dtype=torch.float64),CALIBRATION)
        samples = [(side,length,mass) for side,length in ((.68,.68),(.68,1.25),(.92,1.18),(1.21,1.25))
                   for mass in (0.,.10,.17,.30)]
        query = torch.tensor(samples,dtype=torch.float64)
        actual = observer.equilibrium(*query.T)
        expected = actual.new_tensor([perimeter_sag(*sample) for sample in samples])
        torch.testing.assert_close(actual,expected,atol=.008,rtol=0.)
        self.assertTrue((actual.reshape(-1,4).diff(dim=1)>0.).all())

    def test_dynamic_target_contact_is_invariant_to_common_velocity(self):
        corners = torch.tensor([[[-.4,.4,0.],[.4,.4,0.],[-.4,-.4,0.],[.4,-.4,0.]]])
        forward = torch.tensor([[1.,0.,0.]])
        relative_velocity = torch.tensor([[4.2,.12,-.15]])
        target = torch.tensor([[.08,.04,-.4]])
        force = torch.tensor([[[.1,0.,.98]]]).expand_as(corners)
        rate = torch.ones_like(corners)*.35
        zero = torch.zeros(1)
        observers = [ReducedNetObserver(zero,CALIBRATION) for _ in range(3)]
        outputs = []
        for observer,shift in zip(observers,(None,torch.zeros(1,3),torch.tensor([[.125,.5,-.25]])),strict=True):
            drift = torch.zeros(1,3) if shift is None else shift
            center,velocity,evidence = observer.step(corners,(relative_velocity+drift)[:,None].expand_as(corners),
                    force,rate,target,forward,5.125+drift[:,0],zero.bool(),zero,target_vel=shift)
            outputs.append((center,velocity-drift,evidence,observer.closing_loss))
        self.assertTrue(outputs[0][2].all())
        for output in outputs[1:]:
            for actual,expected in zip(output,outputs[0],strict=True):
                torch.testing.assert_close(actual,expected)

    def test_twelve_point_pickup_is_invariant_to_inner_markers(self):
        from omni_drones.controllers.continuous_pickup import ContinuousPickup
        across = torch.tensor([[-.35,.35,0.],[.35,.35,0.],[-.35,-.35,0.],[.35,-.35,0.]])
        axes = torch.eye(3).expand(2,3,3)
        markers = self.markers.clone()
        markers[:,:4] = across+torch.tensor([0.,0.,1.])
        markers[:,4:8] = across+torch.tensor([0.,0.,.06])
        markers[:,8:12] = across
        cases = [dict(id=key,speed=4.8,sensors=[0.,0.,.002,2,0.,.02,0.,0.],attitude=[[0.]*3]*4)
                 for key in (120,121)]
        def run(inner,moving=False):
            observer = ContinuousPickup('S4',[120,121],self.flight,self.group,110,4)
            observer.use_perimeter(CALIBRATION)
            observer.configure(cases,axes,'M3')
            observer.noise.zero_()
            observer.target = torch.tensor([[.25,0.,-.25]]).expand(2,3)
            if moving:
                observer.target_vel = torch.tensor([[.7,.4,-.55]]).expand(2,3)
            observer.compliance = 'predictive'
            observer.relief = observer.settle_gain = None
            observer.preview = torch.zeros(2,4,3,3)
            normal = torch.tensor([[0.,0.,1.]]).expand(2,3)
            controller = SimpleNamespace(corner_force=torch.zeros(2,4),previous_normal=normal,flight=self.flight)
            outputs = []
            for tick in range(80):
                packet = markers.clone()
                packet[:,8:12,2] -= .03*min(1.,tick/20)
                packet[:,12:] = inner
                ready = observer.sample(packet,self.body,self.body,tick<5)
                if not ready:
                    continue
                observer.weigh(self.flight,tick<5,self.body)
                if tick<5:
                    continue
                phase = observer.synchronize(torch.full((2,),.008*tick))
                trim = observer.trim(normal,observer.preview[:,0])
                correction = observer.correct(controller,None,None,observer.position,observer.imu_velocity)
                outputs.extend(value.clone() for value in (observer.center,observer.velocity,observer.metrics,
                                                           observer.sag,observer.reduced.sag_rate,observer.offset,
                                                           phase,trim,correction))
            self.assertTrue((observer.age_ticks>0).all())
            self.assertEqual(observer.packets[-1][0].shape[1],12)
            return [value.contiguous().view(torch.uint8) for value in outputs]
        for moving in (False,True):
            baseline = run(0.,moving)
            for inner in (float('nan'),1.e20):
                self.assertTrue(all(torch.equal(first,second) for first,second in zip(baseline,run(inner,moving),strict=True)))

    def test_capture_protection_resets_and_waits_for_light_load(self):
        from omni_drones.controllers.continuous_pickup import ContinuousPickup
        observer = ContinuousPickup('S4',[120,121],self.flight,self.group,1125,4)
        observer.sensors = torch.zeros(2,8)
        observer.lost = torch.zeros(2,dtype=torch.bool)
        phase = torch.zeros(2)
        self.assertFalse(observer.synchronize(phase).any())
        observer.age_ticks.fill_(100)
        observer.handover.fill_(1.)
        observer.estimate.fill_(.12)
        observer.vertical_load[0] = .52*9.81
        for tick in range(70):
            observer.synchronize(phase+tick*.008)
        torch.testing.assert_close(observer.protection,torch.tensor([0.,1.]))
        observer.reset()
        self.assertFalse(observer.vertical_load.any())
        self.assertFalse(observer.settled_out.any())
        self.assertFalse(observer.protection.any())

    def setUp(self):
        self.body = torch.zeros(2, 4, 3)
        self.markers = torch.zeros(2, 16, 3)
        self.flight = SimpleNamespace(mass=torch.tensor(2.), period=.008, maximum=torch.full((4,), 14.),
                                      gravity=torch.tensor([0., 0., 9.81]), force_bias=self.body.clone(),
                                      saturated=torch.zeros(2, 4, dtype=torch.bool), nominal=self.body.clone())
        self.group = SimpleNamespace(n_nodes=36, node_mass=.01, corner_mass=.02, rope_links=12,
                                     rope_link_mass=.01, attachment_stiffness=30., attachment_damping=.61)

    def make(self, mode='S4', ids=(120, 121), substeps=4, known=None, stress='none'):
        return PayloadObserver(mode, ids, self.flight, self.group, 1125, substeps, stress, known)

    def test_noise_pairing_reset_and_delay(self):
        observer = self.make()
        other = self.make(ids=(121, 120), substeps=8)
        torch.testing.assert_close(observer.noise, other.noise.flip(1))
        observer.noise.zero_()
        for tick in range(4):
            self.markers[:, 4:].fill_(tick + 1)
            ready = observer.sample(self.markers, self.body, self.body, True)
            self.assertEqual(ready, tick >= 2)
            if tick == 2:
                torch.testing.assert_close(observer.corners, torch.ones_like(self.body))
        self.assertTrue((observer.corners > 1.).all())
        observer.reset()
        self.assertFalse(observer.initialized)
        self.assertFalse(observer.sample(self.markers, self.body, self.body, True))
        self.assertFalse(observer.imu_velocity.any())
        self.assertFalse(observer.weight.any())

    def test_actuator_integration_matches_constant_command_at_both_steps(self):
        command = torch.linspace(-1., 1., 32).view(2, 4, 4)
        target = ((command + 1) * .5).sqrt()
        for substeps in (4, 8):
            observer = self.make(substeps=substeps)
            initial = observer.throttle.clone()
            tau = torch.linspace(0., 1., 1001)[:, None, None, None]
            expected = (target + (initial - target) * .57 ** tau).square() * self.flight.maximum
            measured = torch.stack([observer.rotor_force(command) for _ in range(substeps)]).mean(0)
            torch.testing.assert_close(measured, torch.trapz(expected, dx=.001, dim=0), rtol=1e-5, atol=2e-6)
            torch.testing.assert_close(observer.throttle, initial + .43 * (target - initial))

    def test_compensation_bias_and_untrusted_hold(self):
        mass = torch.tensor([.137, .276])
        observer = self.make('S2')
        for empty, count in ((True, 375), (False, 625)):
            actual = .88 + .012 + mass * float(not empty)
            self.flight.force_bias[..., 2] = actual[:, None] * 9.81 / 8.
            for _ in range(count):
                observer.tick += 1
                observer.weigh(self.flight, empty, self.body)
                observer.compensate(self.flight, empty)
        torch.testing.assert_close(observer.empty_bias, torch.full_like(mass, .012))
        torch.testing.assert_close(observer.mass, mass)
        torch.testing.assert_close(self.flight.nominal[:, 0, 2], (.88 + mass) * 9.81 / 8.)
        self.flight.force_bias[..., 2] += .2
        self.flight.saturated[:, 0] = True
        observer.loaded_tick = 500
        for _ in range(150):
            observer.weigh(self.flight, False, self.body)
        torch.testing.assert_close(observer.mass, mass)
        baseline = self.make('S0')
        baseline.loaded_tick = 500
        self.flight.saturated.zero_()
        for _ in range(125):
            baseline.weigh(self.flight, False, self.body)
        torch.testing.assert_close(baseline.mass, torch.full_like(mass, .2))

    def test_preview_only_uses_completed_blind_estimate(self):
        observer = self.make()
        self.assertRaises(ValueError, observer.motion_preview)
        observer.loaded_tick = 625
        observer.mass[:] = torch.tensor([.1,.3])
        self.assertEqual(observer.motion_preview().tolist(), [3,8])
        observer.mode = 'S0'
        self.assertRaises(ValueError, observer.motion_preview)

    def test_auxiliary_clock_and_permissions(self):
        normal = torch.tensor([0., 0., 1.]).expand(2, -1)
        with self.assertRaises(ValueError):
            self.make('S2', known=(.2, .2, False))
        with self.assertRaises(ValueError):
            self.make('S4').auxiliary_offset(normal, normal)
        observer = self.make('S3')
        observer.noise.zero_()
        observer.center = torch.zeros_like(normal)
        for tick in range(14):
            observer.loaded_tick = tick + 1
            value = observer.auxiliary_offset(torch.full_like(normal, tick), normal)
            if tick in (5, 8, 10, 13):
                delay = .04 if tick % 5 == 0 else .044
                self.assertAlmostEqual(observer.age, delay)
                torch.testing.assert_close(value, torch.full_like(normal[:, :2], tick - delay / .008))
            else:
                self.assertIsNone(value)

    def test_known_and_blind_moment_trim_does_not_change_common_height(self):
        normal = torch.tensor([0., 0., 1.]).expand(2, -1)
        known = (torch.tensor([.19, .23]), torch.full((2, 1, 3), .20), torch.tensor([[True], [False]]))
        for mode in ('S1', 'S4'):
            observer = self.make(mode, known=known if mode == 'S1' else None)
            observer.compensate(self.flight, False)
            observer.loaded_tick = 625
            observer.raw = observer.mass
            observer.corners = torch.tensor([[-.4, .4, 0.], [.4, .4, 0.], [-.4, -.4, 0.], [.4, -.4, 0.]])
            observer.corners = observer.corners.expand_as(self.body)
            observer.center = torch.zeros_like(normal)
            observer.extension = self.body.clone()
            observer.extension[..., 2] = torch.tensor([-.045, -.055, -.045, -.055])
            observer.extension_rate = self.body.clone()
            observer.outage = False
            for _ in range(80):
                height = observer.trim(normal, torch.zeros(2, 3, 3))
            torch.testing.assert_close(height.mean(1), .115 * (observer.mass - .2))
            self.assertTrue((height[:, 1] > height[:, 0]).all())
            self.assertEqual(observer.metrics.shape, (2, len(observer.columns)))
            self.assertLess(float(height.abs().max()), .04)

    def test_blind_transport_with_no_payload_state_or_true_thrust(self):
        self.group.rope_link_length = .1
        self.group.rope_link_radius = .02
        self.group.drone_attachment_offset = (0., 0., 0.)
        self.group.attachment_max_force = 3.
        self.group._rope_geometry = lambda: (.915, .87)
        quaternion = torch.tensor([1., 0., 0., 0.]).expand(2, 4, 4)
        position = torch.tensor([[-.6, .6, 1.], [.6, .6, 1.], [-.6, -.6, 1.], [.6, -.6, 1.]]).expand_as(self.body)
        state = torch.cat((position, quaternion, self.body, self.body), -1)
        nodes = torch.full((2, 36, 3), torch.nan)
        nodes[:, [0, 5, 30, 35]] = position - torch.tensor([0., 0., .96])
        nodes[:, [14, 15, 20, 21]] = 0.
        self.group.net_nodes_view = SimpleNamespace(get_world_poses=lambda **kwargs: (nodes, None))
        self.group.rope_ends_view = SimpleNamespace(get_world_poses=lambda **kwargs: (
            position - torch.tensor([.045, 0., .915]), quaternion))
        carrier = SimpleNamespace(anti_sway_position_gain=6., anti_sway_velocity_gain=5., horizontal_feedforward=.2)
        cfg = SimpleNamespace(task=SimpleNamespace(observer='S4', carrier=carrier, max_attachment_error=.12),
                              sim=SimpleNamespace(gravity=[0., 0., -9.81]))
        drone = SimpleNamespace(get_state=lambda: state, up=torch.tensor([0., 0., 1.]).expand_as(self.body),
                                params={'inertia': dict(xx=.011, yy=.009, zz=.016, xy=0., xz=0., yz=0.)})
        mixer = torch.tensor([[1., -1., 1., .25], [1., 1., -1., .25], [-1., 1., 1., .25], [-1., -1., -1., .25]])
        lee = SimpleNamespace(mass=self.flight.mass, mixer=mixer, max_thrusts=self.flight.maximum,
                              pos_gain=5., vel_gain=4.)
        env = SimpleNamespace(group=self.group, formation=self.body, drone=drone, carrier_com=self.body,
                              controller=lee, device='cpu', num_envs=2, loaded=True, conditioning=False,
                              cfg=cfg, control_dt=.008, load_acceleration=self.body, substeps=4,
                              max_episode_length=1250, payload_scenarios=[{'id': 120}, {'id': 121}],
                              _reset_idx=lambda slots: None, _apply_payload_forces=lambda: None,
                              resetting=False, envs_positions=torch.zeros(2, 3), feedforward=self.body,
                              command_position=position, command_velocity=self.body, yaw=self.body[..., :1],
                              transport_reference=torch.zeros(2, 3, 3), progress_buf=torch.full((2,), 625),
                              planned_normal=torch.tensor([0., 0., 1.]).expand(2, 3), planned_force=1.5 * drone.up)
        for method in ('sharing', 'allocated', 'wrench'):
            env._reset_idx = lambda slots: None
            env._apply_payload_forces = lambda: None
            controller = TransportControl(env, method, .65, 1.)
            outputs = []
            for _ in range(2):
                controller.reset_slots(torch.arange(2))
                for tick in range(8):
                    controller.command()
                    for substep in range(4):
                        controller.record()
                self.assertTrue(torch.isfinite(env.motor_commands).all())
                outputs.append(env.motor_commands)
            torch.testing.assert_close(*outputs)
            from unittest.mock import patch
            with patch.object(controller.flight, 'command', wraps=controller.flight.command) as command:
                controller.terminal_feedback = 1.
                env.transport_reference[:, 0, 0] = 1.
                controller.command()
                corrected = command.call_args.args[3].clone()
                controller.terminal_feedback = 0.
                env.transport_reference.zero_()
                controller.command()
                self.assertGreater(float((corrected - command.call_args.args[3])[..., 0].mean()), 1.)
