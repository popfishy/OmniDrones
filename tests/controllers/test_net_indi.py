import unittest

import numpy as np
import torch

from omni_drones.controllers.net_indi import CornerAllocator, DualLoopINDI, PredictiveAllocator, lateral_tether_offset
from omni_drones.planning.net_routes import LEVELS, OPEN_CEILING_M, OPEN_CLEARANCE_M, OPEN_FIELD_M, audit, bend


class NetIndiTest(unittest.TestCase):
    def test_braking_bank_is_directional_and_only_after_pickup(self):
        from omni_drones.controllers.continuous_pickup import braking_bank
        preview = torch.zeros(6,4,3,3)
        preview[:,1:,2,1] = -2.5
        forward = torch.tensor([0.,1.,0.]).repeat(6,1)
        forward[1] *= -1.
        forward[2] = torch.tensor([1.,0.,0.])
        mass = torch.tensor([.11,.11,.11,.25,.11,.11])
        joined = torch.ones(6)
        joined[4] = 0.
        speed = torch.full((6,),4.)
        speed[5] = 1.
        torch.testing.assert_close(braking_bank(preview,forward,mass,joined,speed),
                                   torch.tensor([.85,0.,0.,0.,0.,0.]))

    def test_phase_tracks_only_confirmed_events_and_recovers(self):
        from omni_drones.controllers.continuous_pickup import impact_phase
        onset = torch.tensor([-.14,-.056,.04,-.12])
        confirmed = torch.tensor([True,True,True,False])
        shift = torch.zeros_like(onset)
        for tick in range(220):
            next_shift = impact_phase(onset+tick*.008,onset,confirmed,torch.ones_like(shift),shift,.008)
            self.assertLessEqual(float((next_shift-shift).abs().max()),.002801)
            self.assertEqual(float(next_shift[-1]),0.)
            shift = next_shift
            if tick==90:
                torch.testing.assert_close(shift[:3],-onset[:3])
        torch.testing.assert_close(shift,torch.zeros_like(onset))

    def test_cooperative_transfer_preserves_support_and_respects_slack(self):
        from omni_drones.controllers.net_indi import compliant_transfer
        axis = torch.tensor([.6,0.,-.8]).expand(2,4,3)
        relative = axis*torch.tensor([.076,.060,.050,.040])[None,:,None]
        velocity = axis*torch.tensor([.21,0.,0.,0.])[None,:,None]
        taut = torch.tensor([[True,True,False,True]]).expand(2,-1)
        previous = torch.tensor([.2,2.4])[:,None].expand(2,4)
        change,forecast = compliant_transfer(relative,velocity,taut,previous,.144,.008,30.,.61,3.)
        self.assertLess(forecast[0,0],.1)
        self.assertGreater(forecast[1,0],.1)
        self.assertFalse(change[:,2].any())
        self.assertLess(change[1,0,2],0.)
        self.assertGreater(change[1,1,2],0.)
        torch.testing.assert_close(change.sum(1),torch.zeros(2,3))

    def test_predictive_limits_apply_to_unloading_but_not_lost_tension(self):
        from omni_drones.controllers.net_indi import WrenchAllocator
        arms = torch.tensor([[[-.4,.4,0.],[.4,.4,0.],[-.4,-.4,0.],[.4,-.4,0.]]])
        vertical = torch.tensor([0.,0.,1.]).expand_as(arms)
        prior = torch.full((1,4),2.)
        available = torch.tensor([[2.5,2.5,.25,2.5]])
        taut = torch.tensor([[True,False,True,True]])
        for allocator in (PredictiveAllocator,WrenchAllocator):
            solver = allocator(arms,.008,2.5)
            solver.limit_unload_rate = True
            solver.previous.copy_(prior)
            target,_,degraded,_,_ = solver.forecast(arms,vertical,torch.tensor([[0.,0.,6.]]),
                torch.zeros(1,3),available,taut,prior,-.119*vertical,-.5*vertical)
            self.assertTrue(degraded.item())
            torch.testing.assert_close(target,torch.tensor([[1.856,0.,.25,1.856]]))

    def test_wrench_preserves_common_load_and_redistributes_overload(self):
        from omni_drones.controllers.net_indi import WrenchAllocator
        arms = torch.tensor([[[-.4,.4,0.],[.4,.4,0.],[-.4,-.4,0.],[.4,-.4,0.]]])
        vertical = torch.tensor([0.,0.,1.]).expand_as(arms)
        prior = torch.full((1,4),1.5)
        solver = WrenchAllocator(arms,.008,2.5)
        solver.previous.copy_(prior)
        target, residual, fallback, moment, length = solver.forecast(
            arms,vertical,torch.tensor([[0.,0.,6.]]),torch.zeros(1,3),prior+1.,prior>0,prior,
            -vertical*torch.tensor([.10,.05,.05,.05])[None,:,None],
            -vertical*torch.tensor([.20,0.,0.,0.])[None,:,None])
        self.assertTrue((abs(target-prior)<=.14401).all())
        self.assertLess(target[0,0],prior[0,0])
        self.assertLess(residual.item(),.03)
        self.assertLess(moment.norm(),.1)
        self.assertGreater(length[0,0],.11)
        self.assertFalse(fallback.item())

    def test_extension_transfer_requires_taut_receivers_with_margin(self):
        from omni_drones.controllers.net_indi import share_extension
        direction = torch.tensor([.6,0.,.8]).expand(1,4,3)
        relative = -direction*torch.tensor([.095,.074,.071,.099])[None,:,None]
        velocity = -direction*torch.tensor([.19,0.,0.,0.])[None,:,None]
        taut = torch.tensor([[True,True,False,True]])
        feedback = share_extension(relative,velocity,direction,taut)
        self.assertLess(feedback[0,0,2],0.)
        self.assertGreater(feedback[0,1,2],0.)
        self.assertFalse(feedback[0,2].any())
        torch.testing.assert_close(feedback.sum(1),torch.zeros(1,3))
        frame = torch.tensor([[0.,1.,0.],[-1.,0.,0.],[0.,0.,1.]])
        torch.testing.assert_close(share_extension(relative@frame,velocity@frame,direction@frame,taut),feedback@frame)
        taut[0,1] = False
        self.assertFalse(share_extension(relative,velocity,direction,taut).any())

    def test_damping_opposes_extension_and_ignores_tangent(self):
        from omni_drones.controllers.net_indi import stretch_damping
        direction = torch.tensor([[0.,0.,1.]]).expand(4,3)
        velocity = torch.tensor([[0.,0.,-.2],[0.,0.,.1],[1.,0.,0.],[0.,0.,-1.]])
        response = stretch_damping(-.08*direction,velocity,direction)
        torch.testing.assert_close(response[:,2],torch.tensor([-.8,.4,0.,-1.2]))
        self.assertFalse(response[:,:2].any())

    def test_pairwise_braking_is_balanced_and_rotation_equivariant(self):
        from omni_drones.controllers.net_indi import separation_feedback
        position = torch.tensor([[[0.,0.,0.],[.74,0.,0.],[0.,1.,0.],[.74,1.,0.]]])
        velocity = torch.zeros_like(position)
        self.assertFalse(separation_feedback(position,velocity).any())
        velocity[:,0,0] = .5
        force = separation_feedback(position,velocity)
        self.assertLess(force[0,0,0],0.)
        torch.testing.assert_close(force.sum(1),torch.zeros(1,3))
        torch.testing.assert_close(torch.linalg.cross(position,force).sum(1),torch.zeros(1,3))
        frame = torch.tensor([[0.,1.,0.],[-1.,0.,0.],[0.,0.,1.]])
        torch.testing.assert_close(separation_feedback(position@frame,velocity@frame),force@frame)

    def test_predictive_unloading_and_rotation(self):
        arms = torch.tensor([[[-.4,.4,0.],[.4,.4,0.],[-.4,-.4,0.],[.4,-.4,0.]]])
        direction = torch.tensor([0.,0.,1.]).expand_as(arms)
        relative = -.075*direction
        rate = torch.zeros_like(arms)
        rate[:,0,2] = -.5
        force = torch.tensor([[0.,0.,5.8]])
        moment = torch.tensor([[.03,.08,0.]])
        upper = torch.full((1,4),1.8)
        taut = torch.ones_like(upper,dtype=torch.bool)
        rotation = torch.tensor([[0.,1.,0.],[-1.,0.,0.],[0.,0.,1.]])
        results = []
        for frame in (torch.eye(3),rotation):
            solver = PredictiveAllocator(arms,.008,1.8)
            solver.previous.fill_(1.45)
            target,_,degraded,_,predicted = solver.forecast(arms@frame,direction@frame,force@frame,
                moment@frame,upper,taut,upper-.35,relative@frame,rate@frame)
            self.assertTrue(degraded.item())
            self.assertAlmostEqual(float(predicted[0,0]),.115,places=6)
            self.assertLessEqual(float(target[0,0]),1.30001)
            self.assertTrue((target<=1.8).all())
            results.append(target)
            solver.reset([0])
            self.assertEqual(float(solver.previous.sum()),0.)
        torch.testing.assert_close(*results)

    def test_tether_reference_preserves_lateral_lean_only(self):
        velocities = torch.tensor([[3., 0., 0.], [3., 0., 0.], [3., 0., 0.], [0., 0., 0.]])
        accelerations = torch.tensor([[2., 3.5, 0.], [2., -3.5, 0.], [2., 0., 0.], [2., 3.5, 0.]])
        gravity = torch.tensor(9.81)
        offsets = lateral_tether_offset(velocities, accelerations, gravity, 1.3)
        lean = 1.3 * 3.5 / (9.81**2 + 3.5**2)**.5
        torch.testing.assert_close(offsets, torch.tensor([[0., lean], [0., -lean], [0., 0.], [0., 0.]]))

    def test_swept_route_rejects_legacy_wall(self):
        seconds = np.arange(1100, 3101) * .008
        formation = np.array([[-.625, -.625, 0.], [-.625, .625, 0.], [.625, -.625, 0.], [.625, .625, 0.]])
        room = ([26., 13.], 6.5, formation, 1.3, 2., np.array([0., 0., 9.81]), 56.18, .26, 2., .4, .12)
        start = np.array([-9.5675, 0., 3.55])
        open_turn, _, _ = bend(start, 'turn', 1, 1, seconds, transition=.7)
        with self.assertRaisesRegex(ValueError, 'side -'):
            audit(open_turn, *room)

    def test_bends_hold_speed_and_curvature_in_both_directions(self):
        seconds = np.arange(1100, 3101) * .008
        start = np.array([-9.5675, 0., 3.55])
        for route in ('turn', 's'):
            reference, finish, windows = bend(start, route, 2, 1, seconds)
            mirror, _, reversed_windows = bend(start, route, 2, -1, seconds)
            np.testing.assert_allclose(reference * [1., -1., 1.], mirror)
            self.assertEqual(windows, reversed_windows)
            self.assertLess(finish, seconds[-1] - .25)
            np.testing.assert_allclose(reference[-1, 1:], np.zeros((2, 3)), atol=1e-9)
            for first, end in windows:
                self.assertGreaterEqual(end - first, .4)
                state = reference[(seconds >= first) & (seconds < end)]
                velocity, acceleration = state[:, 1:3, :2].transpose(1, 0, 2)
                speed = np.linalg.norm(velocity, axis=-1)
                normal = np.abs(np.cross(velocity, acceleration)) / speed
                np.testing.assert_allclose(speed, LEVELS[2][0], atol=.002)
                np.testing.assert_allclose(normal, LEVELS[2][1], atol=.002)

    def test_open_arena_preserves_uncompressed_route_with_clearance(self):
        times = np.arange(1100, 3101) * .008
        start = np.array([-9.5675, 0., 3.55])
        formation = np.array([[-.625, -.625, 0.], [-.625, .625, 0.], [.625, -.625, 0.], [.625, .625, 0.]])
        craft = (formation, 1.3, 2., np.array([0., 0., 9.81]), 56.18, .26, 2., .4, .12)
        for kind in ('turn', 's'):
            for mirror in (-1, 1):
                reference, end, _ = bend(start, kind, 2, mirror, times, transition=.70, ramp_time=3.8)
                self.assertLess(end + .25, times[-1])
                result = audit(reference, OPEN_FIELD_M, OPEN_CEILING_M, *craft, minimum_clearance=OPEN_CLEARANCE_M)
                self.assertGreater(result['clearance_m'], OPEN_CLEARANCE_M)
                self.assertGreater(result['ceiling_margin_m'], OPEN_CLEARANCE_M)
                self.assertAlmostEqual(result['acceleration_m_s2'], LEVELS[2][1], places=2)
                with self.assertRaisesRegex(ValueError, 'Route margins'):
                    audit(reference, (26., 13.), 6.5, *craft, minimum_clearance=OPEN_CLEARANCE_M)

    def test_arena_clearance_includes_coordinated_vehicle_offset(self):
        reference = np.zeros((3, 3, 3))
        reference[:, 0] = (4., 0., 3.55)
        formation = np.array([[-.625, -.625, 0.], [-.625, .625, 0.], [.625, -.625, 0.], [.625, .625, 0.]])
        craft = (formation, 1.3, 2., np.array([0., 0., 9.81]), 56.18, .26, 2., .4, .12)
        self.assertGreater(audit(reference, (20., 20.), OPEN_CEILING_M, *craft,
                                 minimum_clearance=OPEN_CLEARANCE_M)['clearance_m'], OPEN_CLEARANCE_M)
        offset = np.zeros_like(reference)
        offset[:, 0, 0] = .3
        with self.assertRaisesRegex(ValueError, 'minimum side and ceiling margin 5.000 m'):
            audit(reference, (20., 20.), OPEN_CEILING_M, *craft, minimum_clearance=OPEN_CLEARANCE_M,
                  reference_offset=offset)

    def test_incremental_force_moment_and_reset(self):
        template = torch.zeros(2, 4, 3)
        gravity = torch.tensor([0., 0., 9.81])
        inertia = torch.diag(torch.tensor([.01, .01, .015]))
        mix = torch.tensor([[.1, -.1, -.1, .1], [.1, .1, -.1, -.1], [.01, -.01, .01, -.01], [1., 1., 1., 1.]])
        controller = DualLoopINDI(template, torch.tensor(1.8), inertia, mix, torch.full((4,), 14.),
                                  gravity, .008, template, 5., 4., 65., 14.)
        q = torch.tensor([1., 0., 0., 0.]).expand(2, 4, 4)
        rotation = controller.observe(q, template, template)
        actual = controller.command(rotation, template, template, template, template[..., :1])
        wrench = ((actual + 1) * 7) @ mix.T
        torch.testing.assert_close(wrench[..., :3], template, atol=1e-6, rtol=0.)
        torch.testing.assert_close(wrench[..., 3], torch.full((2, 4), 1.8 * 9.81))
        force = 1.8 * gravity + torch.tensor([0., 0., 1.3])
        moment = template + torch.tensor([.03, -.02, .01])
        for _ in range(45):
            controller.record(force.expand_as(template), moment)
            controller.observe(q, template, template)
        torch.testing.assert_close(controller.moment_bias, moment)
        torch.testing.assert_close(controller.force_bias[..., 2], torch.full((2, 4), 1.3 / 1.8))
        other = controller.force_bias[1].clone()
        controller.reset(torch.tensor([0]))
        self.assertFalse(controller.moment_bias[0].any())
        torch.testing.assert_close(controller.force_bias[1], other)

    def test_feasible_symmetric_and_bounded_infeasible(self):
        arms = torch.tensor([[-.6, -.6, 0.], [-.6, .6, 0.], [.6, -.6, 0.], [.6, .6, 0.]]).expand(3, -1, -1)
        directions = torch.tensor([0., 0., 1.]).expand_as(arms)
        solver = CornerAllocator(arms, .008, 2.)
        taut = torch.tensor([[True] * 4, [False, True, True, True], [False] * 4])
        force = torch.tensor([[0., 0., 5.]]).expand(3, -1)
        moment = torch.tensor([[0., 0., 0.], [.3, -.2, .2], [0., 0., 0.]])
        upper = torch.tensor([[2.] * 4, [2., .6, 1.7, 1.8], [0.] * 4])
        for _ in range(25):
            previous = solver.previous.clone()
            load, residual, fallback = solver.solve(arms, directions, force, moment, upper, taut)
            self.assertTrue(((load - previous).abs() <= .14401).all())
        self.assertLess(float(residual[0]), .10)
        self.assertFalse(fallback[0])
        self.assertTrue(fallback[-1])
        self.assertTrue(((load >= 0) & (load <= upper)).all())
        self.assertEqual(float(load[1, 0]), 0.)
        self.assertTrue(torch.isfinite(load).all())


if __name__ == '__main__':
    unittest.main()
