import unittest

import numpy as np
import torch
from scipy.interpolate import CubicSpline

from omni_drones.planning.net_joint import JointForest,formation_motion,net_force,spline
from omni_drones.planning.net_minco import Solver
from research.capture.stage8.plans import BINARY


class JointTest(unittest.TestCase):
    def test_morph_span_measurement_uses_opposite_edges(self):
        from research.capture.autonomous.morph import drone_spans
        from research.capture.autonomous.splice import rotated
        widths = np.array([[1.28,1.24],[.70,1.24]])
        positions = rotated(np.array([.28,1.12]),widths)
        np.testing.assert_allclose(drone_spans(positions),widths)

    def test_mesh_surface_flags_ball_below_grid(self):
        from omni_drones.planning.net_dynamics import REST
        from research.capture.autonomous.morph import local_surface
        points = np.concatenate((np.array([[[0.,0.,.16]],[[0.,0.,-.16]],[[2.,0.,-.16]]]),
                                 np.broadcast_to(REST,(3,36,3))),axis=1)
        distance,inside = local_surface(points)
        np.testing.assert_array_equal(inside,[True,True,False])
        np.testing.assert_allclose(distance,[-.16,.16,-np.inf])

    def test_morph_guide_rejects_expanded_configuration(self):
        from research.capture.autonomous.morph import guide_morph
        north = np.arange(-1.4,1.5,.35)
        trees = [[east,y,.17,0.,0.] for east in (-.91,.91) for y in north]
        trees += [[east,y,.17,0.,0.] for east in (-1.25,1.25) for y in (-.75,0.,.75)]
        inputs = np.array(trees),np.array([0.,-3.]),np.array([0.,3.]),0.,1.4,(1.8,4.5)
        with self.assertRaisesRegex(ValueError,'no_path'):
            guide_morph(*inputs,True,False,None)
        _,_,_,profile = guide_morph(*inputs,False,False,None)
        self.assertLess(profile[:,1].min(),1.)
        np.testing.assert_allclose(profile[-1,1:],[1.68,1.68])

    def test_preview_avoids_inward_sway_only(self):
        from research.capture.autonomous.joint import guarded_preview
        position = np.zeros((501,2))
        arms = np.zeros((501,4,2))
        arms[:,0,0] = .5
        preview = np.zeros((501,1,2))
        preview[:,:,0] = 1.
        columns = [[.98,0.,.11,.14,0.]]
        correction = guarded_preview(position,arms,preview,columns)
        self.assertLess(correction[250,0],-.04)
        np.testing.assert_array_equal(correction[[0,-1]],0.)
        np.testing.assert_array_equal(guarded_preview(position,arms,-preview,columns),0.)

    def test_rolling_turn_preserves_boundary(self):
        from research.capture.autonomous.joint import rolling_turn
        from research.capture.stage7.reference import derivatives
        clock = np.linspace(-3.2,3.2,801)
        path = derivatives(np.stack((.5*clock**2,clock*0.,clock*0.+3.2),1))
        turn = rolling_turn(path,600,.7)
        np.testing.assert_allclose(turn[[0,-1]],path[[0,-1]],atol=1.e-10)
        self.assertGreater(np.linalg.norm(turn[:,1],axis=1).min(),.35)

    @unittest.skipUnless(BINARY.exists(),'MINCO not installed')
    def test_committed_start_and_planar_guard(self):
        from time import perf_counter
        from research.capture.autonomous.joint import redirect
        path = np.zeros((750,3,3))
        path[:,0,2] = 3.2
        path[:,0,0] = np.arange(750)*.008
        path[:,1,0] = 1.
        command = np.repeat(path[:,:,None],4,2)
        force = np.zeros_like(command[:,0])
        force[:,:,2] = .15*9.81
        ref = path,command,np.ones(750,bool),np.zeros(750),force,np.full((750,2),1.25)
        for height in (3.2,3.7):
            goal = np.array([6.,2.,height])
            result,event = redirect(perf_counter(),[(0.,6.,.2,0.,0.)],np.zeros(4),ref,goal,.2,np.zeros(2))
            if height!=3.2:
                self.assertIsNone(result)
                continue
            self.assertEqual(event['status'],'ready')
            for previous,current in zip(ref,result):
                np.testing.assert_allclose(previous[0],current[0],atol=1.e-8)
            np.testing.assert_allclose(result[0][-1,0],goal,atol=1.e-6)
        ref[5][:200] = np.linspace(.96,1.25,200)[:,None]
        result,event = redirect(perf_counter(),[(0.,6.,.2,0.,0.)],np.zeros(4),ref,np.array([6.,2.,3.2]),.2,np.zeros(2))
        self.assertIsNone(result)
        self.assertEqual(event['reason'],'suffix_guard')
        from research.capture.stage7.reference import smooth
        ref[5][:350] = .96+.29*smooth(np.linspace(0.,1.,350)[:,None])
        result,event = redirect(perf_counter(),[(0.,6.,.2,0.,0.)],np.zeros(4),ref,np.array([6.,2.,3.2]),.2,np.zeros(2))
        self.assertEqual(event['status'],'ready')
        self.assertGreater(event['exit_prefix'],100)
        for previous,current in zip(ref,result):
            count = event['exit_prefix']+1
            np.testing.assert_allclose(previous[:count],current[:count],atol=1.e-8)

    def test_clamped_motion(self):
        times = np.array([0.,1.2,1.9,3.1])
        poses = np.array([[0.,1.25,1.25],[.16,1.,1.04],[.27,1.,1.1],[0.,1.25,1.25]])
        clock = np.linspace(.001,3.099,6001)
        indices = np.searchsorted(times,clock)-1
        phase = (clock-times[indices])/np.diff(times)[indices]
        state = spline(*map(torch.as_tensor,(np.diff(times),poses,phase,indices)))
        curve = CubicSpline(times,poses,bc_type='clamped')
        for order,value in enumerate(state):
            np.testing.assert_allclose(value.numpy(),curve(clock,order),atol=1.e-10)
        arms,speed,acc = formation_motion(*state)
        for value,rate in ((arms,speed),(speed,acc)):
            np.testing.assert_allclose(np.gradient(value.numpy(),clock,axis=0)[1:-1],rate.numpy()[1:-1],atol=.001)
        force = net_force(torch.ones_like(state[0]),torch.nn.functional.pad(arms,(0,1)))
        torch.testing.assert_close(force.sum(-2),torch.full_like(state[0],.6))

    def test_settle_before_contraction(self):
        problem = JointForest.__new__(JointForest)
        problem.settle = True
        duration = torch.tensor([1.,2.,2.],dtype=torch.double)
        knots = torch.tensor([[.2,1.25,1.25],[.03,1.25,1.25],[0.,.96,1.1],[0.,1.25,1.25]],dtype=torch.double)
        phase = torch.tensor([0.,.5,1.,0.,1.],dtype=torch.double)
        position,rate,acceleration = problem.motion(duration,knots,phase,torch.tensor([0,0,0,1,2]))
        self.assertTrue((position[:4,1:]==1.25).all())
        self.assertLess(position[1,0],position[0,0])
        self.assertLess(rate[:4,1:].abs().max(),1.e-8)
        self.assertTrue((acceleration[:3,1:]==0.).all())

    @unittest.skipUnless(BINARY.exists(),'MINCO not installed')
    def test_joint_adjoint(self):
        solver = Solver(BINARY)
        try:
            states = np.zeros((4,3,15))
            states[:,0,0] = np.arange(4)*.5
            profile = np.array([[0.,1.25,1.25],[.1,1.08,1.15],[.14,1.03,1.01],[0.,1.25,1.25]])
            field = np.broadcast_to(np.linspace(-1.,2.,201),(201,201)).copy()
            problem = JointForest(solver,np.array([0.,1.2,2.3,3.7]),states,np.full(4,3.),field,profile)
            point = np.random.default_rng(42).normal(0.,.1,len(problem.initial))
            _,gradient = problem.evaluate(point)
            for index in (0,2,3,7,10,-1,-3):
                delta = np.zeros_like(point)
                delta[index] = 1.e-5
                diff = (problem.evaluate(point+delta)[0]-problem.evaluate(point-delta)[0])/2.e-5
                self.assertAlmostEqual(gradient[index],diff,delta=1.e-4*max(1.,abs(diff)))
        finally:
            solver.close()
