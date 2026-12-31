import unittest
from concurrent.futures import Future
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from omni_drones.planning.net_clearance import Forest, corners
from omni_drones.planning.net_search import ConfigurationSearch
from research.capture.autonomous.forest import generate,solve
from research.capture.autonomous.mission import observe,scene
from research.capture.autonomous.planner import ARMS,BINARY,plan
from research.capture.autonomous.update import Replanner,local_update
from research.capture.stage7.score import score


class ClearanceTest(unittest.TestCase):
    def test_scatter_independent_endpoints(self):
        from research.capture.autonomous.forest import transport_map,scatter
        case = transport_map(10010000,1)
        np.testing.assert_equal(case['columns'],scatter(case['seed'],1))
        distance = np.linalg.norm(np.subtract(case['start'],case['goal']))
        self.assertTrue(20.<=distance<=40.)
        self.assertGreaterEqual(case['baseline'],distance-1e-8)

    def test_rotated_clearance_raster(self):
        from omni_drones.planning.net_search import gap_grid
        columns = [[-1.,.2,.15,.39,.72],[2.,.5,.3,0.,0.]]
        search = ConfigurationSearch(columns,[[1.52,1.34]],bounds=[20.,10.])
        grid = gap_grid(columns,np.array([20.,10.]),.25,.62,search.half[0])
        for east,north in ((-4,3),(10,5),(-78,2),(1,38),(5,-3)):
            point = np.array([east,north])*.25
            self.assertAlmostEqual(min(grid[east+80,north+40],1.),search.gap(point,.62,search.half[0]))

    @unittest.skipUnless(BINARY.exists(),'MARTS binary absent')
    def test_westward_loaded_forest(self):
        from research.capture.autonomous.transport import make_reference
        case = dict(columns=[[0.,0.,.34,0.,0.]],start=[14.,0.],goal=[-14.,0.],yaw=2.8)
        (path,command,mask,angles),stats = make_reference(case,1.)
        np.testing.assert_allclose(path[-1,0],[-28.,0.,0.],atol=1e-7)
        np.testing.assert_allclose(command[0,0],0.,atol=1e-7)
        self.assertGreater(abs(path[mask,0,1]).max(),1.)
        self.assertGreater(stats['margin'],0.)
        self.assertLess(abs(np.diff(angles)).max(),.01)

    @unittest.skipUnless(BINARY.exists(),'MARTS binary absent')
    def test_variable_formation_contracts_during_travel(self):
        from research.capture.autonomous.transport import make_reference
        from research.capture.autonomous.forest import transport_map
        case = transport_map(10210001,1)
        _,stats = make_reference(case,3.5,True,.13,True,True)
        self.assertLess(stats['width'],1.25)
        self.assertGreater(stats['span_change'],.05)

    def test_no_corner_cut(self):
        from omni_drones.planning.net_search import grid_path
        self.assertFalse(len(grid_path(np.eye(3),[-1.,-1.],[1.,1.],1.)))

    @unittest.skipUnless(BINARY.exists(),'MARTS binary absent')
    @torch.no_grad()
    def test_forest_joint_gradient(self):
        from omni_drones.planning.net_minco import ForestProblem,Solver
        solver = Solver(BINARY)
        self.addCleanup(solver.close)
        states = np.zeros((7,3,15))
        states[:,0,0] = np.arange(7.)
        states[1:-1,1,0] = 1.5
        field = np.indices((321,161))[1]*.001
        for formation in (None,[1.1,1.2]):
            problem = ForestProblem(solver,np.arange(7.)*.6,states,np.ones(7)*2.,.93,.2,field,formation)
            rng = np.random.default_rng(2)
            vector = rng.normal(0,.1,len(problem.initial))
            direction = rng.normal(size=len(vector))
            _,gradient = problem.evaluate(vector)
            finite = (problem.evaluate(vector+direction*1e-6)[0]-problem.evaluate(vector-direction*1e-6)[0])/2e-6
            np.testing.assert_allclose(gradient@direction,finite,rtol=1e-5)

    def test_rotated_pillar_broad_phase_is_not_contact(self):
        tree = Forest([[0.,0.,.38,.16,np.pi/4]])
        self.assertGreater(tree.capsules([.45,-.46],[.46,-.45],.26),0.)
        self.assertLessEqual(tree.capsules([-.6,.6],[.6,-.6],.26),0.)

    def test_preview_is_bounded_and_does_not_modify_route(self):
        from research.capture.autonomous.transport import compensate,preview_features,impulse_basis
        path = np.zeros((980,3,3))
        path[700:790,2,0] = 2.
        features = preview_features(path,625)
        model = dict(history=625,weights=np.ones(features.shape[-1]),impulse=np.zeros(impulse_basis().shape[1]))
        before = path.copy()
        command = np.zeros((len(path),3,4,3))
        for brake in (False,True):
            command.fill(0.)
            compensate((path,command),dict(model,brake_preview=brake))
            np.testing.assert_array_equal(before,path)
            np.testing.assert_array_equal(command[:,:2],0.)
            np.testing.assert_array_equal(command[...,2],0.)
            self.assertLessEqual(np.linalg.norm(command[:,2],axis=-1).max(),1.500001)
            self.assertGreater(abs(command).max(),.1)

    def test_adaptive_width_prepares_before_bottleneck(self):
        from research.capture.autonomous.transport import adapt_width,DT
        path = np.zeros((1400,3,3))
        path[:,0,0] = np.linspace(-6.,6.,len(path))
        field = np.ones((321,161))
        field[152:169] = .05
        widths = adapt_width(path,field,.95)
        self.assertGreater(widths[0],1.24)
        self.assertGreater(widths[-1],1.24)
        self.assertLess(widths[580],.97)
        self.assertLessEqual(abs(np.diff(widths)).max()/DT,.16001)

    def test_review_gate_excludes_replays(self):
        import tempfile
        from pathlib import Path
        from research.capture.autonomous.transport import gate
        from research.common.runtime import save_csv
        rows = [dict(slot=index,id=index,index=index%27,level=1+index//27,passed=1,reason='',depth_mm=20.,
                     gap=.15,speed=1.,ms=2,replay=False) for index in range(81)]
        rows.append(dict(rows[0],replay=True,passed=0,reason='collision'))
        for unsafe in (False,True):
            with tempfile.TemporaryDirectory() as folder:
                if unsafe:
                    rows[0].update(passed=0,reason='collision')
                save_csv(Path(folder)/'episodes.csv',rows)
                self.assertEqual(gate(Path(folder)),not unsafe)

    def test_handoff_rechecks_only_changed_sweep(self):
        from research.capture.autonomous.update import inside_corridor
        plan = dict(forest_margin=.005,forest_bridge=1,forest_heading=np.zeros(51),forest_spans=np.full((51,2),1.25),
                    reference=np.zeros((51,3,3)),forest_check=ConfigurationSearch([[1.2,0.,.2,0.,0.]],[[1.52,1.52]]))
        delta = np.zeros((49,3,3))
        delta[:,0,0] = -.14*np.sin(np.linspace(0.,np.pi,len(delta)))
        self.assertTrue(inside_corridor(plan,1,delta))
        self.assertFalse(inside_corridor(plan,1,-delta))

    def test_timeout_and_lost_measurement_preserve_plan(self):
        replanner = Replanner([dict(mid=2.)])
        self.addCleanup(replanner.close)
        tick = next(iter(replanner.schedule))
        observer = SimpleNamespace(ready=[True],lost=[True])
        reference = torch.ones(1000,1,3,3)
        replanner.step(tick,observer,None,reference,None)
        self.assertFalse(replanner.pending)
        for finished in (True,False):
            future = Future()
            if finished:
                future.set_result((501.,True,None,None))
            replanner.pending[0] = future
            replanner.events[0] = dict(switch=tick+63)
            replanner.step(tick+23,observer,None,reference,None)
            self.assertEqual(replanner.events[0]['status'],'timeout')
            self.assertTrue(torch.all(reference==1.))

    def test_rectangular_configuration_route(self):
        from research.capture.autonomous.transport import configuration_route,configuration_motion
        from research.capture.autonomous.splice import clearance
        from research.capture.autonomous.forest import MARGIN,BOUNDS
        from research.capture.stage7.reference import DT
        columns = [[0.,sign*5.45,.25,4.55,0.] for sign in (-1,1)]
        route = configuration_route(columns,[-3.,0.],[3.,0.])
        np.testing.assert_allclose(route[[0,-1]], [[-3.,0.,0.,1.25,1.25],[3.,0.,0.,1.25,1.25]])
        self.assertLess(route[:,4].min(),1.15)
        path,_,poses = configuration_motion(route,1.5)
        self.assertLessEqual(abs(np.diff(poses[:,1:],axis=0)).max(),.16*DT)
        check = ConfigurationSearch(columns,[[1.52,1.52]],MARGIN,BOUNDS)
        self.assertGreater(clearance(check,path[:,0,:2],poses[:,0],poses[:,1:]),0.)

    def test_configuration_edges(self):
        search = ConfigurationSearch([[1.06,0.,.03,0.,0.]],[(1.5,1.5)],0.)
        self.assertGreater(search.distance((0,0,0,0)),0.)
        self.assertGreater(search.distance((0,0,6,0)),0.)
        self.assertFalse(search.edge((0,0,0,0),(0,0,6,0)))

    def test_rotated_gates_require_configuration_search(self):
        from research.capture.autonomous.transport import make_reference
        columns = []
        for east,angle in [(-12.,0.),(2.,np.pi/4)]:
            for sign in (-1,1):
                for index in range(19):
                    offset = sign*(1.25+index*.71)
                    if abs(np.cos(angle)*offset)<=9.6:
                        columns.append([east-np.sin(angle)*offset,np.cos(angle)*offset,.15,.35,angle])
        scene = dict(start=[-15.,0.],goal=[5.,3.],yaw=0.,columns=columns)
        with self.assertRaisesRegex(ValueError,'no_path'):
            make_reference(scene,1.5,shaping=.18,joint=True)
        ref,stats = make_reference(scene,1.5,shaping=.18,joint=True,allow_stops=True)
        self.assertTrue(stats['configuration_search'])
        self.assertGreater(stats['margin'],0.)
        self.assertGreater(np.ptp(ref[3]),.7)
        self.assertAlmostEqual(ref[5].min(),.95)
        np.testing.assert_allclose(ref[0][-1,0],[20.,3.,0.],atol=1e-8)

    def test_gate_search(self):
        columns = generate(9530100,'F2')
        fixed,adaptive = solve(columns,False),solve(columns,True)
        self.assertTrue(fixed and adaptive)
        self.assertGreater(max(abs(state[1]) for state in fixed),max(abs(state[1]) for state in adaptive))
        self.assertTrue(any(state[3] for state in adaptive))
        self.assertFalse(solve(generate(9530200,'F3'),False))
        self.assertFalse(solve(generate(9530300,'blocked'),True))

    def test_observation_isolation(self):
        case = scene(9511000,0)
        request,stream,ages = observe(case,np.zeros((36,3)),ARMS,6000)
        other = dict(case,shape='sphere',mass_kg=.3,yaw=1.,start=[20.,10.,3.])
        changed,_,_ = observe(other,np.zeros((36,3)),ARMS,6000)
        self.assertEqual(set(request),{'start','yaw','target','goal'})
        for key in request:
            np.testing.assert_allclose(request[key],changed[key])
        self.assertGreater(ages[0],0.)
        np.testing.assert_allclose(request['target'],stream[0])

    def test_perimeter_preflight_matches_empty_net_reset(self):
        from omni_drones.planning.net_attachment import PROFILES
        from omni_drones.planning.net_dynamics import CORNERS,REST,equilibrium
        case = scene(9511000,0)
        shape = equilibrium(REST[CORNERS],80.,connector=PROFILES['D'])
        offset = np.array([0.,0.,shape[:,2].mean()-shape[CORNERS,2].mean()])
        positions = shape+[1.,-2.,3.]
        dense,_,_ = observe(case,positions,ARMS,6000)
        perimeter,_,_ = observe(case,positions[CORNERS],ARMS,6000,offset)
        for key in dense:
            np.testing.assert_allclose(dense[key],perimeter[key],atol=1.e-6,rtol=0.)

    @unittest.skipUnless(BINARY.exists(),'MARTS binary absent')
    def test_local_handoff(self):
        reference = np.zeros((501,3,3))
        _,safe,delta,force = local_update(perf_counter(),reference,.28,np.array([.04,-.02]),
                                          np.ones(3)*.2,np.zeros(3),ARMS[:,:2])
        self.assertTrue(safe)
        np.testing.assert_allclose(delta[[0,-1]],0.,atol=1e-10)
        np.testing.assert_allclose(force.sum(1),.6*(delta[:,2]+[0.,0.,9.81]),atol=1e-10)
        reference[240,2,0] = 8.
        self.assertFalse(local_update(perf_counter(),reference,.3,np.zeros(2),np.zeros(3),np.zeros(3),ARMS[:,:2])[1])

    @unittest.skipUnless(BINARY.exists(),'MARTS binary absent')
    def test_absolute_goals(self):
        for index in range(3):
            case = scene(9511000+index,index)
            result = plan(np.array(case['start']),np.array(case['center']),case['yaw'],np.array(case['goal']),'P1',{})
            np.testing.assert_allclose(result['reference'][-1,0],case['goal'],atol=1e-8)
            np.testing.assert_allclose(result['command'][0,0],0.,atol=1e-8)
            self.assertLess(abs(result['reference'][-1,1:]).max(),1e-8)

    def test_return_requires_same_support_segment(self):
        case = scene(9511000,0)
        trace = np.zeros((800,61))
        trace[:,14] = 1.
        trace[:,8] = -.187
        trace[:200,3] = 1.
        raw = np.zeros((3200,25))
        raw[0,5:7] = [1.,5.]
        raw[:,4] = 1.
        raw[:,[9,12]] = np.interp(np.arange(len(raw)),[0,300,1000],[0.,1.5,-2.])[:,None]
        turns = dict(autonomous=True,join=200,windows=[],corridor=np.zeros((1,3)))
        def evaluate():
            return score(case,trace,raw,np.zeros((800,18)),np.zeros((800,3,3)),
                         dict(ms=2,speed=5.,stage='wide'),0.,turns)
        self.assertTrue(evaluate()['passed'])
        raw[700,4] = 0.
        self.assertFalse(evaluate()['passed'])

    def test_distance_gradient(self):
        forest = Forest([[0.,0.,.25,0.,0.],[2.,1.,.3,.4,.7]])
        points = np.array([[.2,.5],[.1,0.],[2.1,1.2],[2.7,1.1]])
        exact,gradient = forest.distance(points,True)
        np.testing.assert_allclose(forest.field(points),exact,atol=1e-10)
        for axis in np.eye(2):
            delta = forest.distance(points+axis*1e-6)-forest.distance(points-axis*1e-6)
            np.testing.assert_allclose(delta/2e-6,gradient@axis,atol=1e-6)

    def test_swept_net_and_ropes(self):
        for tree in ([0.,0.,.2,0.,0.],[0.,0.,.17,.23,.3]):
            forest = Forest([tree])
            first = np.array([[-1.,-.7],[-1.,.7]])
            last = first+[2.,0.]
            self.assertTrue((forest.distance(first)>.26).all())
            self.assertTrue((forest.capsules(first,last,.012)>0.).all())
            self.assertLessEqual(forest.sweep(first,last,.012),0.)
            self.assertLess(forest.capsules(first[0],last[1],.02),0.)
            self.assertGreater(forest.sweep(first+3.,last+3.,.012),0.)
            self.assertLessEqual(forest.polygon(corners([0.,0.],[1.,1.],.3)),0.)

    def test_rotated_box_and_payload(self):
        forest = Forest([[0.,0.,.1,.3,np.pi/2]])
        self.assertAlmostEqual(forest.capsules([-.6,.45],[.8,.45],.1),.25)
        self.assertLessEqual(forest.polygon(corners([.45,.0],[.2,.2],.2)),0.)
        self.assertGreater(forest.polygon(corners([.8,.0],[.2,.2],.2)),.2)
