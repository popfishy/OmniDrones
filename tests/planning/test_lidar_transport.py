import unittest
from contextlib import redirect_stderr
from io import StringIO
from types import SimpleNamespace

import numpy as np
import torch

from omni_drones.controllers.continuous_pickup import tension_ceiling
from research.capture.autonomous.agile import AgileNavigator,margin,projected_half,stopping_speed
from research.capture.autonomous.blind import Flight
from research.capture.autonomous.known import formation_route,global_leg
from research.capture.autonomous.run import parse_args
from research.capture.autonomous.lidar_review import transit,body_gap
from research.capture.autonomous.lidar import LocalMap,Scanner,intersections,pixel,search
from research.capture.autonomous.rolling import BINARY,DT,Navigator,Solver,norm
from research.capture.autonomous.woodland import sample


class MapModeTest(unittest.TestCase):
    def test_explicit_modes_and_legacy_oracle(self):
        args = ['output','--terrain','slalom','--align']
        self.assertEqual(parse_args(args+['--map-mode','known']).policy,'global')
        self.assertEqual(parse_args(args+['--map-mode','unknown']).policy,'B2')
        self.assertEqual(parse_args(args+['--policy','B3']).map_mode,'local_oracle')
        for extra in (['unknown','--policy','B3'],['known','--policy','B2'],['unknown','--events','events.json'],
                      ['known','--agile','3'],['unknown','--through','maps']):
            with self.subTest(extra=extra),redirect_stderr(StringIO()),self.assertRaises(SystemExit):
                parse_args(args+['--map-mode',*extra])

    def test_global_blocked_does_not_escape_world(self):
        case,(trees,_) = sample(14020000,0,'blocked',True)
        with self.assertRaisesRegex(ValueError,'no_path'):
            formation_route(trees,[0.,-.6],case['goal'][:2])

    @unittest.skipUnless(BINARY.exists(),'MARTS binary absent')
    def test_global_adapts_across_three_gates(self):
        case,(trees,passage) = sample(14020000,0,'slalom',True)
        path,_,_,sizes,margin = global_leg(trees,[-.34,-.6],case['goal'][:2],0.,3.)
        self.assertGreater(margin,0.)
        np.testing.assert_allclose(path[-1,0,:2],case['goal'][:2],atol=.001)
        self.assertLessEqual(abs(np.diff(sizes,axis=0)).max(),.2*DT)
        self.assertGreater(sizes[-1].min(),1.23)
        for gate in passage['gates']:
            tick = norm(path[:,0,:2]-gate['center']).argmin()
            self.assertLess(norm(path[tick,0,:2]-gate['center']),.12)
            self.assertLess(sizes[tick].max(),1.)


class LocalPlanningTest(unittest.TestCase):
    def test_missed_first_switch_does_not_start_alignment(self):
        pilot = AgileNavigator(None,[0.,0.,0.],0.,[0.,10.,0.],1500,1,True)
        def delayed(tick,mass,offset):
            pilot.events.append(dict(ms=300.))
            pilot.stop = 500
            pilot.path[500,0,1] = 3.
            return tick+32,None,None
        pilot.update = delayed
        flight = Flight.__new__(Flight)
        flight.positions,flight.pilots,flight.pending = [],[pilot],{}
        flight.flying,flight.base = True,{}
        flight.plans = [dict(turns={},forest_yaw=.3)]
        env = SimpleNamespace(drone=SimpleNamespace(get_state=lambda:torch.zeros(1,4,3)))
        observer = SimpleNamespace(ready=[True],lost=[False],center=torch.zeros(1,3),mass=torch.tensor([.2]),
                                   offset=torch.zeros(1,2),rate=torch.zeros(1,2))
        flight.step(1,env,observer,torch.zeros(1501,1,3,3),torch.zeros(1501,1,3,4,3),None,
                    torch.zeros(1501,1,4,3),None)
        self.assertEqual(pilot.status,'deadline')
        self.assertEqual(pilot.stop,pilot.entry)
        self.assertFalse(pilot.path.any())
        self.assertFalse(flight.base)
        self.assertEqual(pilot.align_until,0)

    def test_body_sweep_reaches_between_samples(self):
        points = np.array([[[-1.,0.,3.]],[[1.,0.,3.]]])
        self.assertAlmostEqual(body_gap(points,[[0.,.5,.1,0.,0.]]),.14)
        self.assertAlmostEqual(body_gap(points,[[0.,.6,.2,.15,np.pi/2]]),.14)

    def test_release_forecast_respects_slew(self):
        previous = torch.tensor([2.30,1.,.144,1.])
        bound = tension_ceiling(torch.tensor([.01,.02,.04,.02]),torch.tensor([.5,-.3,.0,.3]),
                                previous,.144,.008,torch.tensor([1.,1.,.01,1.]))
        self.assertGreater(bound[1],2.5)
        torch.testing.assert_close(bound[[0,2,3]],torch.tensor([2.156,0.,6*.144]))

    def test_rotation_changes_projected_clearance(self):
        half = projected_half(np.array([[.95,1.25],[.95,1.25]]),np.array([0.,np.pi/2]))
        np.testing.assert_allclose(half,[[.84,.93],[.93,.84]])
        world = LocalMap()
        world.reveal([[1.1,0.,.2,.2,0.]])
        gaps = margin(world.clearances()[1],np.zeros((2,2)),half)
        self.assertGreater(gaps[0],0.)
        self.assertLess(gaps[1],0.)

    def test_visible_stopping_bound(self):
        distance = np.array([0.,1.,3.,6.])
        speed = stopping_speed(distance,1.7,.42)
        np.testing.assert_allclose(speed*.42+speed**2/3.4,distance,atol=1e-9)

    def test_arrival_requires_persistent_physical_settling(self):
        data = np.zeros((230,9))
        data[100:140,3] = 1.
        result = transit(data,np.zeros(3),10,True,None)
        self.assertAlmostEqual(result['transport_s'],130*DT)
        self.assertEqual(result['stable_arrival'],1)
        missed_path = transit(data,np.zeros(3),10,False,None)
        self.assertEqual(missed_path['effective_speed'],0.)
        self.assertEqual(missed_path['loaded_at_goal'],1)
        self.assertEqual(missed_path['stable_arrival'],0)
        self.assertEqual(transit(data,np.zeros(3),10,False,None,False)['loaded_at_goal'],0)

    @unittest.skipUnless(BINARY.exists(),'Requires the project MINCO solver')
    def test_agile_commits_only_observed_braking_segment(self):
        solver = Solver(BINARY)
        self.addCleanup(solver.close)
        pilot = AgileNavigator(solver,[0.,-3.,3.2],0.,[0.,15.,3.2],4000,0,True)
        pilot.ingest(Scanner([[0.,8.,.4,.4,0.]],72).scan(0.,np.array([[0.,-3.,4.]])))
        packet = pilot.update(0,.2,np.zeros(2))
        self.assertEqual(packet[0],32)
        self.assertLess(norm(pilot.path[pilot.stop,1]),1e-6)
        self.assertLess(pilot.path[pilot.stop,0,1],6.5)
        self.assertTrue((pilot.path[:33,0,1]==-3.).all())

    def test_slalom_has_three_alternating_gates(self):
        _,(_,passage) = sample(12345000,0,'slalom',True)
        gates = passage['gates']
        self.assertEqual(len(gates),3)
        self.assertLess(np.prod(np.diff([gate['center'][0] for gate in gates])),0.)

    def test_first_return_and_occlusion(self):
        origin = np.array([0.,0.,4.])
        columns = np.array([[3.,0.,.2,0.,0.],[5.,0.,.2,.1,.4],[0.,-4.,.2,.1,np.pi/2]])
        ranges = intersections(origin,columns)
        self.assertAlmostEqual(ranges[0],2.8)
        self.assertAlmostEqual(ranges[540],3.8)
        packet = Scanner(columns,42).scan(3.,origin[None])
        self.assertEqual(packet.ranges.shape,(1,720,16))
        world = LocalMap()
        world.update(packet)
        self.assertTrue(world.free[tuple(pixel([2.,0.]))])
        self.assertFalse(world.free[tuple(pixel([4.,0.]))])
        self.assertFalse(world.hits[tuple(pixel([5.,0.]))])

    def test_fixed_and_compact_separation(self):
        world = LocalMap()
        world.reveal([[sign*10.46,0.,9.54,.15,0.] for sign in (-1,1)])
        fields = world.clearances()
        self.assertFalse(len(search(*fields,[0.,-3.],[0.,3.],False)))
        self.assertTrue(len(search(*fields,[0.,-3.],[0.,3.],True)))

    def test_detour_uses_observed_map_without_ignoring_blockage(self):
        world = LocalMap()
        world.reveal([[0.,0.,11.,.2,0.]])
        fields = world.clearances()
        self.assertFalse(len(search(*fields,[0.,-2.],[0.,2.],True)))
        detour = search(*fields,[0.,-2.],[0.,2.],True,expanded=True)
        self.assertGreater(abs(detour[:,0]).max(),11.8)

    @unittest.skipUnless(BINARY.exists(),'Requires the project MINCO solver')
    def test_short_alignment_before_a_narrow_opening(self):
        solver = Solver(BINARY)
        self.addCleanup(solver.close)
        pilot = Navigator(solver,[-.1,-1.1,3.2],0.,[0.,4.,3.2],3500,0,True)
        pilot.world.reveal([[sign*10.46,0.,9.54,.16,0.] for sign in (-1,1)])
        for tick in range(0,2900,62):
            pilot.update(tick,.2,np.zeros(2))
            if pilot.arrival:
                break
        self.assertIsNotNone(pilot.arrival)
        self.assertAlmostEqual(pilot.span.min(),.95)
        self.assertAlmostEqual(pilot.span[-1,0],1.25)
        self.assertLessEqual(abs(np.diff(pilot.span,axis=0)).max()/DT,.20)
        self.assertLess(abs(pilot.path[abs(pilot.path[:,0,1])<.16,0,0]).max(),.05)

    @unittest.skipUnless(BINARY.exists(),'Requires the project MINCO solver')
    def test_hidden_map_does_not_change_committed_stop(self):
        solver = Solver(BINARY)
        self.addCleanup(solver.close)
        plans = []
        for east in (-2.,2.):
            pilot = Navigator(solver,[0.,-13.,3.2],0.,[0.,13.,3.2],6500,625,True)
            origins = np.array([[0.,-13.,4.]])
            sensor = Scanner([[east,2.,.16,.2,.1]],765)
            pilot.ingest(sensor.scan(4.9,origins))
            self.assertIsNotNone(pilot.update(625,.2,np.zeros(2)))
            self.assertLess(norm(pilot.path[pilot.stop,1]),1e-6)
            self.assertLess(pilot.path[pilot.stop,0,1],-4.)
            self.assertTrue((pilot.path[:690,0,1]==-13.).all())
            plans.append(pilot.path)
        np.testing.assert_allclose(*plans)

    def test_independent_payload_and_replay(self):
        for index,shape in enumerate(('cube','box','sphere')):
            seed = 11100000+index
            case,(columns,gate) = sample(seed,index,'narrow',True)
            self.assertEqual(shape,case['shape'])
            self.assertLess(gate['width'],1.86)
            self.assertGreater(gate['width'],1.68)
            np.testing.assert_equal(columns,sample(seed,index,'narrow',True)[1][0])
            self.assertGreaterEqual(norm(np.subtract(case['start'],case['center'])[:2]),9.)
            self.assertLessEqual(np.ptp(case['height']),.10)
            self.assertEqual(8,round(1000*DT))
